"""usage: analyse.py parity ROOT TAG MODEL | analyse.py main ROOT TAG OUTDIR"""
import csv, glob, gzip, json, math, pickle, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, norm

Z = norm.ppf(0.975)
SHIFT = {"x0": (0, 0), "x5": (5, 0), "x10": (10, 0), "x15": (15, 0), "x20": (20, 0), "d5": (5, 5), "d10": (10, 10)}


def wilson(k, n):
    p, d = k / n, 1 + Z * Z / n
    c, h = (p + Z * Z / (2 * n)) / d, Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - h, c + h


def newcombe_paired(a, b, c, d):
    """Newcombe (1998) method 10, difference p1-p2 for paired data.
    a both succeed, b only 1 succeeds, c only 2 succeeds, d both fail."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n); l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if den == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        num = max(num - n / 2, 0) if num > 0 else num
        phi = num / math.sqrt(den)
    lo = math.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    hi = math.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    return p1 - p2, p1 - p2 - lo, p1 - p2 + hi


def paired(x, y):
    """x minus y, dicts seed->bool."""
    s = sorted(set(x) & set(y))
    a = sum(x[i] and y[i] for i in s); b = sum(x[i] and not y[i] for i in s)
    c = sum(y[i] and not x[i] for i in s); d = len(s) - a - b - c
    diff, lo, hi = newcombe_paired(a, b, c, d)
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return dict(n=len(s), only_x=b, only_y=c, diff=100 * diff, lo=100 * lo, hi=100 * hi, mcnemar_p=p)


def load(root, tag, model, cat="reachable-simple"):
    out = {}
    for f in glob.glob(f"{root}/runs/{tag}/{model}/{cat}/*.jsonl"):
        for l in open(f):
            r = json.loads(l); out.setdefault(r["cond"], {})[r["seed"]] = r
    return out


def move(a):
    m = re.fullmatch(r"MOVE\((-?[\d.]+),(-?[\d.]+)\)", a or "")
    return (float(m[1]), float(m[2])) if m else None


def parity(root, tag, model):
    rep = json.load(open(f"{root}/models/lora/{model}/stage_20/eval_report.json"))["new"]["reachable_simple"]
    bad = {s for v in rep["failed_reason_seeds"].values() for s in v}
    mine = load(root, tag, model)["x0"]
    s = sorted(mine)
    k, k0 = sum(mine[i]["success"] for i in s), sum(i not in bad for i in s)
    d = paired({i: mine[i]["success"] for i in s}, {i: i not in bad for i in s})
    print(f"{tag} {model}: n={len(s)} ours {100*k/len(s):.1f}% released(same seeds) {100*k0/len(s):.1f}% "
          f"diff {d['diff']:+.1f} [{d['lo']:+.1f},{d['hi']:+.1f}] same outcome {len(s)-d['only_x']-d['only_y']}/{len(s)} "
          f"reasons {dict(Counter(mine[i]['reason'] for i in s))}")
    tr = Path(root) / "data/diag/diagnostics/results/layout/steps.jsonl"
    if model == "Qwen3-0.6B":
        t0 = {}
        for l in open(tr):
            r = json.loads(l)
            if r["mode"] == "intact" and r["category"] == "reachable-simple":
                t0.setdefault(r["seed"], []).append(r["action"])
        c = [i for i in t0 if i in mine]
        print("  vs authors' step trace: first action identical", sum(t0[i][0] == mine[i]["actions"][0] for i in c if mine[i]["actions"]), "/", len(c),
              "; whole episode identical", sum(t0[i] == mine[i]["actions"] for i in c), "/", len(c))


def main(root, tag, outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    sc = {r["seed"]: r for r in pickle.load(open(f"{root}/data/scenes_reachable-simple.pkl", "rb"))}
    ok = {s for s, r in sc.items() if all(c["in_bounds"] for c in r["cond"].values())}
    solv = {s for s in ok if all(c["teacher"] for c in sc[s]["cond"].values())}
    succ, pair, first, text, flips = [], [], [], [], []
    for c in SHIFT:
        v = [sc[s]["cond"][c] for s in ok]
        text.append(dict(cond=c, frames=len(v), changed_pct_of_ink=100 * np.mean([x["changed"] / x["ink"] for x in v]),
                         changed_pct_of_ink_after_cell_alignment=100 * np.mean([x["changed_aligned"] / max(1, x["ink_aligned"]) for x in v])))
    for model in ("Qwen3-0.6B", "Qwen3-4B"):
        R = load(root, tag, model)
        if not R:
            continue
        common = set.intersection(*[set(R[c]) for c in R]) & ok
        for subset, keep in (("all", common), ("teacher_solvable", common & solv)):
            S = {c: {s: R[c][s]["success"] for s in keep} for c in R}
            for c in SHIFT:
                if c not in R: continue
                k, n = sum(S[c].values()), len(keep); lo, hi = wilson(k, n)
                rs = Counter(R[c][s]["reason"] for s in keep)
                succ.append(dict(model=model, subset=subset, cond=c, n=n, success=k, pct=100 * k / n, lo=100 * lo, hi=100 * hi,
                                 **{x: rs.get(x, 0) for x in ("collision", "max_steps", "unreachable_incorrect", "invalid_action")}))
            flips.append(dict(model=model, subset=subset, n=len(keep), **{f"flipped_{c}_pct": 100 * np.mean([S[c][s] != S["x0"][s] for s in keep]) for c in S if c != "x0"},
                              same_outcome_in_all_pct=100 * np.mean([len({S[c][s] for c in S}) == 1 for s in keep])))
            for c, ref in [(c, "x0") for c in SHIFT if c != "x0"] + [("x5", "x20"), ("x15", "x20"), ("x10", "x20"), ("d5", "d10")]:
                if c in R and ref in R:
                    pair.append(dict(model=model, subset=subset, cond=c, minus=ref, **paired(S[c], S[ref])))
        for c, (dx, dy) in SHIFT.items():
            if c not in R: continue
            A = [(move((R["x0"][s]["actions"] or [""])[0]), move((R[c][s]["actions"] or [""])[0]), s) for s in common]
            kind = np.mean([(R["x0"][s]["actions"] or [""])[0].split("(")[0] == (R[c][s]["actions"] or [""])[0].split("(")[0] for s in common])
            D = np.array([(q[0] - p[0], q[1] - p[1]) for p, q, _ in A if p and q])
            E = D - np.array([dx / 10, dy / 10]); dist = np.hypot(*E.T) * 10
            first.append(dict(model=model, cond=c, n=len(common), same_action_type_pct=100 * kind, both_move=len(D),
                              identical_pct=100 * np.mean((D == 0).all(1)), median_dx_px=10 * np.median(D[:, 0]), median_dy_px=10 * np.median(D[:, 1]),
                              mean_dx_px=10 * D[:, 0].mean(), mean_dy_px=10 * D[:, 1].mean(),
                              expected_dx_px=dx, expected_dy_px=dy, median_err_px=np.median(dist), p90_err_px=np.percentile(dist, 90),
                              over_60px_pct=100 * np.mean(dist > 60)))
    with gzip.open(out / "episodes.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "cond", "seed", "kept", "success", "reason", "steps", "actions"])
        for model in ("Qwen3-0.6B", "Qwen3-4B"):
            for c, v in sorted(load(root, tag, model).items()):
                for s in sorted(v):
                    r = v[s]; w.writerow([model, c, s, int(s in ok), int(r["success"]), r["reason"], r["steps"], ";".join(r["actions"])])
    for name, rows in (("success", succ), ("paired", pair), ("first_action", first), ("text_change", text), ("outcome_flips", flips)):
        with open(out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader()
            for r in rows: w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
        print("##", name); print(open(out / f"{name}.csv").read())


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
