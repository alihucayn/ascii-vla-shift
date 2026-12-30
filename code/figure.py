"""usage: figure.py RESULTS_DIR OUT_PREFIX"""
import csv, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

res, out = sys.argv[1], sys.argv[2]
rd = lambda n: list(csv.DictReader(open(f"{res}/{n}.csv")))
INK, MUTE, GRID = "#191919", "#666666", "#e4e4e4"
C = {"Qwen3-0.6B": "#257de0", "Qwen3-4B": "#f47230"}
X = ["x0", "x5", "x10", "x15", "x20"]; px = [0, 5, 10, 15, 20]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": GRID})
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
succ = [r for r in rd("success") if r["subset"] == "all"]
models = [m for m in C if any(r["model"] == m for r in succ)]
for j, m in enumerate(models):
    r = {x["cond"]: x for x in succ if x["model"] == m}
    xs = [p + (j - (len(models) - 1) / 2) * 1.3 for p in px]
    y = [float(r[c]["pct"]) for c in X]
    e = [[y[i] - float(r[c]["lo"]) for i, c in enumerate(X)], [float(r[c]["hi"]) - y[i] for i, c in enumerate(X)]]
    ax[0].errorbar(xs, y, yerr=e, color=C[m], lw=2, elinewidth=1.4, marker="o", ms=8, mec="white", mew=1.5,
                   label=f"{m} (n = {r['x0']['n']} scenes)")
ax[0].set(xlabel="Scene shift in x (px; one character = 20 px)", ylabel="Closed-loop success (%)", xticks=px)
lo = min(float(r["lo"]) for r in succ if r["cond"] in X)
ax[0].set_ylim(max(0, 10 * int((lo - 4) // 10)), 100)
ax[0].set_title("Success, same scenes in every condition", loc="left", fontsize=10.5)
for a in ax: a.set_xticks(px, ["0", "5", "10", "15", "20\n(control)"])
ax[0].legend(frameon=False, loc="lower left", fontsize=9)
t = {r["cond"]: r for r in rd("text_change")}
v = [float(t[c]["changed_pct_of_ink_after_cell_alignment"]) for c in X]
ax[1].bar(px, v, width=2.6, color="#9c9c9c")
for a, b in zip(px, v):
    ax[1].annotate(f"{b:.0f}" if b >= 1 or b == 0 else f"{b:.2f}", (a, b), xytext=(0, 3), textcoords="offset points", ha="center", color=INK, fontsize=9)
ax[1].set(xlabel="Scene shift in x (px)", ylabel="Non-blank characters changed (%)", xticks=px, ylim=(0, max(v) * 1.2))
ax[1].set_title("Text change, whole-cell moves undone", loc="left", fontsize=10.5)
for a in ax:
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True); a.tick_params(length=0)
fig.tight_layout(w_pad=2.5)
for ext in ("png", "pdf"): fig.savefig(f"{out}.{ext}", dpi=200)
