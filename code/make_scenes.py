"""Cache scenes, check bounds and teacher solvability under every shift, and measure text change.
usage: make_scenes.py CATEGORY FIRST LAST OUT.pkl"""
import pickle, sys
from multiprocessing import Pool
import shiftlib as S

cat, a, b, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]


def work(seed):
    sc = S.generate_scene(cat, seed)
    r = {"seed": seed, "scene": sc, "cond": {}}
    base = S.ascii_of(S.make_env(sc, cat))
    grid = base.split("\n")
    for name, (dx, dy) in S.CONDITIONS.items():
        sh = S.shift_scene(sc, dx, dy)
        art = S.ascii_of(S.make_env(sh, cat))
        g = art.split("\n")
        # raw change, and change left after undoing the nearest whole-cell move
        cx, cy = (dx + 10) // 20, (dy + 10) // 20
        same = [(y, x) for y in range(54) for x in range(96)]
        ink = lambda *c: any(k != " " for k in c)
        raw = [(g[y][x] != grid[y][x]) for y, x in same if ink(g[y][x], grid[y][x])]
        ali = [(g[y][x] != grid[y - cy][x - cx]) for y, x in same
               if y >= cy and x >= cx and ink(g[y][x], grid[y - cy][x - cx])]
        r["cond"][name] = {"in_bounds": S.in_bounds(sh), "teacher": S.teacher_solves(S.make_env(sh, cat)),
                           "changed": sum(raw), "ink": len(raw),
                           "changed_aligned": sum(ali), "ink_aligned": len(ali)}
    return r


if __name__ == "__main__":
    with Pool() as p:
        rows = p.map(work, range(a, b + 1), chunksize=2)
    pickle.dump(rows, open(out, "wb"))
    ok = [r for r in rows if all(c["in_bounds"] for c in r["cond"].values())]
    print(cat, len(rows), "in bounds under all shifts:", len(ok))
    for n in S.CONDITIONS:
        print(n, "teacher solves", sum(r["cond"][n]["teacher"] for r in ok), "/", len(ok))
