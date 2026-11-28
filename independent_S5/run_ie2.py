"""Driver v2: chooses per class between freecol_engine (>=2 free columns) and split_engine (column with S nonempty).
Resumes from results{n}.json (entries computed by run_ie.py with split_engine are kept)."""
import sys, json, os, pickle, time
from math import factorial, comb
from split_engine import M_split, M_split2
from freecol_engine import M_free
pc = lambda x: bin(x).count('1')

def plan(n, rows):
    used = 0
    for A in rows: used |= A
    z = n - pc(used)
    if rows and z >= 2:
        return (0.0, "free", None)
    m = n - 1; best = None
    for j in range(n):
        S = [A for A in rows if A >> j & 1]; T = [A for A in rows if not A >> j & 1]
        g = 1
        for A in S:
            p = 1 << (m - (pc(A) - 1)); g *= comb(p, p // 2)
        t = 1
        for A in T: t *= 2 ** (1 << (m - pc(A)))
        orb = max(1.0, g / ((1 << m) * (1 << len(S))))
        if g > 2e6: continue
        if t > 5e9: continue
        if not S and t > 1e8: continue
        c = orb * t
        if best is None or c < best[0]: best = (c, "split", j)
    if best is None:
        return (float('inf'), "none", None)
    return best

def tprod(n, rows, j):
    t = 1
    for A in rows:
        if not A >> j & 1: t *= 2 ** (1 << (n - 1 - pc(A)))
    return t

def main():
    n = int(sys.argv[1])
    cl = pickle.load(open(f"classes{n}.pkl", "rb"))
    fn = f"results{n}.json"
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    items = sorted(((plan(n, list(rows)), rows) for rows in cl), key=lambda t: t[0][0])
    bad = [rows for (p, rows) in items if p[1] == "none"]
    print("classes without a plan:", bad, flush=True)
    t0 = time.time()
    for i, ((c, meth, j), rows) in enumerate(items):
        key = ",".join(map(str, rows))
        if key in res: continue
        t = time.time()
        M = M_free(n, list(rows)) if meth == "free" else M_split2(n, list(rows), j, verbose=True, threads=None)
        dt = time.time() - t
        res[key] = {"M": str(M), "method": meth, "j": j, "time": dt}
        print(f"[{i}/{len(items)}] {[bin(A)[2:].zfill(n) for A in rows]} {meth} j={j} est={c:.2e} M={M} {dt:.1f}s "
              f"total={time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(fn, "w"))
    S = 0
    for rows, (mult, sign) in cl.items():
        r = len(rows)
        S += sign * mult * int(res[",".join(map(str, rows))]["M"]) * factorial(1 << (n - r)) ** (1 << r)
    print(f"S({n}) =", S)

if __name__ == "__main__":
    main()
