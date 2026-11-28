"""S(n) = sum over E (subset of [n]x[n]) of (-1)^|E| N(E),  N(E) = M(E) * ((2^{n-r})!)^(2^r),
grouped by classes of E under row/column permutations (classes.py).  M(E) by split_engine.M_split.
Results per class are cached in results{n}.json (resumable)."""
import sys, json, os, pickle, time, math
from math import factorial, comb
from split_engine import M_split

pc = lambda x: bin(x).count('1')


def choose_j(n, rows):
    m = n - 1
    best = None
    for j in range(n):
        S = [A for A in rows if A >> j & 1]
        T = [A for A in rows if not A >> j & 1]
        g = 1
        for A in S:
            pts = 1 << (m - (pc(A) - 1))
            g *= comb(pts, pts // 2)
        orb = max(1.0, g / ((1 << m) * (1 << len(S))))
        t = 1
        for A in T:
            t *= 2 ** (1 << (m - pc(A)))
        cost = orb * t
        if g > 3e6:  # enumerating g in python would be too slow
            cost = float('inf')
        if best is None or cost < best[0]:
            best = (cost, j)
    return best


def main():
    n = int(sys.argv[1])
    cl = pickle.load(open(f"classes{n}.pkl", "rb"))
    fn = f"results{n}.json"
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    items = []
    for rows, (mult, sign) in cl.items():
        c, j = choose_j(n, list(rows))
        items.append((c, rows, mult, sign, j))
    items.sort(key=lambda t: t[0])
    t0 = time.time()
    for i, (c, rows, mult, sign, j) in enumerate(items):
        key = ",".join(map(str, rows))
        if key in res:
            continue
        t = time.time()
        M = M_split(n, list(rows), j)
        dt = time.time() - t
        res[key] = {"M": str(M), "j": j, "mult": mult, "sign": sign, "time": dt}
        if dt > 5 or i % 200 == 0:
            print(f"[{i}/{len(items)}] rows={[bin(A)[2:].zfill(n) for A in rows]} j={j} est={c:.2e} "
                  f"M={M} {dt:.1f}s total={time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(fn, "w"))
    json.dump(res, open(fn, "w"))
    S = 0
    for rows, (mult, sign) in cl.items():
        r = len(rows)
        M = int(res[",".join(map(str, rows))]["M"])
        S += sign * mult * M * factorial(1 << (n - r)) ** (1 << r)
    print(f"S({n}) =", S)


if __name__ == "__main__":
    main()
