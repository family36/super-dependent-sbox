"""S(n) via inclusion-exclusion over the set of degenerate rows.

A Boolean function is *degenerate* if it does not essentially depend on some variable.
D_r = number of r-tuples (f_1..f_r) of degenerate functions on F_2^n such that x -> (f_1(x)..f_r(x))
is balanced (every value of F_2^r taken 2^(n-r) times). Then

    S(n) = sum_{r=0}^{n} (-1)^r C(n,r) D_r ((2^(n-r))!)^(2^r)

because S counts permutations with no degenerate coordinate, and the permutations whose rows in a
fixed set K (|K| = r) are degenerate number D_r ((2^(n-r))!)^(2^r) (the other rows are free).

D_r is computed by enumerating f_1..f_{r-1} (cells = the joint level sets so far) and counting the
last function by inclusion-exclusion over the set J of variables it ignores:
    #{degenerate f halving every cell} = sum_{J != 0} (-1)^(|J|+1) #{f independent of x_J halving every cell},
and the inner count is a subset-sum over the cosets of span(e_J) ("columns").
"""
import sys
import time
from collections import Counter
from itertools import combinations
from math import comb, factorial


def degenerate_balanced(n):
    N = 1 << n
    out = set()
    for j in range(n):
        D = [i for i in range(n) if i != j]
        for ones in combinations(range(1 << (n - 1)), 1 << (n - 2)):
            ones = set(ones)
            out.add(sum(1 << x for x in range(N) if sum(((x >> i) & 1) << t for t, i in enumerate(D)) in ones))
    return sorted(out)


def columns(n, J):
    """Partition of the points into cosets of span(e_j : j in J), as bitmasks."""
    N = 1 << n
    Jmask = sum(1 << j for j in J)
    seen = {}
    for x in range(N):
        seen.setdefault(x & ~Jmask, 0)
        seen[x & ~Jmask] |= 1 << x
    return list(seen.values())


def count_last(n, cells, col_cache):
    """# degenerate f with |f ∩ c| = |c|/2 for every cell c."""
    targets = tuple(c.bit_count() // 2 for c in cells)
    total = 0
    for size in range(1, n + 1):
        for J in combinations(range(n), size):
            cols = col_cache[J]
            weights = [tuple((col & c).bit_count() for c in cells) for col in cols]
            dp = Counter({tuple([0] * len(cells)): 1})
            for w in weights:
                nxt = Counter(dp)
                for s, cnt in dp.items():
                    t = tuple(a + b for a, b in zip(s, w))
                    if all(a <= b for a, b in zip(t, targets)):
                        nxt[t] += cnt
                dp = nxt
            total += (-1) ** (size + 1) * dp[targets]
    return total


def D(n, r, funcs, col_cache):
    N = 1 << n
    if r == 0:
        return 1

    def rec(i, cells):
        if i == r - 1:
            return count_last(n, cells, col_cache)
        half = N >> (i + 1)
        tot = 0
        for f in funcs:
            new = []
            for c in cells:
                a = c & f
                if a.bit_count() != half:
                    break
                new.append(a)
                new.append(c & ~f)
            else:
                tot += rec(i + 1, new)
        return tot
    return rec(0, [(1 << N) - 1])


def S_from_D(n, Ds):
    return sum((-1) ** r * comb(n, r) * Ds[r] * factorial(1 << (n - r)) ** (1 << r) for r in range(n + 1))


if __name__ == "__main__":
    n = int(sys.argv[1])
    rmax = int(sys.argv[2]) if len(sys.argv) > 2 else n
    funcs = degenerate_balanced(n)
    col_cache = {J: columns(n, J) for s in range(1, n + 1) for J in combinations(range(n), s)}
    print(f"n={n}: {len(funcs)} degenerate balanced functions", flush=True)
    Ds = []
    for r in range(rmax + 1):
        t = time.time()
        Ds.append(D(n, r, funcs, col_cache))
        print(f"D_{r} = {Ds[r]}  ({time.time() - t:.1f}s)", flush=True)
    if rmax == n:
        print(f"S({n}) = {S_from_D(n, Ds)}")
