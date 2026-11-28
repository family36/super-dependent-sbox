"""S*(n) and S(n) by exhaustive enumeration of permutations modulo the output affine group AGL(n,2).

Canonical representatives G: G(0)=0 and, scanning inputs x=1,2,...,2^n-1 in order with d = dim span{G(y): y<x},
G(x) is either an unused value < 2^d (inside the current span) or exactly 2^d (the next basis vector e_{d+1}).
Every permutation F is uniquely F = L*G + c with L in GL(n,2), c in F_2^n (AGL acts freely on permutations).
Good(G) = {v != 0 : v.G depends essentially on every input variable}; the property is invariant under L and c
(v.(LG+c) = (L^T v).G + const).  Hence
  S*(n) = 2^n * |GL(n,2)| * #{G : Good(G) = all nonzero v}
  S(n)  = 2^n * sum_G #{ordered bases (rows of L) contained in Good(G)}.
"""
import sys, time, itertools
import numpy as np
from numba import njit

def gl_order(n):
    r = 1
    for i in range(n):
        r *= (2 ** n - 2 ** i)
    return r

def basis_table(n):
    """table[s] = # ordered n-tuples of linearly independent vectors with all vectors in set s (bitmask over 0..2^n-1)."""
    N = 1 << n
    cnt = np.zeros(1 << N, dtype=np.int64)
    def rank(vs):
        basis = []
        for v in vs:
            for b in basis:
                v = min(v, v ^ b)
            if v:
                basis.append(v)
        return len(basis)
    for t in itertools.product(range(1, N), repeat=n):
        if rank(t) == n:
            m = 0
            for v in t:
                m |= 1 << v
            cnt[m] += 1
    # superset-sum: table[s] = sum_{r subset s} cnt[r]
    tab = cnt.copy()
    for b in range(N):
        bit = 1 << b
        idx = np.arange(1 << N)
        sel = (idx & bit) != 0
        tab[sel] += tab[idx[sel] ^ bit]
    assert tab[(1 << N) - 2] == gl_order(n)
    return tab

@njit(cache=True)
def enumerate_canon(n, table):
    N = 1 << n
    full = 0
    for v in range(1, N):
        full |= 1 << v
    # masks for the bit-swap x <-> x ^ e_j
    M = np.zeros(n, dtype=np.int64)
    for j in range(n):
        m = 0
        for x in range(N):
            if (x >> j) & 1 == 0:
                m |= 1 << x
        M[j] = m
    G = np.zeros(N, dtype=np.int64)
    dims = np.zeros(N + 1, dtype=np.int64)
    nextc = np.zeros(N + 1, dtype=np.int64)
    cm = np.zeros(n, dtype=np.int64)
    used = 1
    leaves = 0
    allgood = 0
    sumS = 0
    x = 1
    dims[1] = 0
    nextc[1] = 1
    while x >= 1:
        d = dims[x]
        lim = N if d == n else (1 << d) + 1
        v = nextc[x]
        while v < lim and (used >> v) & 1:
            v += 1
        if v >= lim:
            x -= 1
            if x >= 1:
                used ^= 1 << G[x]
                nextc[x] = G[x] + 1
            continue
        G[x] = v
        used |= 1 << v
        nd = d + 1 if v == (1 << d) else d
        if x == N - 1:
            leaves += 1
            for k in range(n):
                m = 0
                for y in range(N):
                    if (G[y] >> k) & 1:
                        m |= 1 << y
                cm[k] = m
            good = 0
            for w in range(1, N):
                m = 0
                for k in range(n):
                    if (w >> k) & 1:
                        m ^= cm[k]
                ok = True
                for j in range(n):
                    s = 1 << j
                    sw = ((m >> s) & M[j]) | ((m & M[j]) << s)
                    if sw == m:
                        ok = False
                        break
                if ok:
                    good |= 1 << w
            if good == full:
                allgood += 1
            sumS += table[good]
            used ^= 1 << v
            nextc[x] = v + 1
            continue
        dims[x + 1] = nd
        nextc[x + 1] = 1
        x += 1
    return leaves, allgood, sumS

if __name__ == "__main__":
    from math import factorial
    for n in map(int, sys.argv[1:]):
        t0 = time.time()
        tab = basis_table(n)
        leaves, allgood, sumS = enumerate_canon(n, tab)
        N = 1 << n
        assert leaves * N * gl_order(n) == factorial(N), (leaves,)
        print(f"n={n} canonical={leaves} allgood={allgood} S*={N*gl_order(n)*allgood} S={N*sumS} "
              f"time={time.time()-t0:.1f}s", flush=True)
