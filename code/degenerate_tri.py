"""D_3, D_4, D_5 via triangle counting (faster replacement for count_ab in degenerate_fast.py).

Fact: (g_1..g_k) is jointly balanced  <=>  g_S = XOR_{i in S} g_i is balanced for every nonempty S.
Fix the prefix (a, b) (jointly balanced). For further rows f3, f4, f5 the conditions are:
  single:  f, f^a, f^b, f^a^b balanced                       (f in L3)
  pair:    fi^fj^s balanced for s in {0, a, b, a^b}           (edge i-j)
  triple:  f3^f4^f5^s balanced for s in {0, a, b, a^b}
All conditions are invariant under complementing any single row, and symmetric in the order of
f3, f4, f5. So with L3' = members of L3 with f(0) = 0 (one per complementary pair):
  D_3 part = 2 |L3'|,   D_4 part = 4 * 2 * #edges,   D_5 part = 8 * 6 * #good triangles.
"""
import sys
import time

import numpy as np
from numba import njit, prange

sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")
import degenerate_fast as dfast  # noqa: E402

M1 = np.uint64(0x5555555555555555)
M2 = np.uint64(0x3333333333333333)
M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
H01 = np.uint64(0x0101010101010101)


@njit(cache=True, inline="always")
def pc(x):
    x = x - ((x >> np.uint64(1)) & M1)
    x = (x & M2) + ((x >> np.uint64(2)) & M2)
    x = (x + (x >> np.uint64(4))) & M4
    return (x * H01) >> np.uint64(56)


@njit(cache=True)
def tri_ab(funcs, a, b, half, depth):
    ab = a ^ b
    m0 = funcs.shape[0]
    L = np.empty(m0, dtype=np.uint64)
    m = 0
    for i in range(m0):
        f = funcs[i]
        if (f & np.uint64(1)) == 0 and pc(f ^ a) == half and pc(f ^ b) == half and pc(f ^ ab) == half:
            L[m] = f
            m += 1
    if depth < 2:
        return m, 0, 0
    W = (m + 63) // 64
    adj = np.zeros((m, W), dtype=np.uint64)
    edges = 0
    for i in range(m):
        fi = L[i]
        for j in range(i + 1, m):
            x = fi ^ L[j]
            if pc(x) == half and pc(x ^ a) == half and pc(x ^ b) == half and pc(x ^ ab) == half:
                adj[i, j >> 6] |= np.uint64(1) << np.uint64(j & 63)
                adj[j, i >> 6] |= np.uint64(1) << np.uint64(i & 63)
                edges += 1
    if depth < 3:
        return m, edges, 0
    tris = 0
    for i in range(m):
        for j in range(i + 1, m):
            if (adj[i, j >> 6] >> np.uint64(j & 63)) & np.uint64(1):
                x = L[i] ^ L[j]
                for w in range(j >> 6, W):
                    c = adj[i, w] & adj[j, w]
                    if w == (j >> 6):
                        sh = (j & 63) + 1
                        if sh == 64:
                            c = np.uint64(0)
                        else:
                            c &= ~((np.uint64(1) << np.uint64(sh)) - np.uint64(1))
                    while c:
                        low = c & (~c + np.uint64(1))
                        k = (w << 6) + int(pc(low - np.uint64(1)))
                        c ^= low
                        y = x ^ L[k]
                        if pc(y) == half and pc(y ^ a) == half and pc(y ^ b) == half and pc(y ^ ab) == half:
                            tris += 1
    return m, edges, tris


@njit(parallel=True, cache=True)
def tri_many(funcs, A, B, half, depth):
    n = A.shape[0]
    out = np.zeros((n, 3), dtype=np.int64)
    for i in prange(n):
        r = tri_ab(funcs, A[i], B[i], half, depth)
        out[i, 0] = r[0]
        out[i, 1] = r[1]
        out[i, 2] = r[2]
    return out


def prefixes(n):
    """Same (f1, f2) orbit reps and weights as degenerate_fast.run."""
    N = 1 << n
    full = np.uint64((1 << N) - 1)
    funcs = dfast.degenerate_balanced(n)
    G = dfast.group_H(n)
    reps1 = dfast.orbit_reps(funcs, lambda f: dfast.images(G, np.uint64(f), N, full))
    D1 = sum(w for _, w in reps1)
    D2 = 0
    A, B, Wt = [], [], []
    for a, wa in reps1:
        a64 = np.uint64(a)
        Ka = np.array([g for g in range(G.shape[0]) if int(dfast.apply(G, g, a64, N)) in (a, int(full) ^ a)], dtype=np.int64)
        GK = G[Ka]
        L2 = [int(f) for f in funcs if bin(int(f) & a).count("1") == N // 4]
        reps2 = dfast.orbit_reps(L2, lambda f: dfast.images(GK, np.uint64(f), N, full))
        D2 += wa * sum(w for _, w in reps2)
        for b, wb in reps2:
            A.append(a); B.append(b); Wt.append(wa * wb)
    return funcs, D1, D2, np.array(A, dtype=np.uint64), np.array(B, dtype=np.uint64), Wt


def run(n, limit=None):
    from math import comb, factorial
    N = 1 << n
    t0 = time.time()
    funcs, D1, D2, A, B, Wt = prefixes(n)
    if limit:
        A, B, Wt = A[:limit], B[:limit], Wt[:limit]
    t1 = time.time()
    res = tri_many(funcs, A, B, np.uint64(N // 2), n - 2)
    D3 = D4 = D5 = 0
    for w, (m, e, t) in zip(Wt, res.tolist()):
        D3 += w * 2 * m
        D4 += w * 8 * e
        D5 += w * 48 * t
    D = [1, D1, D2, D3, D4, D5][: n + 1]
    S = sum((-1) ** r * comb(n, r) * D[r] * factorial(1 << (n - r)) ** (1 << r) for r in range(n + 1))
    print(f"n={n}: setup {t1 - t0:.0f}s, main {time.time() - t1:.1f}s, {len(A)} prefixes", flush=True)
    return D, S


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        D, S = run(n)
        print(f"n={n}: D = {D}")
        print(f"S({n}) = {S}", flush=True)
