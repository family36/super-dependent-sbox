"""Fast D_r (r <= 5) for S(n) = sum_r (-1)^r C(n,r) D_r ((2^(n-r))!)^(2^r)  (see degenerate_rows.py).

D_r = number of ordered r-tuples (f_1..f_r) of degenerate balanced Boolean functions on F_2^n whose
joint map to F_2^r is balanced.

Symmetry used (each maps valid tuples with a given prefix bijectively onto valid tuples):
  Gamma = H x C2, H = {x -> pi(x) xor c} (variable permutations and translations, |H| = 2^n n!),
  C2 = complementing one row. H acts on all rows at once; complements act row by row.
  D_r = sum over Gamma-orbit reps a of f_1:  |Gamma a| * N(a)
  N(a) = sum over K_a-orbit reps b of f_2:   |K_a b| * N(a, b),
     K_a = {(h, e1, e2): h(a complemented by e1) = a}, acting on f_2 by f_2 -> h(f_2) complemented by e2.
  N(a, b) for r = 3, 4, 5 is computed by nested enumeration inside the candidate list L3(a, b)
  (a function that halves the refined cells also halves the coarser cells, so L_{i+1} is a subset of L_i).
"""
import sys
import time
from itertools import combinations, permutations
from math import comb, factorial

import numpy as np
from numba import njit, prange


def degenerate_balanced(n):
    N = 1 << n
    out = set()
    for j in range(n):
        D = [i for i in range(n) if i != j]
        for ones in combinations(range(1 << (n - 1)), 1 << (n - 2)):
            ones = set(ones)
            out.add(sum(1 << x for x in range(N) if sum(((x >> i) & 1) << t for t, i in enumerate(D)) in ones))
    return np.array(sorted(out), dtype=np.uint64)


def group_H(n):
    N = 1 << n
    G = []
    for pi in permutations(range(n)):
        for c in range(N):
            G.append([sum(((x >> j) & 1) << pi[j] for j in range(n)) ^ c for x in range(N)])
    return np.array(G, dtype=np.int64)


@njit(cache=True)
def popcount(x):
    c = 0
    while x:
        x &= x - np.uint64(1)
        c += 1
    return c


@njit(cache=True)
def apply(G, g, f, N):
    out = np.uint64(0)
    for x in range(N):
        if (f >> np.uint64(x)) & np.uint64(1):
            out |= np.uint64(1) << np.uint64(G[g, x])
    return out


@njit(cache=True)
def images(G, f, N, full):
    m = G.shape[0]
    out = np.empty(2 * m, dtype=np.uint64)
    for g in range(m):
        y = apply(G, g, f, N)
        out[2 * g] = y
        out[2 * g + 1] = full ^ y
    return out


@njit(cache=True)
def halves_all(f, cells, ncells, half):
    for i in range(ncells):
        if popcount(f & cells[i]) != half:
            return False
    return True


@njit(cache=True)
def count_ab(funcs, a, b, N, full, depth):
    """Returns (|L3|, sum |L4|, sum #f5) for prefix (a, b). depth = how many further rows exist (n - 2)."""
    cells2 = np.empty(4, dtype=np.uint64)
    cells2[0] = a & b
    cells2[1] = a & (full ^ b)
    cells2[2] = (full ^ a) & b
    cells2[3] = (full ^ a) & (full ^ b)
    L3 = np.empty(funcs.shape[0], dtype=np.uint64)
    n3 = 0
    for i in range(funcs.shape[0]):
        if halves_all(funcs[i], cells2, 4, N // 8):
            L3[n3] = funcs[i]
            n3 += 1
    s4 = 0
    s5 = 0
    if depth >= 2:
        cells3 = np.empty(8, dtype=np.uint64)
        cells4 = np.empty(16, dtype=np.uint64)
        L4 = np.empty(n3, dtype=np.uint64)
        for i in range(n3):
            f3 = L3[i]
            for k in range(4):
                cells3[2 * k] = cells2[k] & f3
                cells3[2 * k + 1] = cells2[k] & (full ^ f3)
            n4 = 0
            for j in range(n3):
                if halves_all(L3[j], cells3, 8, N // 16):
                    L4[n4] = L3[j]
                    n4 += 1
            s4 += n4
            if depth >= 3:
                for j in range(n4):
                    f4 = L4[j]
                    for k in range(8):
                        cells4[2 * k] = cells3[k] & f4
                        cells4[2 * k + 1] = cells3[k] & (full ^ f4)
                    for t in range(n4):
                        if halves_all(L4[t], cells4, 16, N // 32):
                            s5 += 1
    return n3, s4, s5


@njit(parallel=True, cache=True)
def count_many(funcs, A, B, N, full, depth):
    m = A.shape[0]
    out = np.zeros((m, 3), dtype=np.int64)
    for i in prange(m):
        r = count_ab(funcs, A[i], B[i], N, full, depth)
        out[i, 0] = r[0]
        out[i, 1] = r[1]
        out[i, 2] = r[2]
    return out


def orbit_reps(items, gens_images):
    """items: iterable of uint64; gens_images(f) -> array of images (orbit, possibly with repeats)."""
    seen = set()
    reps = []
    for f in items:
        f = int(f)
        if f in seen:
            continue
        orb = set(int(y) for y in gens_images(f))
        orb.add(f)
        seen |= orb
        reps.append((f, len(orb)))
    return reps


def run(n, verbose=True):
    N = 1 << n
    full = np.uint64((1 << N) - 1) if N < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
    funcs = degenerate_balanced(n)
    G = group_H(n)
    t0 = time.time()
    reps1 = orbit_reps(funcs, lambda f: images(G, np.uint64(f), N, full))
    if verbose:
        print(f"n={n}: {len(funcs)} degenerate balanced functions, {len(reps1)} f1-orbits", flush=True)
    D = [1, sum(w for _, w in reps1), 0, 0, 0, 0]
    A, B, W = [], [], []
    for a, wa in reps1:
        a64 = np.uint64(a)
        # K_a: h with h(a) in {a, ~a}
        Ka = [g for g in range(G.shape[0]) if int(apply(G, g, a64, N)) in (a, int(full) ^ a)]
        Ka = np.array(Ka, dtype=np.int64)
        GK = G[Ka]
        L2 = [int(f) for f in funcs if bin(int(f) & a).count("1") == N // 4]
        reps2 = orbit_reps(L2, lambda f: images(GK, np.uint64(f), N, full))
        D[2] += wa * sum(w for _, w in reps2)
        for b, wb in reps2:
            A.append(a); B.append(b); W.append(wa * wb)
    if verbose:
        print(f"  D_2 = {D[2]}; {len(A)} (f1, f2)-orbit reps; setup {time.time() - t0:.0f}s", flush=True)
    if n >= 3:
        t1 = time.time()
        res = count_many(funcs, np.array(A, dtype=np.uint64), np.array(B, dtype=np.uint64), N, full, n - 2)
        for (w, (c3, c4, c5)) in zip(W, res.tolist()):
            D[3] += w * c3
            D[4] += w * c4
            D[5] += w * c5
        if verbose:
            print(f"  main loop {time.time() - t1:.0f}s", flush=True)
    D = D[: n + 1]
    S = sum((-1) ** r * comb(n, r) * D[r] * factorial(1 << (n - r)) ** (1 << r) for r in range(n + 1))
    return D, S


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        D, S = run(n)
        print(f"n={n}: D = {D}")
        print(f"S({n}) = {S}", flush=True)
