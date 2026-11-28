"""S*(n) = #{permutations F of F_2^n : every nonzero component v.F essentially depends on all variables}.

Derivation (Deg(F) = {v != 0 : v.F degenerate}):
  S*(n) = sum_F sum_{T ⊆ Deg(F)} (-1)^|T| = sum_T (-1)^|T| h(T),  h(T) = #{F : T ⊆ Deg(F)}.
  Group T by U = span T (dim d). Fixing a basis of U, F <-> (G, completion) where G : F_2^n -> F_2^d is the
  balanced map of the d basis components and there are X_d = ((2^(n-d))!)^(2^d) completions. Hence
    S*(n) = sum_d [n choose d]_2 X_d sum_{G balanced} phi_d(Deg G),
    phi_d(D) = sum_{T ⊆ D, span T = F_2^d} (-1)^|T|   (0 unless D spans F_2^d).
  Pairs (G, ordered basis beta ⊆ Deg G) correspond bijectively to pairs (G', B), G' = B G a d-tuple of
  degenerate functions jointly balanced (one of the C^n(d) tuples), B in GL(d); Deg G = (Deg G') B up to GL.
  Since phi_d and b(D) = #{ordered bases inside D} are GL-invariant,
    sum_G phi_d(Deg G) = |GL(d)| * sum_{G' in C^n(d)-tuples} phi_d(D(G')) / b(D(G')).
  phi_d(D) = sum over subspaces W with W ∩ D = ∅ of mu(W, F_2^d) = (-1)^k 2^(k(k-1)/2), k = d - dim W
  (Moebius inversion on the subspace lattice; checked against the subset definition for d <= 3).
Checked against brute force over all permutations for n = 2, 3.
"""
import itertools
import sys
import time
from fractions import Fraction
from math import comb, factorial

import numpy as np
from numba import njit


def degenerate_balanced(n):
    N = 1 << n
    out = set()
    for j in range(n):
        D = [i for i in range(n) if i != j]
        for ones in itertools.combinations(range(1 << (n - 1)), 1 << (n - 2)):
            ones = set(ones)
            out.add(sum(1 << x for x in range(N) if sum(((x >> i) & 1) << t for t, i in enumerate(D)) in ones))
    return np.array(sorted(out), dtype=np.uint64)


def var_masks(n):
    N = 1 << n
    return np.array([sum(1 << x for x in range(N) if not x >> j & 1) for j in range(n)], dtype=np.uint64)


@njit(cache=True)
def popc(x):
    c = 0
    while x:
        x &= x - np.uint64(1)
        c += 1
    return c


@njit(cache=True)
def is_degenerate(g, n, vm):
    for j in range(n):
        if ((g >> np.uint64(1 << j)) ^ g) & vm[j] == 0:
            return True
    return False


@njit(cache=True)
def enumerate_tuples(funcs, n, d, vm, counts):
    """Enumerate all ordered d-tuples of degenerate balanced functions that are jointly balanced;
    counts[D] += 1 where bit (u-1) of D is set iff u.G is degenerate (u = 1..2^d-1)."""
    N = 1 << n
    full = (np.uint64(1) << np.uint64(N)) - np.uint64(1) if N < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
    m = funcs.shape[0]
    idx = np.zeros(d, dtype=np.int64)
    cells = np.zeros((d + 1, 1 << d), dtype=np.uint64)
    cells[0, 0] = full
    chosen = np.zeros(d, dtype=np.uint64)
    level = 0
    idx[0] = 0
    total = 0
    while level >= 0:
        if idx[level] >= m:
            level -= 1
            if level >= 0:
                idx[level] += 1
            continue
        f = funcs[idx[level]]
        half = N >> (level + 1)
        ok = True
        nc = 1 << level
        for c in range(nc):
            a = cells[level, c] & f
            if popc(a) != half:
                ok = False
                break
            cells[level + 1, 2 * c] = a
            cells[level + 1, 2 * c + 1] = cells[level, c] & (full ^ f)
        if not ok:
            idx[level] += 1
            continue
        chosen[level] = f
        if level == d - 1:
            D = 0
            for u in range(1, 1 << d):
                g = np.uint64(0)
                for i in range(d):
                    if (u >> i) & 1:
                        g ^= chosen[i]
                if is_degenerate(g, n, vm):
                    D |= 1 << (u - 1)
            counts[D] += 1
            total += 1
            idx[level] += 1
        else:
            level += 1
            idx[level] = 0
    return total


def subspaces(d):
    """All subspaces of F_2^d as frozensets of nonzero vectors, with their dimension."""
    out = {frozenset(): 0}
    frontier = [frozenset()]
    for k in range(1, d + 1):
        nxt = []
        seen = set()
        for W in frontier:
            for v in range(1, 1 << d):
                if v in W:
                    continue
                new = set(W) | {v} | {v ^ w for w in W}
                fs = frozenset(new)
                if fs not in seen:
                    seen.add(fs)
                    nxt.append(fs)
                    out[fs] = k
        frontier = nxt
    return out


def phi(D, d, subs):
    tot = 0
    for W, k in subs.items():
        if not (W & D):
            c = d - k
            tot += (-1) ** c * 2 ** (c * (c - 1) // 2)
    return tot


def phi_brute(D, d):
    D = sorted(D)
    tot = 0
    for r in range(len(D) + 1):
        for T in itertools.combinations(D, r):
            span = {0}
            for v in T:
                span |= {v ^ s for s in span}
            if len(span) == 1 << d:
                tot += (-1) ** r
    return tot


def ordered_bases(D, d):
    D = sorted(D)

    def rec(span, k):
        if k == d:
            return 1
        return sum(rec(span | {v ^ s for s in span}, k + 1) for v in D if v not in span)
    return rec(frozenset({0}), 0)


def gl_order(d):
    r = 1
    for i in range(d):
        r *= (1 << d) - (1 << i)
    return r


def gauss_binom(n, d):
    num = den = 1
    for i in range(d):
        num *= (1 << (n - i)) - 1
        den *= (1 << (i + 1)) - 1
    return num // den


def S_star(n, verbose=True):
    funcs = degenerate_balanced(n)
    vm = var_masks(n)
    total = Fraction(factorial(1 << n))  # d = 0
    for d in range(1, n + 1):
        t = time.time()
        counts = np.zeros(1 << ((1 << d) - 1), dtype=np.int64)
        tot = enumerate_tuples(funcs, n, d, vm, counts)
        subs = subspaces(d)
        acc = Fraction(0)
        for D in np.nonzero(counts)[0]:
            Dset = frozenset(u for u in range(1, 1 << d) if (int(D) >> (u - 1)) & 1)
            p = phi(Dset, d, subs)
            if p:
                acc += Fraction(p * int(counts[D]), ordered_bases(Dset, d))
        term = gauss_binom(n, d) * factorial(1 << (n - d)) ** (1 << d) * gl_order(d) * acc
        total += term
        if verbose:
            print(f"  d={d}: {tot} tuples (= C^{n}({d})), {np.count_nonzero(counts)} distinct D, term {term} "
                  f"({time.time() - t:.1f}s)", flush=True)
    assert total.denominator == 1
    return int(total)


def brute(n):
    N = 1 << n
    vm = [sum(1 << x for x in range(N) if not x >> j & 1) for j in range(n)]
    cnt = 0
    for p in itertools.permutations(range(N)):
        ok = True
        for v in range(1, N):
            g = sum(1 << x for x in range(N) if bin(p[x] & v).count("1") & 1)
            if any(((g >> (1 << j)) ^ g) & vm[j] == 0 for j in range(n)):
                ok = False
                break
        cnt += ok
    return cnt


if __name__ == "__main__":
    for d in (1, 2, 3):
        subs = subspaces(d)
        for r in range(1 << ((1 << d) - 1)):
            D = frozenset(u for u in range(1, 1 << d) if r >> (u - 1) & 1)
            assert phi(D, d, subs) == phi_brute(D, d)
    print("phi: subspace formula == subset definition for d <= 3")
    for n in map(int, sys.argv[1:]):
        print(f"n={n}:", flush=True)
        s = S_star(n)
        print(f"S*({n}) = {s}  (fraction of (2^n)!: {s / factorial(1 << n):.9f})", flush=True)
        if n <= 3:
            b = brute(n)
            print(f"  brute force: {b}  {'OK' if b == s else 'MISMATCH'}", flush=True)
