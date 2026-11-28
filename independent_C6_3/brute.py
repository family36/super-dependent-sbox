"""Naive counts for checking.
 - N_brute(cnt, n): enumerate all triples of invariant functions (as 2^n-bit masks) and test joint balance.
 - C3_direct(n): C^n(3) without inclusion-exclusion: all ordered triples of balanced degenerate functions."""
import numpy as np, numba as nb


def rep_J(cnt):
    J = [0, 0, 0]
    j = 0
    for T in range(8):
        for _ in range(cnt[T]):
            for i in range(3):
                if T >> i & 1:
                    J[i] |= 1 << j
            j += 1
    return J


def inv_funcs(n, Jmask):
    N = 1 << n
    reps = [x for x in range(N) if x & Jmask == 0]
    W = [x for x in range(N) if x & ~Jmask == 0]
    out = []
    for bits in range(1 << len(reps)):
        m = 0
        for i, r in enumerate(reps):
            if bits >> i & 1:
                for w in W:
                    m |= 1 << (r | w)
        out.append(m)
    return np.array(out, dtype=np.uint64)


@nb.njit(cache=True)
def pc(x):
    c = 0
    while x:
        x &= x - np.uint64(1)
        c += 1
    return c


@nb.njit(parallel=True, cache=True)
def count_triples(F1, F2, F3, n):
    N = 1 << n
    full = np.uint64(0xFFFFFFFFFFFFFFFF) if N == 64 else np.uint64((1 << N) - 1)
    h = N // 2
    q = N // 4
    e = N // 8
    tot = np.zeros(F1.shape[0], dtype=np.int64)
    for i in nb.prange(F1.shape[0]):
        a = F1[i]
        if pc(a) != h:
            continue
        na = full & ~a
        s = 0
        for b in F2:
            if pc(b) != h or pc(a & b) != q:
                continue
            nb_ = full & ~b
            cells = (a & b, a & nb_, na & b, na & nb_)
            for c in F3:
                if pc(c) != h:
                    continue
                ok = True
                for k in range(4):
                    if pc(cells[k] & c) != e:
                        ok = False
                        break
                if ok:
                    s += 1
        tot[i] = s
    return tot.sum()


def N_brute(cnt, n):
    J = rep_J(cnt)
    F = [inv_funcs(n, Jm) for Jm in J]
    return int(count_triples(F[0], F[1], F[2], n))


def C3_direct(n):
    """all balanced functions that ignore at least one variable"""
    N = 1 << n
    S = set()
    for j in range(n):
        for f in inv_funcs(n, 1 << j):
            if bin(int(f)).count('1') == N // 2:
                S.add(int(f))
    F = np.array(sorted(S), dtype=np.uint64)
    return len(F), int(count_triples(F, F, F, n))
