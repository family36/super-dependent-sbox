"""Classes of (J1,J2,J3) (nonempty subsets of [n]) under S_n x S_3.
Type of variable j: T(j) = {i : j in J_i} as a 3-bit mask. A class = type-count vector cnt[0..7] modulo S_3."""
import itertools
from math import factorial

PERMS3 = list(itertools.permutations(range(3)))

def perm_mask(T, p):
    return sum(1 << p[i] for i in range(3) if T >> i & 1)

def canon(cnt):
    best = None
    for p in PERMS3:
        c = [0]*8
        for T in range(8):
            c[perm_mask(T, p)] += cnt[T]
        c = tuple(c)
        if best is None or c < best: best = c
    return best

def compositions(n, k):
    if k == 1:
        yield (n,); return
    for a in range(n+1):
        for rest in compositions(n-a, k-1):
            yield (a,)+rest

def classes(n):
    """dict canon cnt -> (multiplicity = number of ordered (J1,J2,J3), sign)."""
    out = {}
    tot = 0
    for cnt in compositions(n, 8):
        J = [sum(cnt[T] for T in range(8) if T >> i & 1) for i in range(3)]
        if min(J) == 0: continue
        m = factorial(n)
        for c in cnt: m //= factorial(c)
        tot += m
        s = (-1)**(sum(J)+3)
        key = canon(cnt)
        if key in out:
            assert out[key][1] == s
            out[key] = (out[key][0]+m, s)
        else:
            out[key] = (m, s)
    assert tot == (2**n-1)**3
    return out

if __name__ == "__main__":
    for n in range(3, 7):
        print(n, len(classes(n)))
