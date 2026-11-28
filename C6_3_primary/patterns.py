"""Orbits of 3-row ignore patterns (J1, J2, J3) under S_n (variables) x S_3 (rows).

A pattern is determined up to S_n by the 'Venn vector' c[t], t in {0..7}: number of variables j whose membership
(j in J1, j in J2, j in J3) is t (bit i = j in J_{i+1}).  Rows permute the bits of t.
"""
from itertools import permutations, product
from math import factorial, prod


def compositions(n, parts):
    if parts == 1:
        yield (n,)
        return
    for a in range(n + 1):
        for rest in compositions(n - a, parts - 1):
            yield (a,) + rest


def permute_bits(t, perm):
    r = 0
    for i in range(3):
        if t >> i & 1:
            r |= 1 << perm[i]
    return r


def canon(c):
    best = None
    for perm in permutations(range(3)):
        d = [0] * 8
        for t in range(8):
            d[permute_bits(t, perm)] = c[t]
        d = tuple(d)
        if best is None or d < best:
            best = d
    return best


def masks_from_venn(c):
    """A concrete (J1, J2, J3) for the Venn vector (variables assigned in order of t)."""
    J = [0, 0, 0]
    j = 0
    for t in range(8):
        for _ in range(c[t]):
            for i in range(3):
                if t >> i & 1:
                    J[i] |= 1 << j
            j += 1
    return J


def orbits(n):
    """Yield (venn, ordered-pattern count, sign, masks) for patterns with all rows nonempty and not Hall-zero."""
    seen = {}
    for c in compositions(n, 8):
        J = masks_from_venn(c)
        if any(x == 0 for x in J):
            continue
        cc = canon(c)
        cnt = factorial(n) // prod(factorial(x) for x in c)
        seen.setdefault(cc, [0, None])
        seen[cc][0] += cnt
    for cc, (cnt, _) in sorted(seen.items()):
        J = masks_from_venn(cc)
        sizes = [bin(x).count("1") for x in J]
        sign = (-1) ** (sum(sizes) + 3)
        inter = [J[0] & J[1], J[0] & J[2], J[1] & J[2]]
        zero = (max(sizes) > n - 1 or max(bin(x).count("1") for x in inter) > n - 2
                or bin(J[0] & J[1] & J[2]).count("1") > n - 3)
        yield cc, cnt, sign, J, zero


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1])
    tot = 0
    nz = 0
    for cc, cnt, sign, J, zero in orbits(n):
        tot += cnt
        nz += not zero
    print(n, "orbits nonzero:", nz, "ordered patterns:", tot, "expected:", (2 ** n - 1) ** 3)
