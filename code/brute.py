"""Brute-force S(n) for n<=3: count permutations of F_2^n whose every coordinate depends on every variable.
Also tabulates the dependency-graph distribution (used later to test faster methods)."""
import itertools, sys
from collections import Counter

def dep_graph(perm, n):
    # bit i of mask[k] set iff coordinate k depends on variable i
    masks = []
    for k in range(n):
        m = 0
        for i in range(n):
            for x in range(1 << n):
                if not (x >> i) & 1 and ((perm[x] >> k) & 1) != ((perm[x | (1 << i)] >> k) & 1):
                    m |= 1 << i; break
        masks.append(m)
    return tuple(masks)

def run(n):
    full = (1 << n) - 1
    c = Counter()
    for p in itertools.permutations(range(1 << n)):
        c[dep_graph(p, n)] += 1
    S = c[tuple([full] * n)]
    return S, c

if __name__ == "__main__":
    for n in (1, 2, 3):
        S, c = run(n)
        print(n, S, "distinct graphs:", len(c))
