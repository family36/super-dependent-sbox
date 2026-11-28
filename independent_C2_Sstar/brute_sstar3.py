"""Naive check over all (2^n)! permutations for n=2,3: S*(n) and S(n), straight from the definitions."""
import itertools
def depends(f, n, j):
    return any(f[x] != f[x ^ (1 << j)] for x in range(1 << n))
for n in (2, 3):
    N = 1 << n; ss = s = 0
    for F in itertools.permutations(range(N)):
        comp = lambda v: [bin(v & F[x]).count("1") & 1 for x in range(N)]
        ss += all(depends(comp(v), n, j) for v in range(1, N) for j in range(n))
        s += all(depends(comp(1 << k), n, j) for k in range(n) for j in range(n))
    print(n, "S*", ss, "S", s)
