"""Number of permutations of F_2^n with exactly m degenerate coordinate functions, m = 0..n.

Let T_k = C(n,k) C^n(k) ((2^(n-k))!)^(2^k) = sum over k-sets K of #{F : rows in K degenerate}.
By the standard inclusion-exclusion for "exactly m of the events hold",
    E_m = sum_{k >= m} (-1)^(k-m) C(k, m) T_k.
E_0 = S(n). Checked against brute force for n = 2, 3.
"""
import itertools
from math import comb, factorial

C = {
    1: [1, 2],
    2: [1, 4, 8],
    3: [1, 12, 120, 768],
    4: [1, 252, 31000, 1687296, 37804032],
    5: [1, 63700, 1277145000, 5088826059360, 3450892322434560, 630999279088619520],
}


def distribution(n):
    T = [comb(n, k) * C[n][k] * factorial(1 << (n - k)) ** (1 << k) for k in range(n + 1)]
    return [sum((-1) ** (k - m) * comb(k, m) * T[k] for k in range(m, n + 1)) for m in range(n + 1)]


def brute(n):
    N = 1 << n
    out = [0] * (n + 1)
    for p in itertools.permutations(range(N)):
        deg = 0
        for k in range(n):
            if any(all(((p[x] >> k) & 1) == ((p[x ^ (1 << j)] >> k) & 1) for x in range(N)) for j in range(n)):
                deg += 1
        out[deg] += 1
    return out


if __name__ == "__main__":
    for n in (2, 3):
        assert distribution(n) == brute(n), (n, distribution(n), brute(n))
        print(f"n={n}: brute force agrees")
    for n in range(1, 6):
        E = distribution(n)
        tot = factorial(1 << n)
        assert sum(E) == tot and all(e >= 0 for e in E)
        print(f"n={n}:")
        for m, e in enumerate(E):
            print(f"  exactly {m} degenerate: {e}  ({e / tot:.6e})")
