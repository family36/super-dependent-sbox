"""D_2(n) for general n without enumerating functions.

D_2(n) = #{(f1, f2) : f1, f2 degenerate Boolean functions on F_2^n, (f1, f2) balanced onto F_2^2}.
[f degenerate] = sum_{J != 0} (-1)^(|J|+1) [f independent of x_J], so
    D_2 = sum_{J1, J2 != 0} (-1)^(|J1|+|J2|) B(J1, J2),
B(J1, J2) = #{(f1, f2): f_i independent of x_{J_i}, f1, f2, f1^f2 balanced}.
Let A_i = [n] \\ J_i, C = A_1 ∩ A_2, P_i = A_i \\ C, Z = J_1 ∩ J_2. Write f_i(c, p_i) and
W_i(c) = sum_{p_i} (-1)^{f_i(c, p_i)}. Then
    sum_x (-1)^{f1}      = 2^{|P2|+|Z|} sum_c W1(c),
    sum_x (-1)^{f2}      = 2^{|P1|+|Z|} sum_c W2(c),
    sum_x (-1)^{f1+f2}   = 2^{|Z|}      sum_c W1(c) W2(c),
and the number of choices of f_i(c, .) with a given W_i(c) = w is C(2^{|P_i|}, (2^{|P_i|} - w)/2).
So B = sum over (W1, W2) of prod_c mult1(W1(c)) mult2(W2(c)) [sum W1 = 0][sum W2 = 0][sum W1 W2 = 0],
computed by a DP over the 2^{|C|} values of c with state (sum W1, sum W2, sum W1 W2).
B depends only on (|J1 \\ J2|, |J2 \\ J1|, |J1 ∩ J2|).
"""
import sys
import time
from collections import defaultdict
from math import comb, factorial


def B(n, a, b, z):
    """|J1\\J2| = a, |J2\\J1| = b, |J1∩J2| = z. Then |P1| = b, |P2| = a, |C| = n - a - b - z."""
    p1, p2, c = b, a, n - a - b - z
    vals1 = [(w, comb(1 << p1, ((1 << p1) - w) // 2)) for w in range(-(1 << p1), (1 << p1) + 1, 2)]
    vals2 = [(w, comb(1 << p2, ((1 << p2) - w) // 2)) for w in range(-(1 << p2), (1 << p2) + 1, 2)]
    pairs = defaultdict(int)
    for w1, m1 in vals1:
        for w2, m2 in vals2:
            pairs[(w1, w2)] += m1 * m2
    dp = {(0, 0, 0): 1}
    for _ in range(1 << c):
        nxt = defaultdict(int)
        for (s1, s2, s12), cnt in dp.items():
            for (w1, w2), m in pairs.items():
                nxt[(s1 + w1, s2 + w2, s12 + w1 * w2)] += cnt * m
        dp = nxt
    return dp.get((0, 0, 0), 0)


def D2(n):
    total = 0
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for z in range(n + 1 - a - b):
                if a + z == 0 or b + z == 0:  # J1, J2 must be nonempty
                    continue
                ways = factorial(n) // (factorial(a) * factorial(b) * factorial(z) * factorial(n - a - b - z))
                total += (-1) ** (a + b + 2 * z) * ways * B(n, a, b, z)
    return total


def D1(n):
    return sum((-1) ** (m + 1) * comb(n, m) * (comb(1 << (n - m), 1 << (n - m - 1)) if n - m >= 1 else 0)
               for m in range(1, n + 1))


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        t = time.time()
        print(f"n={n}: D_1 = {D1(n)}, D_2 = {D2(n)}  ({time.time() - t:.1f}s)", flush=True)
