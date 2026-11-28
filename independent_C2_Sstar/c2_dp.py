r"""C^n(2) by inclusion-exclusion over (J1,J2) with an explicit coset-weight DP.

N(J1,J2) = #{(f1,f2) balanced pair, f1 invariant under V_J1, f2 under V_J2}.
Write I=J1&J2 (size i), A=J1\I (a), B=J2\I (b), C=rest (c).  f1 depends on (x_B,x_C),
f2 on (x_A,x_C).  For each x_C let p = #{x_B: f1=1} in [0,2^b], q = #{x_A: f2=1} in [0,2^a].
Balanced <=> sum p = 2^{b+c-1}, sum q = 2^{a+c-1}, sum p*q = 2^{a+b+c-2}.
Weight of a (p,q) choice at one x_C: C(2^b,p)*C(2^a,q).
"""
from math import comb, factorial
import sys

def N(i, a, b, c):
    m = a + b + c
    if m < 2:
        return 0
    tp, tq, tpq = 2 ** (b + c - 1), 2 ** (a + c - 1), 2 ** (m - 2)
    choices = [(p, q, comb(2 ** b, p) * comb(2 ** a, q))
               for p in range(2 ** b + 1) for q in range(2 ** a + 1)]
    dp = {(0, 0, 0): 1}
    for _ in range(2 ** c):
        nd = {}
        for (sp, sq, spq), w in dp.items():
            for p, q, cw in choices:
                s1, s2, s3 = sp + p, sq + q, spq + p * q
                if s1 > tp or s2 > tq or s3 > tpq:
                    continue
                k = (s1, s2, s3)
                nd[k] = nd.get(k, 0) + w * cw
        dp = nd
    return dp.get((tp, tq, tpq), 0)

def C2(n, verbose=False):
    tot = 0
    for i in range(n + 1):
        for a in range(n - i + 1):
            for b in range(n - i - a + 1):
                c = n - i - a - b
                if i + a == 0 or i + b == 0:
                    continue
                mult = factorial(n) // (factorial(i) * factorial(a) * factorial(b) * factorial(c))
                v = N(i, a, b, c)
                if verbose:
                    print(n, (i, a, b, c), mult, v, flush=True)
                tot += (-1) ** (a + b) * mult * v
    return tot

if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        print(n, C2(n), flush=True)
