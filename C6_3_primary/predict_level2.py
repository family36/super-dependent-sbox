"""Task 3a, refined: u_3 including all terms with |J_i| <= 2 (exact cumulants of the indicator events).
kappa(A1,A2,A3) = P123 - P12 P3 - P13 P2 - P23 P1 + 2 P1 P2 P3 with P_i = q_{J_i}, P_ij from the 2-row block DP
(work/d2_general.B), P123 = M / multinomial(K; K/8 x 8) from the 3-row engines.
Ordered triples are grouped by Venn orbits (patterns.py); the cumulant depends only on the orbit."""
import sys, json, os
from fractions import Fraction as Fr
from math import factorial, comb
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from d2_general import B as B2
from patterns import orbits
from blockcount import M_pattern
from r1dp import M_R1
from twobody import multinom

data = {4: (252, 31000, 1687296), 5: (63700, 1277145000, 5088826059360), 6: (3606290612, 2786452083993019880, None)}
pc = lambda J: bin(J).count("1")
for n in map(int, sys.argv[1:]):
    C1, C2, C3 = data[n]
    K = 1 << n
    P = lambda k, C: Fr(C * factorial(K >> k) ** (1 << k), factorial(K))
    p1, p2 = P(1, C1), P(2, C2)
    u2 = p2 - p1 ** 2
    cache = json.load(open(f"run{n}_results.json")) if os.path.exists(f"run{n}_results.json") else {}
    qJ = lambda J: Fr(comb(K >> pc(J), K >> (pc(J) + 1)), comb(K, K // 2))
    P2 = lambda A, Bm: Fr(B2(n, pc(A & ~Bm), pc(Bm & ~A), pc(A & Bm)), multinom(K, [K // 4] * 4))
    den3 = multinom(K, [K // 8] * 8)
    by = {}
    for cc, cnt, sign, J, zero in orbits(n):
        sz = [pc(x) for x in J]
        if max(sz) > 2:
            continue
        key = ",".join(map(str, cc))
        if key in cache:
            M = int(cache[key]["M"])
        elif zero:
            M = 0
        else:
            lc = sum(2 ** (pc(J[0] | J[1] | J[2]) - s) for s in sz)
            M = M_pattern(n, J) if lc <= 22 else M_R1(n, J, max(range(3), key=lambda i: sz[i]))
        P123 = Fr(M, den3)
        a, b, c = J
        kap = P123 - P2(a, b) * qJ(c) - P2(a, c) * qJ(b) - P2(b, c) * qJ(a) + 2 * qJ(a) * qJ(b) * qJ(c)
        lvl = sum(1 for s in sz if s == 2)
        by[lvl] = by.get(lvl, 0) + cnt * sign * kap
    u3 = 0
    for lvl in sorted(by):
        u3 += by[lvl]
        pred = (p1 ** 3 + 3 * p1 * u2 + u3) / P(3, 1)
        s = f"n={n} rows with |J|=2 up to {lvl}: u3 = {float(u3):.6e}  C^n(3) pred = {float(pred):.15e}"
        if C3:
            s += f"  rel.err = {float(pred / C3 - 1):.3e}"
        print(s, flush=True)
