"""Task 3a: predict p_3 and C^6(3) from exact p_1, p_2 and the single-ignore 3-body cumulant.

[f_i degenerate] = sum_J (-1)^{|J|+1} [f_i ignores J] is linear in the indicators, so the joint cumulant
u_3 = kappa(D_1, D_2, D_3) = sum_{J1,J2,J3} prod(-1)^{|J_i|+1} kappa(A_{1,J1}, A_{2,J2}, A_{3,J3}).
Keeping only |J_i| = 1:  u_3 ~ q^3 (6 U_aaa + 90 U_aab + 120 U_abc), U = rho-combination of the Ursell function.
Then p_3 = p_1^3 + 3 p_1 u_2 + u_3 (u_2 = p_2 - p_1^2) and C^6(3) = p_3 (64)! / ((8!)^8).
Second estimate: 'level-1 + level-2 truncation' of the inclusion-exclusion itself, using the exact M of all
orbits with max |J_i| <= 2 (needs run6_results.json).
"""
import json, os
from fractions import Fraction as Fr
from math import factorial
from twobody import rho_s_exact, rho_d_exact, q_exact
from threebody import M_aaa, M_aab, rho
from blockcount import M_pattern

n = 6
K = 64
C1, C2 = 3606290612, 2786452083993019880
p1 = Fr(C1 * factorial(32) ** 2, factorial(64))
p2 = Fr(C2 * factorial(16) ** 4, factorial(64))
u2 = p2 - p1 ** 2
q = q_exact(n)
rs, rd = rho_s_exact(n), rho_d_exact(n)
raaa, raab, rabc = rho(n, M_aaa(n)), rho(n, M_aab(n)), rho(n, M_pattern(n, [1, 2, 4]))
Uaaa, Uaab, Uabc = raaa - 3 * rs + 2, raab - rs - 2 * rd + 2, rabc - 3 * rd + 2
u3 = q ** 3 * (6 * Uaaa + 90 * Uaab + 120 * Uabc)
p3 = p1 ** 3 + 3 * p1 * u2 + u3
norm = Fr(factorial(64), factorial(8) ** 8)
C3_pred = p3 * norm
out = dict(p1=float(p1), p2=float(p2), u2=float(u2), q=float(q), U_aaa=float(Uaaa), U_aab=float(Uaab),
           U_abc=float(Uabc), u3_single=float(u3), p3_pred=float(p3), C63_pred=f"{float(C3_pred):.15e}",
           u3_over_p3=float(u3 / p3), p1cube_over_p3=float(p1 ** 3 / p3))
# crude size of the neglected |J|=2 part of u_3: one row with |J|=2 replaces q by q_2 (n choose 2 ways), sign -1
q2 = Fr(factorial(16), factorial(8) ** 2) / Fr(factorial(64), factorial(32) ** 2)  # C(16,8)/C(64,32)
out["q2_over_q"] = float(q2 / q)
out["rel_err_est"] = float(3 * 15 * q2 / (6 * q))  # relative correction to u_3 if 3-body ratios similar
print(json.dumps(out, indent=1))
if os.path.exists("run6_results.json"):
    res = json.load(open("run6_results.json"))
    lev = {}
    for k, v in res.items():
        mx = max(bin(x).count("1") for x in v["J"])
        lev[mx] = lev.get(mx, 0) + v["cnt"] * v["sign"] * int(v["M"])
    acc = 0
    for mx in sorted(lev):
        acc += lev[mx]
        out[f"C63_trunc_maxJ<={mx}"] = str(acc)
        print("truncate max|J| <=", mx, ":", acc, f"{acc:.15e}")
json.dump(out, open("predict_c63.json", "w"), indent=1)
