"""Apply the Task-3a prediction formula at n = 4, 5 (where C^n(3) is known exactly) and n = 6."""
from fractions import Fraction as Fr
from math import factorial
from twobody import rho_s_exact, rho_d_exact, q_exact
from threebody import M_aaa, M_aab, rho
from blockcount import M_pattern
data = {4: (252, 31000, 1687296), 5: (63700, 1277145000, 5088826059360), 6: (3606290612, 2786452083993019880, None)}
for n, (C1, C2, C3) in data.items():
    K = 1 << n
    P = lambda k, C: Fr(C * factorial(K >> k) ** (1 << k), factorial(K))
    p1, p2 = P(1, C1), P(2, C2)
    u2 = p2 - p1 ** 2
    q = q_exact(n)
    rs, rd = rho_s_exact(n), rho_d_exact(n)
    Ua = rho(n, M_aaa(n)) - 3 * rs + 2
    Ub = rho(n, M_aab(n)) - rs - 2 * rd + 2
    Uc = rho(n, M_pattern(n, [1, 2, 4])) - 3 * rd + 2
    u3 = q ** 3 * (n * Ua + 3 * n * (n - 1) * Ub + n * (n - 1) * (n - 2) * Uc)
    p3 = p1 ** 3 + 3 * p1 * u2 + u3
    pred = p3 / P(3, 1)
    s = f"n={n}: predicted C^n(3) = {float(pred):.12e}"
    if C3:
        s += f"  exact = {C3}  rel.err = {float(pred / C3 - 1):.3e}; without u3: rel.err = {float((p1**3+3*p1*u2)/P(3,1)/C3-1):.3e}"
        u3ex = P(3, C3) - p1 ** 3 - 3 * p1 * u2
        s += f"; exact u3/(single-ignore u3) = {float(u3ex/u3):.6f}"
    print(s)
