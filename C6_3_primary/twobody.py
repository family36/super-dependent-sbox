"""Task 1: exact rho_s(n), rho_d(n) (rational arithmetic), plus float evaluation for larger n.

Notation: K = 2^n. A pattern E of single ignored variables; P(E) = M(E) / multinomial(K; K/2^k x 2^k),
where M(E) = number of jointly balanced k-tuples (f_1..f_k) with f_i ignoring its variable.
q_n = C(K/2, K/4) / C(K, K/2).

rho_s : two rows ignore the same variable a  -> M = multinomial(K/2; K/8 x 4).
rho_d : rows ignore a, b (a != b). Block = span(e_a, e_b) (4 points), N = K/4 positions.
  On a block f1 = s1(x_b), f2 = s2(x_a); per position alpha = (s1(0)+s1(1))/2, beta likewise, in {-1,0,1}
  with weights 1:2:1; the three Walsh sums are 2*sum alpha, 2*sum beta, 4*sum alpha*beta.
  Split positions: alpha = 0 (N-m of them, weight 2 each), alpha = +1 (m/2), alpha = -1 (m/2).
  sum beta = s0 + s+ + s- = 0 and sum alpha beta = s+ - s- = 0  =>  s+ = s- = s, s0 = -2s.
  The number of weighted beta-sequences of length L with sum t is C(2L, L+t). Hence
  M_d = sum_{m even} C(N,m) 2^{N-m} C(m,m/2) sum_s C(2(N-m), N-m-2s) C(m, m/2+s)^2.
"""
from fractions import Fraction
from math import comb, factorial, lgamma, log, exp, sqrt
import sys
import numpy as np


def multinom(total, parts):
    r = factorial(total)
    for p in parts:
        r //= factorial(p)
    return r


def q_exact(n):
    K = 1 << n
    return Fraction(comb(K // 2, K // 4), comb(K, K // 2))


def rho_s_exact(n):
    K = 1 << n
    M = multinom(K // 2, [K // 8] * 4)
    P = Fraction(M, multinom(K, [K // 4] * 4))
    return P / q_exact(n) ** 2


def Md_exact(n):
    N = 1 << (n - 2)
    tot = 0
    for m in range(0, N + 1, 2):
        L0 = N - m
        h = m // 2
        inner = 0
        for s in range(-h, h + 1):
            a = L0 - 2 * s
            if a < 0 or a > 2 * L0:
                continue
            inner += comb(2 * L0, a) * comb(m, h + s) ** 2
        tot += comb(N, m) * (1 << L0) * comb(m, h) * inner
    return tot


def rho_d_exact(n):
    K = 1 << n
    P = Fraction(Md_exact(n), multinom(K, [K // 4] * 4))
    return P / q_exact(n) ** 2


# ---------- float versions (log-gamma) for large n ----------
def lc(a, b):
    return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)


def log_q(n):
    K = 1 << n
    return lc(K // 2, K // 4) - lc(K, K // 2)


def log_mult(total, parts):
    return lgamma(total + 1) - sum(lgamma(p + 1) for p in parts)


def rho_d_float(n):
    """Same sum, evaluated with log-gamma and a log-sum-exp (relative error ~1e-13)."""
    K = 1 << n
    tab = np.array([lgamma(k + 1) for k in range(K + 2)])
    gammaln = lambda x: tab[np.asarray(x, dtype=np.int64) - 1]
    N = K // 4
    logs = []
    for m in range(0, N + 1, 2):
        L0 = N - m
        h = m // 2
        s = np.arange(-h, h + 1)
        a = L0 - 2 * s
        ok = (a >= 0) & (a <= 2 * L0)
        s, a = s[ok], a[ok]
        t = (gammaln(2 * L0 + 1) - gammaln(a + 1) - gammaln(2 * L0 - a + 1)
             + 2 * (gammaln(m + 1) - gammaln(h + s + 1) - gammaln(h - s + 1)))
        pre = lc(N, m) + L0 * log(2) + lc(m, h)
        mx = t.max()
        logs.append(pre + mx + log(np.exp(t - mx).sum()))
    logs = np.array(logs)
    mx = logs.max()
    logM = mx + log(np.exp(logs - mx).sum())
    logP = logM - log_mult(K, [K // 4] * 4)
    return exp(logP - 2 * log_q(n))


def rho_s_float(n):
    K = 1 << n
    return exp(log_mult(K // 2, [K // 8] * 4) - log_mult(K, [K // 4] * 4) - 2 * log_q(n))


if __name__ == "__main__":
    import json
    out = {}
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    # validation against reference M values
    assert Md_exact(4) == 2584, Md_exact(4)
    assert Md_exact(5) == 49785304, Md_exact(5)
    assert multinom(8, [2] * 4) == 2520 and multinom(16, [4] * 4) == 63063000
    print("validation vs results4/5.json ('1,2', '1,1'): OK")
    for n in range(4, nmax + 1):
        rs = rho_s_exact(n)
        rd = rho_d_exact(n)
        K = 1 << n
        out[n] = dict(rho_s_num=str(rs.numerator), rho_s_den=str(rs.denominator),
                      rho_d_num=str(rd.numerator), rho_d_den=str(rd.denominator),
                      rho_s=float(rs), rho_d=float(rd))
        print(f"n={n:2d} rho_s={float(rs):.10f}  (1-rho_s/sqrt2)*K={(1-float(rs)/sqrt(2))*K:.8f}  "
              f"rho_d-1={float(rd)-1:.6e}  (rho_d-1)*K={(float(rd)-1)*K:.8f}", flush=True)
    for n in range(nmax + 1, 17):
        rs, rd = rho_s_float(n), rho_d_float(n)
        K = 1 << n
        out[n] = dict(rho_s=rs, rho_d=rd, float_only=True)
        print(f"n={n:2d} [float] rho_s={rs:.12f} (1-rho_s/sqrt2)*K={(1-rs/sqrt(2))*K:.6f} "
              f"(rho_d-1)*K={(rd-1)*K:.6f}", flush=True)
    json.dump(out, open(__file__.replace("twobody.py", "twobody_results.json"), "w"), indent=1)
