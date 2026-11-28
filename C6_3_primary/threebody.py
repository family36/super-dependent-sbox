"""Task 2: exact rho_aaa, rho_aab, rho_abc.

rho = P(pattern) / q^3, P = M / multinomial(K; K/8 x 8).
 aaa: M = multinomial(K/2; K/16 x 8).
 aab: closed sum (see M_aab docstring), cross-checked with the block/torus engine.
 abc: block/torus engine (blockcount.M_pattern), block = 8 points, N = K/8 positions.
"""
import sys, json, time
from fractions import Fraction
from math import comb, factorial
from twobody import multinom, q_exact, rho_s_exact, rho_d_exact


def M_aab(n):
    """Rows 1,2 ignore a, row 3 ignores b. Block span(e_a,e_b), N = K/4 positions.
    Row 3 per position: G = (s3(0)+s3(1))/2 in {-1,0,1}, weights 1,2,1 (s3 indexed by x_a).
    Rows 1,2 give 2 points (x_b = 0,1) per position with pair values in a 4-bin histogram.
    Constraints <=> total (row1,row2) histogram over the 2N points is uniform and the histograms on the
    G=+1 and G=-1 positions are equal (they have equal size because sum G = 0).  Hence
    M = sum_{N+} N!/(N0! N+!^2) 2^{N0} sum_{h: 4-bin, |h| = 2N+, 2h <= u} mult(2N+; h)^2 mult(2N0; u - 2h),
    u = (N/2, N/2, N/2, N/2)."""
    K = 1 << n
    N = K // 4
    t = N // 2
    tot = 0
    for Np in range(0, N // 2 + 1):
        N0 = N - 2 * Np
        pre = factorial(N) // (factorial(N0) * factorial(Np) ** 2) * (1 << N0)
        S = 0
        m = 2 * Np
        for h0 in range(0, min(m, t // 2) + 1):
            for h1 in range(0, min(m - h0, t // 2) + 1):
                for h2 in range(0, min(m - h0 - h1, t // 2) + 1):
                    h3 = m - h0 - h1 - h2
                    if 2 * h3 > t:
                        continue
                    a = multinom(m, [h0, h1, h2, h3])
                    S += a * a * multinom(2 * N0, [t - 2 * h0, t - 2 * h1, t - 2 * h2, t - 2 * h3])
        tot += pre * S
    return tot


def M_aaa(n):
    K = 1 << n
    return multinom(K // 2, [K // 16] * 8)


def rho(n, M):
    K = 1 << n
    return Fraction(M, multinom(K, [K // 8] * 8)) / q_exact(n) ** 3


if __name__ == "__main__":
    from blockcount import M_pattern
    nmax_abc = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    nmax_aab = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    out = {}
    ref = {4: (40320, 50688, 37088), 5: (81729648000, 52386364800, 30808330240)}
    for n in range(4, max(nmax_abc, nmax_aab) + 1):
        K = 1 << n
        rs, rd = rho_s_exact(n), rho_d_exact(n)
        Maaa = M_aaa(n)
        Maab = M_aab(n) if n <= nmax_aab else None
        Mabc = None
        tab = None
        if n <= nmax_abc:
            t = time.time()
            Mabc = M_pattern(n, [1, 2, 4])
            tab = time.time() - t
            if n <= 6:
                assert M_pattern(n, [1, 1, 2]) == Maab
        if n in ref:
            assert (Maaa, Maab, Mabc) == ref[n], (n, Maaa, Maab, Mabc)
            print(f"n={n}: aaa/aab/abc M match independent/results{n}.json")
        r = {}
        r['rho_s'], r['rho_d'] = float(rs), float(rd)
        raaa = rho(n, Maaa)
        r['rho_aaa'] = float(raaa)
        r['M_aaa'] = str(Maaa)
        if Maab is not None:
            raab = rho(n, Maab)
            r['rho_aab'] = float(raab)
            r['M_aab'] = str(Maab)
            r['u3_aab_over_q3'] = float(raab - rs - 2 * rd + 2)
        if Mabc is not None:
            rabc = rho(n, Mabc)
            r['rho_abc'] = float(rabc)
            r['M_abc'] = str(Mabc)
            r['u3_abc_over_q3'] = float(rabc - 3 * rd + 2)
            r['abc_time_s'] = tab
        r['u3_aaa_over_q3'] = float(raaa - 3 * rs + 2)
        out[n] = r
        print(n, json.dumps(r), flush=True)
        json.dump(out, open(__file__.replace("threebody.py", "threebody_results.json"), "w"), indent=1)
