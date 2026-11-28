"""rho_abc(n) by the alias-free torus sum in floating point (for n = 8, where the exact modular sum is too slow).

M / total^N = L^{-7} sum_k zeta^{-T sum k} (P(zeta^k)/total)^N, evaluated in complex128 with Kahan-free pairwise
accumulation per thread. Validated against the exact values at n = 6, 7.
"""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "8")
import sys, time, json
import numpy as np
import numba as nb
from fractions import Fraction
from math import lgamma, log, exp
from blockcount import local_hist


@nb.njit(parallel=True, cache=True)
def torus_float(H, W, L, N, T, k1_lo, k1_hi):
    J = H.shape[0]
    D = 7
    tot = 0.0
    for j in range(J):
        tot += W[j]
    zr = np.empty(L)
    zi = np.empty(L)
    for e in range(L):
        zr[e] = np.cos(2 * np.pi * e / L)
        zi[e] = np.sin(2 * np.pi * e / L)
    nk1 = k1_hi - k1_lo
    accr = np.zeros(nk1 * L)
    rest = L ** (D - 3)
    for idx in nb.prange(nk1 * L):
        k1 = k1_lo + idx // L
        k2 = idx % L
        e = np.empty(J, dtype=np.int64)
        c = np.zeros(L)
        kk = np.zeros(D, dtype=np.int64)
        kk[0] = k1
        kk[1] = k2
        hl = H[:, D - 1].copy()
        sr = 0.0
        for r in range(rest):
            t = r
            for d in range(D - 2, 1, -1):
                kk[d] = t % L
                t //= L
            ks0 = 0
            for d in range(D - 1):
                ks0 += kk[d]
            for j in range(J):
                s = 0
                for d in range(D - 1):
                    s += kk[d] * H[j, d]
                e[j] = s % L
            for kl in range(L):
                for q in range(L):
                    c[q] = 0.0
                for j in range(J):
                    c[e[j]] += W[j]
                    x = e[j] + hl[j]
                    if x >= L:
                        x -= L
                    e[j] = x
                vr = 0.0
                vi = 0.0
                for q in range(L):
                    vr += c[q] * zr[q]
                    vi += c[q] * zi[q]
                vr /= tot
                vi /= tot
                # (vr + i vi)^N
                rr = 1.0
                ri = 0.0
                br = vr
                bi = vi
                m = N
                while m > 0:
                    if m & 1:
                        tr = rr * br - ri * bi
                        ri = rr * bi + ri * br
                        rr = tr
                    tr = br * br - bi * bi
                    bi = 2 * br * bi
                    br = tr
                    m >>= 1
                sh = (L - (T * (ks0 + kl)) % L) % L
                sr += rr * zr[sh] - ri * zi[sh]
        accr[idx] = sr
    return accr.sum(), tot


def log_ratio_abc(n):
    """log(M_abc / total^N) by the float torus."""
    H, W, total = local_hist(3, [1, 2, 4])
    N = 1 << (n - 3)
    T = 1 << (n - 3)
    L = T + 1
    Hr = (H[:, 1:] % L).astype(np.int64)
    s, tot = torus_float(Hr, W.astype(np.float64), L, N, T, 0, L)
    val = s / L ** 7
    return log(val) + N * log(tot), val


def rho_from_logM(n, logM):
    K = 1 << n
    lmult = lgamma(K + 1) - 8 * lgamma(K // 8 + 1)
    lq = (lgamma(K // 2 + 1) - 2 * lgamma(K // 4 + 1)) - (lgamma(K + 1) - 2 * lgamma(K // 2 + 1))
    return exp(logM - lmult - 3 * lq)


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        t = time.time()
        lM, val = log_ratio_abc(n)
        r = rho_from_logM(n, lM)
        out = dict(n=n, rho_abc_float=r, P_local=val, time_s=time.time() - t)
        print(json.dumps(out), flush=True)
        json.dump(out, open(f"abc_float_n{n}.json", "w"), indent=1)
