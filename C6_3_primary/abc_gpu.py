"""rho_abc(n) on the GPU (float64) via the alias-free torus and a closed form of the block polynomial.

Block (a,b,c), f1(b,c), f2(a,c), f3(a,b); bin y = y1 + 2 y2 + 4 y3. For bin weights z_y:
  P(z) = sum_{p,p'} [(G^T G)_{p p'}]^2,  G = sum_{y2} A_{y2} (x) A_{y2},  (A_{y2})_{y1,y3} = z_{y1 + 2 y2 + 4 y3}
(sum over f2 factorizes over (a,c) and over f1 over the c-slices; checked numerically against the 459-term
histogram polynomial). M = L^{-7} sum_{k in Z_L^7} zeta^{-T sum k} P(zeta^k)^N, L = T + 1, z_0 = 1.
"""
import sys, json, time
import numpy as np
import cupy as cp
from abc_float import rho_from_logM
from math import log

src = r'''
#include <cupy/complex.cuh>
typedef complex<double> cd;
extern "C" __global__ void tor(const double* zr, const double* zi, int L, int N, int T, long long base,
                               long long count, double* out) {
    long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (tid >= count) return;
    long long idx = base + tid;          // encodes k1..k6 (k7 looped)
    int k[8];
    k[0] = 0;
    long long t = idx;
    for (int d = 6; d >= 1; --d) { k[d] = (int)(t % L); t /= L; }
    int ks0 = 0;
    for (int d = 1; d <= 6; ++d) ks0 += k[d];
    double acc = 0.0;
    for (int k7 = 0; k7 < L; ++k7) {
        k[7] = k7;
        cd z[8];
        for (int y = 0; y < 8; ++y) z[y] = cd(zr[k[y]], zi[k[y]]);
        cd G[4][4];
        for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) G[r][c] = cd(0.0, 0.0);
        for (int y2 = 0; y2 < 2; ++y2) {
            // A[y1][y3] = z[y1 + 2 y2 + 4 y3]; kron: G[(y1,y1')][(y3,y3')] += A[y1][y3] A[y1'][y3']
            for (int y1 = 0; y1 < 2; ++y1) for (int y1p = 0; y1p < 2; ++y1p)
            for (int y3 = 0; y3 < 2; ++y3) for (int y3p = 0; y3p < 2; ++y3p)
                G[2*y1 + y1p][2*y3 + y3p] += z[y1 + 2*y2 + 4*y3] * z[y1p + 2*y2 + 4*y3p];
        }
        cd P(0.0, 0.0);
        for (int p = 0; p < 4; ++p) for (int q = 0; q < 4; ++q) {
            cd s(0.0, 0.0);
            for (int r = 0; r < 4; ++r) s += G[r][p] * G[r][q];
            P += s * s;
        }
        P /= 4096.0;
        cd R(1.0, 0.0), B = P;
        int m = N;
        while (m > 0) { if (m & 1) R *= B; B *= B; m >>= 1; }
        int sh = (L - (T * (ks0 + k7)) % L) % L;
        acc += (R * cd(zr[sh], zi[sh])).real();
    }
    out[tid] = acc;
}
'''
ker = cp.RawKernel(src, "tor")


def run(n):
    N = 1 << (n - 3)
    T = N
    L = T + 1
    zr = cp.asarray(np.cos(2 * np.pi * np.arange(L) / L))
    zi = cp.asarray(np.sin(2 * np.pi * np.arange(L) / L))
    total = L ** 6
    chunk = min(total, 1 << 24)
    out = cp.zeros(chunk, dtype=cp.float64)
    s = 0.0
    t0 = time.time()
    base = 0
    while base < total:
        cnt = min(chunk, total - base)
        ker(((cnt + 255) // 256,), (256,), (zr, zi, np.int32(L), np.int32(N), np.int32(T), np.int64(base),
                                         np.int64(cnt), out))
        s += float(out[:cnt].sum())
        base += cnt
    cp.cuda.Stream.null.synchronize()
    val = s / L ** 7
    logM = log(val) + N * log(4096.0)
    return rho_from_logM(n, logM), val, time.time() - t0


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        r, val, dt = run(n)
        out = dict(n=n, rho_abc_gpu=r, P_local=val, time_s=dt)
        print(json.dumps(out), flush=True)
        json.dump(out, open(f"abc_gpu_n{n}.json", "w"), indent=1)
