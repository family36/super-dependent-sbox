"""GPU (CuPy RawKernel) version of degenerate_tri.tri_ab, batched over prefixes (a, b).

Per prefix p it returns (m, edges, tris) with exactly the meaning of degenerate_tri.tri_ab:
  m     = |L'|, L' = {f degenerate balanced : f(0) = 0, f^a, f^b, f^a^b balanced}
  edges = #{i<j : x = L_i^L_j has x, x^a, x^b, x^a^b balanced}
  tris  = #{i<j<k : all three pairs are edges and y = L_i^L_j^L_k has y, y^a, y^b, y^a^b balanced}
Functions are bitmasks over the 2^n <= 32 inputs, stored as uint32.
"""
import sys
import time

import cupy as cp
import numpy as np

_SRC = r'''
__device__ __forceinline__ bool bal4(unsigned x, unsigned a, unsigned b, unsigned ab, int half) {
    return __popc(x) == half && __popc(x ^ a) == half && __popc(x ^ b) == half && __popc(x ^ ab) == half;
}

extern "C" __global__ void build_L(const unsigned* funcs, int nf, const unsigned* A, const unsigned* B,
                                   int half, unsigned* L, int cap, int* m) {
    int p = blockIdx.y;
    unsigned a = A[p], b = B[p], ab = a ^ b;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nf; i += gridDim.x * blockDim.x) {
        unsigned f = funcs[i];
        if ((f & 1u) == 0u && __popc(f ^ a) == half && __popc(f ^ b) == half && __popc(f ^ ab) == half) {
            int pos = atomicAdd(&m[p], 1);
            if (pos < cap) L[(long long)p * cap + pos] = f;
        }
    }
}

extern "C" __global__ void build_adj(const unsigned* L, int cap, const int* m, const long long* adj_off,
                                     const int* Wd, const unsigned* A, const unsigned* B, int half,
                                     unsigned long long* adj, unsigned long long* edges) {
    int p = blockIdx.y;
    int mp = m[p];
    int W = Wd[p];
    unsigned a = A[p], b = B[p], ab = a ^ b;
    const unsigned* Lp = L + (long long)p * cap;
    unsigned long long* Ap = adj + adj_off[p];
    unsigned long long local = 0;
    long long total = (long long)mp * mp;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x) {
        int i = (int)(idx / mp), j = (int)(idx % mp);
        if (i >= j) continue;
        unsigned x = Lp[i] ^ Lp[j];
        if (bal4(x, a, b, ab, half)) {
            atomicOr(&Ap[(long long)i * W + (j >> 6)], 1ull << (j & 63));
            atomicOr(&Ap[(long long)j * W + (i >> 6)], 1ull << (i & 63));
            local++;
        }
    }
    if (local) atomicAdd(&edges[p], local);
}

extern "C" __global__ void count_tri(const unsigned* L, int cap, const int* m, const long long* adj_off,
                                     const int* Wd, const unsigned* A, const unsigned* B, int half,
                                     const unsigned long long* adj, unsigned long long* tris) {
    int p = blockIdx.y;
    int mp = m[p];
    int W = Wd[p];
    unsigned a = A[p], b = B[p], ab = a ^ b;
    const unsigned* Lp = L + (long long)p * cap;
    const unsigned long long* Ap = adj + adj_off[p];
    unsigned long long local = 0;
    long long total = (long long)mp * mp;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x) {
        int i = (int)(idx / mp), j = (int)(idx % mp);
        if (i >= j) continue;
        if (!((Ap[(long long)i * W + (j >> 6)] >> (j & 63)) & 1ull)) continue;
        unsigned x = Lp[i] ^ Lp[j];
        const unsigned long long* Ai = Ap + (long long)i * W;
        const unsigned long long* Aj = Ap + (long long)j * W;
        for (int w = (j >> 6); w < W; w++) {
            unsigned long long c = Ai[w] & Aj[w];
            if (w == (j >> 6)) {
                int sh = (j & 63) + 1;
                c = (sh == 64) ? 0ull : (c & ~((1ull << sh) - 1ull));
            }
            while (c) {
                int bit = __ffsll((long long)c) - 1;
                c &= c - 1ull;
                int k = (w << 6) + bit;
                unsigned y = x ^ Lp[k];
                if (bal4(y, a, b, ab, half)) local++;
            }
        }
    }
    if (local) atomicAdd(&tris[p], local);
}
'''

_mod = cp.RawModule(code=_SRC, options=("--std=c++17",))
_build_L = _mod.get_function("build_L")
_build_adj = _mod.get_function("build_adj")
_count_tri = _mod.get_function("count_tri")


def tri_batch(funcs_d, A, B, half, cap=32768, adj_budget=2 << 30, blocks_x=256, threads=256):
    """A, B: numpy uint32 arrays (one prefix per entry). Returns numpy int64 array (P, 3)."""
    P = len(A)
    out = np.zeros((P, 3), dtype=np.int64)
    A_d = cp.asarray(A, dtype=cp.uint32)
    B_d = cp.asarray(B, dtype=cp.uint32)
    m_d = cp.zeros(P, dtype=cp.int32)
    L_d = cp.empty(P * cap, dtype=cp.uint32)
    nf = int(funcs_d.size)
    _build_L((min(64, (nf + threads - 1) // threads), P), (threads,),
             (funcs_d, np.int32(nf), A_d, B_d, np.int32(half), L_d, np.int32(cap), m_d))
    m = cp.asnumpy(m_d)
    if m.max(initial=0) > cap:
        raise RuntimeError(f"cap {cap} too small (max m = {m.max()})")
    out[:, 0] = m
    W = (m + 63) // 64
    sizes = m.astype(np.int64) * W
    # split into sub-batches that fit the adjacency budget
    start = 0
    while start < P:
        end, tot = start, 0
        while end < P and (tot + sizes[end]) * 8 <= adj_budget or end == start:
            tot += sizes[end]
            end += 1
        idx = np.arange(start, end)
        off = np.zeros(len(idx), dtype=np.int64)
        off[1:] = np.cumsum(sizes[idx])[:-1]
        adj_d = cp.zeros(max(int(tot), 1), dtype=cp.uint64)
        sub = cp.asarray(idx, dtype=cp.int64)
        L_sub = L_d.reshape(P, cap)[sub].ravel()
        m_sub = m_d[sub]
        W_d = cp.asarray(W[idx], dtype=cp.int32)
        off_d = cp.asarray(off)
        As, Bs = A_d[sub], B_d[sub]
        e_d = cp.zeros(len(idx), dtype=cp.uint64)
        t_d = cp.zeros(len(idx), dtype=cp.uint64)
        grid = (blocks_x, len(idx))
        _build_adj(grid, (threads,), (L_sub, np.int32(cap), m_sub, off_d, W_d, As, Bs, np.int32(half), adj_d, e_d))
        _count_tri(grid, (threads,), (L_sub, np.int32(cap), m_sub, off_d, W_d, As, Bs, np.int32(half), adj_d, t_d))
        out[idx, 1] = cp.asnumpy(e_d).astype(np.int64)
        out[idx, 2] = cp.asnumpy(t_d).astype(np.int64)
        del adj_d
        start = end
    return out


def run(n, batch=512):
    from math import comb, factorial
    sys.path.insert(0, __file__.rsplit("\\", 1)[0])
    import degenerate_tri as dtri
    N = 1 << n
    t0 = time.time()
    funcs, D1, D2, A, B, Wt = dtri.prefixes(n)
    funcs_d = cp.asarray(funcs.astype(np.uint32))
    A = A.astype(np.uint32); B = B.astype(np.uint32)
    t1 = time.time()
    res = np.zeros((len(A), 3), dtype=np.int64)
    for s in range(0, len(A), batch):
        res[s:s + batch] = tri_batch(funcs_d, A[s:s + batch], B[s:s + batch], N // 2)
        if s // batch % 20 == 0:
            print(f"  {s + batch}/{len(A)} prefixes, {time.time() - t1:.0f}s", flush=True)
    D3 = D4 = D5 = 0
    for w, (m, e, t) in zip(Wt, res.tolist()):
        D3 += w * 2 * m
        D4 += w * 8 * e
        D5 += w * 48 * t
    D = [1, D1, D2, D3, D4, D5][: n + 1]
    S = sum((-1) ** r * comb(n, r) * D[r] * factorial(1 << (n - r)) ** (1 << r) for r in range(n + 1))
    print(f"n={n}: setup {t1 - t0:.0f}s, GPU {time.time() - t1:.1f}s, {len(A)} prefixes", flush=True)
    return D, S, res


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        D, S, _ = run(n)
        print(f"n={n}: D = {D}")
        print(f"S({n}) = {S}", flush=True)
