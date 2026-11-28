"""S*(n) (every nonzero component nondegenerate) on the GPU, n <= 5.  See component_nondegenerate.py for
the formula
    S*(n) = sum_d [n choose d]_2 X_d |GL(d)| sum_{G' in C^n(d)-tuples} phi_d(D(G')) / b(D(G')).
The C^n(d)-tuples are enumerated exactly as in degenerate_tri / gpu_tri: (f1, f2) over orbit
representatives (a, b) with weight w, then f3, f4, f5 inside L' (f(0) = 0 representatives), with
multiplicities 2 (d=3), 8 (d=4), 48 (d=5) for complements and orderings. D(G') changes under these
symmetries only by a GL change of coordinates, and phi_d / b are GL-invariant, so we may record D for the
representative only. For each tuple we record D = {u : u.G' degenerate} as a bitmask and accumulate
weight per distinct D (arrays for d <= 4, a GPU hash table for d = 5).
"""
import sys
import time
from fractions import Fraction
from math import factorial

import cupy as cp
import numpy as np

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
import component_nondegenerate as cn  # noqa: E402
import degenerate_tri as dtri  # noqa: E402

_SRC = r'''
__device__ __forceinline__ bool bal4(unsigned x, unsigned a, unsigned b, unsigned ab, int half) {
    return __popc(x) == half && __popc(x ^ a) == half && __popc(x ^ b) == half && __popc(x ^ ab) == half;
}
__device__ __forceinline__ bool degen(unsigned g, int n, const unsigned* vm) {
    for (int j = 0; j < n; j++) {
        unsigned s = 1u << j;
        if ((((g >> s) ^ g) & vm[j]) == 0u) return true;
    }
    return false;
}
// D bit (u-1) for u in 1..2^d-1, coordinates order (a, b, f3, f4, f5): u bit0 -> a, bit1 -> b, bit2 -> f3 ...
__device__ __forceinline__ unsigned long long Dmask(const unsigned* g, int d, int n, const unsigned* vm) {
    unsigned long long D = 0;
    for (int u = 1; u < (1 << d); u++) {
        unsigned x = 0;
        for (int i = 0; i < d; i++) if ((u >> i) & 1) x ^= g[i];
        if (degen(x, n, vm)) D |= 1ull << (u - 1);
    }
    return D;
}
__device__ void hash_add(unsigned* keys, unsigned long long* vals, unsigned capmask, unsigned key,
                         unsigned long long inc, int* overflow) {
    unsigned h = (key * 2654435761u) & capmask;
    for (unsigned probe = 0; probe <= capmask; probe++) {
        unsigned old = atomicCAS(&keys[h], 0u, key);
        if (old == 0u || old == key) { atomicAdd(&vals[h], inc); return; }
        h = (h + 1u) & capmask;
    }
    atomicExch(overflow, 1);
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

extern "C" __global__ void d3_count(const unsigned* L, int cap, const int* m, const unsigned* A, const unsigned* B,
                                    const unsigned long long* Wt, int n, const unsigned* vm,
                                    unsigned long long* tab3) {
    int p = blockIdx.y;
    unsigned g[3]; g[0] = A[p]; g[1] = B[p];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m[p]; i += gridDim.x * blockDim.x) {
        g[2] = L[(long long)p * cap + i];
        atomicAdd(&tab3[Dmask(g, 3, n, vm)], 2ull * Wt[p]);
    }
}

extern "C" __global__ void build_adj(const unsigned* L, int cap, const int* m, const long long* adj_off,
                                     const int* Wd, const unsigned* A, const unsigned* B, int half,
                                     unsigned long long* adj, const unsigned long long* Wt, int n,
                                     const unsigned* vm, unsigned long long* tab4) {
    int p = blockIdx.y; int mp = m[p]; int W = Wd[p];
    unsigned a = A[p], b = B[p], ab = a ^ b;
    const unsigned* Lp = L + (long long)p * cap;
    unsigned long long* Ap = adj + adj_off[p];
    long long total = (long long)mp * mp;
    unsigned g[4]; g[0] = a; g[1] = b;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x) {
        int i = (int)(idx / mp), j = (int)(idx % mp);
        if (i >= j) continue;
        unsigned x = Lp[i] ^ Lp[j];
        if (bal4(x, a, b, ab, half)) {
            atomicOr(&Ap[(long long)i * W + (j >> 6)], 1ull << (j & 63));
            atomicOr(&Ap[(long long)j * W + (i >> 6)], 1ull << (i & 63));
            g[2] = Lp[i]; g[3] = Lp[j];
            atomicAdd(&tab4[Dmask(g, 4, n, vm)], 8ull * Wt[p]);
        }
    }
}

extern "C" __global__ void tri_D(const unsigned* L, int cap, const int* m, const long long* adj_off,
                                 const int* Wd, const unsigned* A, const unsigned* B, int half,
                                 const unsigned long long* adj, const unsigned long long* Wt, int n,
                                 const unsigned* vm, unsigned* keys, unsigned long long* vals,
                                 unsigned capmask, int* overflow, unsigned long long* tris) {
    int p = blockIdx.y; int mp = m[p]; int W = Wd[p];
    unsigned a = A[p], b = B[p], ab = a ^ b;
    const unsigned* Lp = L + (long long)p * cap;
    const unsigned long long* Ap = adj + adj_off[p];
    long long total = (long long)mp * mp;
    unsigned long long local = 0;
    unsigned g[5]; g[0] = a; g[1] = b;
    unsigned long long inc = 48ull * Wt[p];
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x) {
        int i = (int)(idx / mp), j = (int)(idx % mp);
        if (i >= j) continue;
        if (!((Ap[(long long)i * W + (j >> 6)] >> (j & 63)) & 1ull)) continue;
        unsigned x = Lp[i] ^ Lp[j];
        const unsigned long long* Ai = Ap + (long long)i * W;
        const unsigned long long* Aj = Ap + (long long)j * W;
        g[2] = Lp[i]; g[3] = Lp[j];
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
                if (bal4(y, a, b, ab, half)) {
                    g[4] = Lp[k];
                    local++;
                    hash_add(keys, vals, capmask, (unsigned)Dmask(g, 5, n, vm), inc, overflow);
                }
            }
        }
    }
    if (local) atomicAdd(&tris[p], local);
}
'''

_mod = cp.RawModule(code=_SRC, options=("--std=c++17",))
K = {name: _mod.get_function(name) for name in ("build_L", "d3_count", "build_adj", "tri_D")}


def phi_over_b(D, d, subs, cache):
    if D in cache:
        return cache[D]
    Dset = frozenset(u for u in range(1, 1 << d) if (D >> (u - 1)) & 1)
    p = cn.phi(Dset, d, subs)
    val = Fraction(p, cn.ordered_bases(Dset, d)) if p else Fraction(0)
    cache[D] = val
    return val


def subspace_masks(d):
    """All subspaces W of F_2^d as bitmasks over the nonzero vectors (bit u-1 <-> u), with mu(W, F_2^d)."""
    out = []
    for W, k in cn.subspaces(d).items():
        mask = 0
        for u in W:
            mask |= 1 << (u - 1)
        c = d - k
        out.append((mask, (-1) ** c * 2 ** (c * (c - 1) // 2)))
    return out


def phi_b_vectorized(Ds, d):
    """phi_d(D) = sum_{W : W ∩ D = ∅} mu(W, V) and b(D) = #ordered bases inside D = sum_W mu(W, V) |D ∩ W|^d
    (Moebius inversion of 'd-tuples from D lying in W'), for a numpy array of masks Ds."""
    Ds = np.asarray(Ds, dtype=np.uint64)
    phi = np.zeros(Ds.shape, dtype=np.int64)
    b = np.zeros(Ds.shape, dtype=np.int64)
    for mask, mu in subspace_masks(d):
        inter = Ds & np.uint64(mask)
        phi += mu * (inter == 0)
        b += mu * np.bitwise_count(inter).astype(np.int64) ** d
    return phi, b


def exact_sum(Ds, weights, d):
    """sum_i weights[i] * phi(D_i) / b(D_i) exactly (Fraction), grouping by b."""
    phi, b = phi_b_vectorized(Ds, d)
    keep = phi != 0
    assert np.all(b[keep] > 0), "phi != 0 but D contains no basis?!"
    total = Fraction(0)
    w = np.asarray(weights, dtype=object)[keep]
    ph, bb = phi[keep], b[keep]
    for bv in np.unique(bb):
        sel = bb == bv
        num = sum(int(x) * int(y) for x, y in zip(w[sel], ph[sel]))
        total += Fraction(num, int(bv))
    return total


def host_sums(n, A, B, Wt, D1, tab3, tab4, keys, vals):
    sums, counts = {}, {}
    sums[1] = Fraction(-D1)  # d = 1: D = {1}, phi_1 = -1, b = 1
    vmh = cn.var_masks(n)

    def deg(g):
        return any(((g >> (1 << j)) ^ g) & int(vmh[j]) == 0 for j in range(n))
    D2s = [1 | 2 | (4 if deg(a ^ b) else 0) for a, b in zip(A.tolist(), B.tolist())]
    sums[2] = exact_sum(D2s, Wt, 2)
    for d, tab in ((3, tab3), (4, tab4)):
        if n >= d:
            nz = np.nonzero(tab)[0]
            sums[d] = exact_sum(nz, tab[nz].astype(object), d)
            counts[d] = int(tab.astype(object).sum())
    if n >= 5:
        nz = np.nonzero(keys)[0]
        print(f"  d=5: {len(nz)} distinct D; computing phi/b on the host (vectorized)", flush=True)
        sums[5] = exact_sum(keys[nz], vals[nz].astype(object), 5)
        counts[5] = int(vals[nz].astype(object).sum())
    total = Fraction(factorial(1 << n))
    for d in range(1, n + 1):
        total += cn.gauss_binom(n, d) * factorial(1 << (n - d)) ** (1 << d) * cn.gl_order(d) * sums[d]
    assert total.denominator == 1
    return int(total), counts


def run(n, batch=256, cap=32768, hash_bits=24, threads=256, blocks_x=128):
    N = 1 << n
    half = N // 2
    t0 = time.time()
    funcs, D1, D2, A, B, Wt = dtri.prefixes(n)
    funcs_d = cp.asarray(funcs.astype(np.uint32))
    vm = cp.asarray(cn.var_masks(n).astype(np.uint32))
    tab3 = cp.zeros(1 << 7, dtype=cp.uint64)
    tab4 = cp.zeros(1 << 15, dtype=cp.uint64)
    capmask = (1 << hash_bits) - 1
    keys = cp.zeros(1 << hash_bits, dtype=cp.uint32)
    vals = cp.zeros(1 << hash_bits, dtype=cp.uint64)
    overflow = cp.zeros(1, dtype=cp.int32)
    A32, B32 = A.astype(np.uint32), B.astype(np.uint32)
    Wt_np = np.array(Wt, dtype=np.uint64)
    tri_total = 0
    for s in range(0, len(A), batch):
        a_d = cp.asarray(A32[s:s + batch]); b_d = cp.asarray(B32[s:s + batch]); w_d = cp.asarray(Wt_np[s:s + batch])
        P = int(a_d.size)
        m_d = cp.zeros(P, dtype=cp.int32)
        L_d = cp.empty(P * cap, dtype=cp.uint32)
        K["build_L"]((min(64, (len(funcs) + threads - 1) // threads), P), (threads,),
                     (funcs_d, np.int32(len(funcs)), a_d, b_d, np.int32(half), L_d, np.int32(cap), m_d))
        m = cp.asnumpy(m_d)
        assert m.max(initial=0) <= cap
        if n >= 3:
            K["d3_count"]((8, P), (threads,), (L_d, np.int32(cap), m_d, a_d, b_d, w_d, np.int32(n), vm, tab3))
        if n >= 4:
            Wd = (m + 63) // 64
            sizes = m.astype(np.int64) * Wd
            off = np.zeros(P, dtype=np.int64); off[1:] = np.cumsum(sizes)[:-1]
            adj = cp.zeros(max(int(sizes.sum()), 1), dtype=cp.uint64)
            Wd_d = cp.asarray(Wd.astype(np.int32)); off_d = cp.asarray(off)
            K["build_adj"]((blocks_x, P), (threads,), (L_d, np.int32(cap), m_d, off_d, Wd_d, a_d, b_d, np.int32(half),
                                                       adj, w_d, np.int32(n), vm, tab4))
            if n >= 5:
                tris = cp.zeros(P, dtype=cp.uint64)
                K["tri_D"]((blocks_x, P), (threads,), (L_d, np.int32(cap), m_d, off_d, Wd_d, a_d, b_d, np.int32(half),
                                                       adj, w_d, np.int32(n), vm, keys, vals, np.uint32(capmask),
                                                       overflow, tris))
                tri_total += int(cp.asnumpy(tris).astype(np.int64).sum())
            del adj
        if (s // batch) % 50 == 0:
            cp.cuda.Device().synchronize()
            print(f"  {min(s + batch, len(A))}/{len(A)} prefixes, {time.time() - t0:.0f}s", flush=True)
    cp.cuda.Device().synchronize()
    assert int(overflow[0]) == 0, "hash table overflow"
    raw = f"component_n{n}_raw.npz"
    np.savez_compressed(raw, A=A, B=B, Wt=np.array(Wt, dtype=object), D1=np.array(D1, dtype=object),
                        tab3=cp.asnumpy(tab3), tab4=cp.asnumpy(tab4), keys=cp.asnumpy(keys), vals=cp.asnumpy(vals),
                        tri_total=np.array(tri_total))
    print(f"  GPU part done in {time.time() - t0:.0f}s; raw tables saved to {raw}", flush=True)
    return from_raw(raw)


def from_raw(path):
    z = np.load(path, allow_pickle=True)
    n = 5 if int(z["keys"].astype(bool).sum()) else (4 if int(z["tab4"].astype(bool).sum()) else 3)
    t = time.time()
    s, counts = host_sums(n, z["A"], z["B"], list(z["Wt"]), int(z["D1"]), z["tab3"], z["tab4"], z["keys"], z["vals"])
    print(f"n={n}: tuple counts (should equal C^n(d)): {counts}; triangles {int(z['tri_total'])}; host {time.time() - t:.0f}s")
    return s


if __name__ == "__main__":
    if sys.argv[1] == "--from-raw":
        s = from_raw(sys.argv[2])
        print(f"S* = {s}", flush=True)
    else:
        for n in map(int, sys.argv[1:]):
            s = run(n)
            print(f"S*({n}) = {s}  ({s / factorial(1 << n):.12f} of (2^n)!)", flush=True)
