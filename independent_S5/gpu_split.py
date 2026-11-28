"""GPU version of split_engine.M_split2 for the case n=5, r=5 (u=1), nT in {3,4} (s = 5-nT).

Same mathematics as split_engine (README section 5): for each g-orbit representative,
Phi(g) = sum_h C_g(h) C_g(u-h), where C_g counts T-row tuples H on X'=F_2^4 with histogram h of (g,H).
With u = 1 the histogram is a 0/1 vector over the 32 labels y, i.e. a 32-bit key, and u-h = ~h.

Stage A (one thread per triple of the first three T rows): keep triples whose 2^s*8 classes all have
         size <= 2^(nT-3).  For nT=3 these are the leaves.
Stage B (nT=4; one thread per (valid triple, 4th row)): keep tuples with all 32 classes of size <= 1.
Leaf key: bit y set iff class y is nonempty, with y = gval | b_1<<s | b_2<<(s+1) | ... (same labelling
as split_engine).  Keys are sorted / counted on the GPU and matched with their complements.
"""
import os, sys, time, json
import numpy as np
import cupy as cp
import split_engine as se

SRC = r'''
extern "C" {
__device__ __forceinline__ int pc(unsigned int x){ return __popc(x); }

// classes after rows a,b,c: index i | ba<<s | bb<<(s+1) | bc<<(s+2)
__global__ void stageA(const unsigned int* f0, int n0, const unsigned int* f1, int n1,
                       const unsigned int* f2, int n2, const unsigned int* init, int s, int cap,
                       int final_stage, unsigned int* outTriples, unsigned int* outKeys,
                       unsigned long long* counter, unsigned long long capacity)
{
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)n0 * n1 * n2;
    if (tid >= tot) return;
    int a = (int)(tid % n0); unsigned long long r = tid / n0;
    int b = (int)(r % n1); int c = (int)(r / n1);
    unsigned int fa = f0[a], fb = f1[b], fc = f2[c];
    int ninit = 1 << s;
    unsigned int key = 0;
    for (int i = 0; i < ninit; i++) {
        unsigned int base = init[i];
        for (int t = 0; t < 8; t++) {
            unsigned int m = base & ((t & 1) ? fa : ~fa) & ((t & 2) ? fb : ~fb) & ((t & 4) ? fc : ~fc) & 0xFFFFu;
            int k = pc(m);
            if (k > cap) return;
            if (k) key |= 1u << (i | (t << s));
        }
    }
    unsigned long long pos = atomicAdd(counter, 1ULL);
    if (pos < capacity) {
        if (final_stage) outKeys[pos] = key;
        else outTriples[pos] = (unsigned int)tid;
    }
}

__global__ void stageB(const unsigned int* triples, unsigned long long ntrip,
                       const unsigned int* f0, int n0, const unsigned int* f1, int n1,
                       const unsigned int* f2, int n2, const unsigned int* f3, int n3,
                       const unsigned int* init, int s,
                       unsigned int* outKeys, unsigned long long* counter, unsigned long long capacity)
{
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= ntrip * (unsigned long long)n3) return;
    unsigned long long p = tid / n3; int d = (int)(tid % n3);
    unsigned long long tt = triples[p];
    int a = (int)(tt % n0); unsigned long long r = tt / n0;
    int b = (int)(r % n1); int c = (int)(r / n1);
    unsigned int fa = f0[a], fb = f1[b], fc = f2[c], fd = f3[d];
    int ninit = 1 << s;
    unsigned int key = 0;
    for (int i = 0; i < ninit; i++) {
        unsigned int base = init[i];
        for (int t = 0; t < 16; t++) {
            unsigned int m = base & ((t & 1) ? fa : ~fa) & ((t & 2) ? fb : ~fb) & ((t & 4) ? fc : ~fc)
                                  & ((t & 8) ? fd : ~fd) & 0xFFFFu;
            int k = pc(m);
            if (k > 1) return;
            if (k) key |= 1u << (i | (t << s));
        }
    }
    unsigned long long pos = atomicAdd(counter, 1ULL);
    if (pos < capacity) outKeys[pos] = key;
}
}
'''
mod = cp.RawModule(code=SRC, options=('--std=c++17',))
kA = mod.get_function('stageA')
kB = mod.get_function('stageB')
CAP_TRIP = 1 << 26
CAP_KEYS = 1 << 29
d_trip = cp.empty(CAP_TRIP, dtype=cp.uint32)
d_keys = cp.empty(CAP_KEYS, dtype=cp.uint32)
d_cnt = cp.zeros(1, dtype=cp.uint64)


def phi_gpu(init, fl, s, nT):
    d_init = cp.asarray(np.array(init, dtype=np.uint32))
    n = [len(x) for x in fl]
    df = [cp.asarray(np.array(x, dtype=np.uint32)) for x in fl]
    tot = n[0] * n[1] * n[2]
    cap3 = 1 << (nT - 3)
    d_cnt.fill(0)
    final = 1 if nT == 3 else 0
    kA(((tot + 255) // 256,), (256,), (df[0], np.int32(n[0]), df[1], np.int32(n[1]), df[2], np.int32(n[2]),
                                       d_init, np.int32(s), np.int32(cap3), np.int32(final), d_trip, d_keys,
                                       d_cnt, np.uint64(CAP_TRIP if not final else CAP_KEYS)))
    c = int(d_cnt.get()[0])
    if nT == 3:
        assert c <= CAP_KEYS, "key buffer overflow"
        nkeys = c
    else:
        assert c <= CAP_TRIP, "triple buffer overflow"
        d_cnt.fill(0)
        totB = c * n[3]
        kB(((totB + 255) // 256,), (256,), (d_trip, np.uint64(c), df[0], np.int32(n[0]), df[1], np.int32(n[1]),
                                           df[2], np.int32(n[2]), df[3], np.int32(n[3]), d_init, np.int32(s),
                                           d_keys, d_cnt, np.uint64(CAP_KEYS)))
        nkeys = int(d_cnt.get()[0])
        assert nkeys <= CAP_KEYS, ("key buffer overflow", nkeys)
    if nkeys == 0:
        return 0, 0
    keys = cp.sort(d_keys[:nkeys])
    uk, uc = cp.unique(keys, return_counts=True)
    comp = (~uk).astype(cp.uint32)
    idx = cp.searchsorted(uk, comp)
    idx = cp.minimum(idx, uk.size - 1)
    match = uk[idx] == comp
    prod = cp.where(match, uc.astype(cp.int64) * uc[idx].astype(cp.int64), 0)
    phi = int(prod.sum())
    phif = float(cp.where(match, uc.astype(cp.float64) * uc[idx].astype(cp.float64), 0).sum())
    assert abs(phi - phif) <= 1e-9 * max(phif, 1) + 0.5
    return phi, nkeys


def M_gpu(n, rows, j, verbose=True):
    assert n == 5 and len(rows) == 5
    m = n - 1; N = 1 << m
    S = [A for A in rows if A >> j & 1]; T = [A for A in rows if not A >> j & 1]
    Sp = [se.restrict_mask(A, j, n) for A in S]; Tp = [se.restrict_mask(A, j, n) for A in T]
    s = len(S); nT = len(T)
    assert nT in (3, 4)
    gs = se.enum_g(m, Sp)
    if not gs:
        return 0
    orbs = se.g_orbits(m, gs)
    fl = sorted([se.funcs_on(m, A, False) for A in Tp], key=len)
    tot = 0; t0 = time.time(); maxk = 0
    for gi, (g, sz) in enumerate(orbs):
        init = [0] * (1 << s)
        for x in range(N):
            v = 0
            for k, f in enumerate(g):
                if f >> x & 1: v |= 1 << k
            init[v] |= 1 << x
        phi, nk = phi_gpu(init, fl, s, nT)
        maxk = max(maxk, nk)
        tot += phi * sz
        if verbose and (gi % 50 == 0 or gi == len(orbs) - 1):
            print(f"   orbit {gi+1}/{len(orbs)} leaves={nk} elapsed={time.time()-t0:.0f}s", flush=True)
    if verbose:
        print(f"  j={j} |S|={s} #g={len(gs)} orbits={len(orbs)} max leaves/g={maxk}", flush=True)
    return tot


if __name__ == "__main__":
    mode = sys.argv[1]
    res = json.load(open("results5.json"))
    tests = [("1,2,8,16,17", None), ]
    if mode == "validate":
        # heavy classes already computed on CPU (run order 3233..3235)
        for rows, j in [([1, 2, 4, 7, 8], 0), ([1, 2, 3, 4, 8], 2), ([1, 1, 2, 4, 8], 1)]:
            key = ",".join(map(str, rows))
            t = time.time(); M = M_gpu(5, rows, j)
            print("VALIDATE", key, "j", j, "gpu", M, "cpu", res[key]["M"], "match", str(M) == res[key]["M"],
                  f"{time.time()-t:.0f}s", flush=True)
    elif mode == "final":
        rows = [1, 2, 4, 8, 16]; key = ",".join(map(str, rows))
        assert key not in res
        t = time.time(); M = M_gpu(5, rows, 0)
        print("FINAL", key, "M", M, f"{time.time()-t:.0f}s", flush=True)
        res[key] = {"M": str(M), "method": "gpu_split", "j": 0, "time": time.time() - t}
        json.dump(res, open("results5.json", "w"))
