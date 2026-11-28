"""Independent engine for N(J1,J2,J3) = #{(f1,f2,f3) jointly balanced, f_i invariant under V_{J_i}}.

See README.md for the derivation.  Summary:
  * variables are grouped by type T = {i : x_j ignored by f_i};  z = #type {1,2,3} is dropped (n' = n - z);
  * D = #type {} (all three depend).  The 2^D slices x_D = const are independent, so
    N = L^{*2^D}(u,...,u), L = distribution of the 8-cell histogram of one slice, u = 2^{n'-3};
  * one slice is a 'triangle': f1 on (A,B,s1), f2 on (A,C,s2), f3 on (B,C,s3).  Private variables s_i are
    collapsed into weights p_i in [0, 2^{s_i}] (multiplicity binom(2^{s_i}, p_i)).
  * we FIX (f1, f2) and run a subset-sum DP over the cells (b,c) of f3.  (f1,f2) enters only through
    g(b,c)[v1 v2] = sum_a c1(v1; p1(a,b)) c2(v2; p2(a,c)), which is a sum over the 2^A 'columns' a, so (f1,f2) is
    enumerated as a MULTISET of column types (non-decreasing sequences), weighted by a multinomial coefficient.
All counts are computed modulo 5 primes (CRT) with a float64 shadow.
"""
import numpy as np
import numba as nb
from numba import prange
from math import comb, factorial
import itertools

PR = np.array([2147483647, 2147483629, 2147483587, 2147483579, 2147483563], dtype=np.int64)
NP = len(PR)


def crt(res):
    x, M = 0, 1
    for r, p in zip(res, PR.tolist()):
        r = int(r) % p
        t = ((r - x) * pow(M, -1, p)) % p
        x += M * t
        M *= p
    return x, M


def build_types(B, C, s1, s2):
    nb_, nc_ = 1 << B, 1 << C
    q1, q2 = 1 << s1, 1 << s2
    ncell = nb_ * nc_
    types = list(itertools.product(range(q1 + 1), repeat=nb_))
    types2 = list(itertools.product(range(q2 + 1), repeat=nc_))
    K = len(types) * len(types2)
    G = np.zeros((K, ncell, 4), dtype=np.int64)
    W = np.zeros((K, NP), dtype=np.int64)
    Wf = np.zeros(K, dtype=np.float64)
    t = 0
    for P1 in types:
        for P2 in types2:
            w = 1
            for p in P1: w *= comb(q1, p)
            for p in P2: w *= comb(q2, p)
            for b in range(nb_):
                for c in range(nc_):
                    cell = b * nc_ + c
                    for v1 in range(2):
                        a1 = P1[b] if v1 else q1 - P1[b]
                        for v2 in range(2):
                            a2 = P2[c] if v2 else q2 - P2[c]
                            G[t, cell, v1 * 2 + v2] = a1 * a2
            for i in range(NP): W[t, i] = w % int(PR[i])
            Wf[t] = float(w)
            t += 1
    return G, W, Wf


def modtables(L, s3):
    fact = np.zeros((NP,), dtype=np.int64)
    inv = np.zeros((L + 1, NP), dtype=np.int64)
    q3 = 1 << s3
    b3 = np.zeros((q3 + 1, NP), dtype=np.int64)
    b3f = np.zeros(q3 + 1, dtype=np.float64)
    for i in range(NP):
        p = int(PR[i])
        fact[i] = factorial(L) % p
        for r in range(1, L + 1): inv[r, i] = pow(r, -1, p)
        for k in range(q3 + 1): b3[k, i] = comb(q3, k) % p
    for k in range(q3 + 1): b3f[k] = float(comb(q3, k))
    return fact, inv, b3, b3f


@nb.njit(cache=True)
def f3_dp(g, H, ncell, q3, u, b3, b3f, target, cur, curf, nxt, nxtf, act, act2, inact):
    """DP over the cells of f3.  g: (ncell,4) ; state Y in [0,u]^4 (index base u+1).
    Returns number of active final states (listed in act[:na], values in cur/curf).
    Constraints: Y <= u, H - Y <= u at the end (pruned with the remaining maximum)."""
    U1 = u + 1
    # remaining max contribution suffix sums
    rem = np.zeros((ncell + 1, 4), dtype=np.int64)
    for c in range(ncell - 1, -1, -1):
        for v in range(4):
            rem[c, v] = rem[c + 1, v] + q3 * g[c, v]
    na = 1
    act[0] = 0
    for i in range(cur.shape[1]): cur[0, i] = 1
    curf[0] = 1.0
    inact[0] = 1
    for c in range(ncell):
        na2 = 0
        for ai in range(na):
            s = act[ai]
            y0 = s % U1; y1 = (s // U1) % U1; y2 = (s // (U1 * U1)) % U1; y3 = s // (U1 * U1 * U1)
            for p3 in range(q3 + 1):
                z0 = y0 + p3 * g[c, 0]; z1 = y1 + p3 * g[c, 1]; z2 = y2 + p3 * g[c, 2]; z3 = y3 + p3 * g[c, 3]
                if z0 > u or z1 > u or z2 > u or z3 > u:
                    continue
                # final Y >= H - u  and (target) final Y == u
                lo0 = H[0] - u; lo1 = H[1] - u; lo2 = H[2] - u; lo3 = H[3] - u
                if target:
                    lo0 = u; lo1 = u; lo2 = u; lo3 = u
                if z0 + rem[c + 1, 0] < lo0 or z1 + rem[c + 1, 1] < lo1 or z2 + rem[c + 1, 2] < lo2 or z3 + rem[c + 1, 3] < lo3:
                    continue
                t = z0 + U1 * (z1 + U1 * (z2 + U1 * z3))
                if inact[t] != 2:
                    inact[t] = 2
                    act2[na2] = t
                    na2 += 1
                    for i in range(cur.shape[1]): nxt[t, i] = 0
                    nxtf[t] = 0.0
                for i in range(cur.shape[1]):
                    nxt[t, i] = (nxt[t, i] + cur[s, i] * b3[p3, i]) % PR[i]
                nxtf[t] += curf[s] * b3f[p3]
        for ai in range(na):
            inact[act[ai]] = 0
        for ai in range(na2):
            t = act2[ai]
            inact[t] = 1
            for i in range(cur.shape[1]): cur[t, i] = nxt[t, i]
            curf[t] = nxtf[t]
            act[ai] = t
        na = na2
        if na == 0:
            break
    for ai in range(na):
        inact[act[ai]] = 0
    return na


@nb.njit(cache=True)
def run_root(r0, G, W, Wf, L, K, ncell, q3, u, fact, inv, b3, b3f, target, dist, distf, two_s3, mtot):
    """Enumerate all non-decreasing sequences t_1<=...<=t_L with t_1 = r0.  target: return count at Y=u, H=2u.
    else accumulate into dist (dense over 7 histogram coords)."""
    U1 = u + 1
    S4 = U1 ** 4
    cur = np.zeros((S4, NP), dtype=np.int64); curf = np.zeros(S4)
    nxt = np.zeros((S4, NP), dtype=np.int64); nxtf = np.zeros(S4)
    act = np.zeros(S4, dtype=np.int64); act2 = np.zeros(S4, dtype=np.int64)
    inact = np.zeros(S4, dtype=np.int8)
    seq = np.zeros(L, dtype=np.int64)
    run = np.zeros(L, dtype=np.int64)
    gs = np.zeros((L + 1, ncell, 4), dtype=np.int64)
    Hs = np.zeros((L + 1, 4), dtype=np.int64)
    ms = np.zeros((L + 1, NP), dtype=np.int64)
    mf = np.zeros(L + 1)
    for i in range(NP): ms[0, i] = fact[i]
    mf[0] = 1.0
    for k in range(1, L + 1): mf[0] *= k
    out = np.zeros(NP, dtype=np.int64)
    outf = 0.0
    nleaf = 0
    # depth d: choosing seq[d]  (seq[0] fixed to r0)
    d = 0
    seq[0] = r0
    while True:
        t = seq[d]
        if t >= K or (d == 0 and t != r0):
            if d == 0:
                break
            d -= 1
            seq[d] += 1
            continue
        r = 1
        if d > 0 and seq[d - 1] == t:
            r = run[d - 1] + 1
        run[d] = r
        ok = True
        for v in range(4):
            h = 0
            for c in range(ncell):
                h += G[t, c, v]
            Hs[d + 1, v] = Hs[d, v] + two_s3 * h
            if Hs[d + 1, v] > 2 * u:
                ok = False
        if not ok:
            seq[d] += 1
            continue
        for c in range(ncell):
            for v in range(4):
                gs[d + 1, c, v] = gs[d, c, v] + G[t, c, v]
        for i in range(NP):
            ms[d + 1, i] = ms[d, i] * W[t, i] % PR[i] * inv[r, i] % PR[i]
        mf[d + 1] = mf[d] * Wf[t] / r
        if d + 1 < L:
            d += 1
            seq[d] = t
            continue
        # leaf
        good = True
        if target:
            for v in range(4):
                if Hs[L, v] != 2 * u:
                    good = False
        if good:
            nleaf += 1
            na = f3_dp(gs[L], Hs[L], ncell, q3, u, b3, b3f, target, cur, curf, nxt, nxtf, act, act2, inact)
            if target:
                tg = u + U1 * (u + U1 * (u + U1 * u))
                for ai in range(na):
                    if act[ai] == tg:
                        for i in range(NP):
                            out[i] = (out[i] + ms[L, i] * cur[tg, i]) % PR[i]
                        outf += mf[L] * curf[tg]
            else:
                for ai in range(na):
                    s = act[ai]
                    ss = s
                    y0 = ss % U1; ss //= U1
                    y1 = ss % U1; ss //= U1
                    y2 = ss % U1; ss //= U1
                    y3 = ss
                    yy = (y0, y1, y2, y3)
                    idx = 0
                    mul = 1
                    okh = True
                    for w in range(7):
                        v = w >> 1
                        yv = yy[v]
                        hv = yv if (w & 1) else Hs[L, v] - yv
                        if hv < 0 or hv > u:
                            okh = False
                        idx += hv * mul
                        mul *= U1
                    if Hs[L, 3] - y3 < 0 or Hs[L, 3] - y3 > u:
                        okh = False
                    if okh:
                        for i in range(NP):
                            dist[idx, i] = (dist[idx, i] + ms[L, i] * cur[s, i]) % PR[i]
                        distf[idx] += mf[L] * curf[s]
        seq[d] += 1
    return out, outf, nleaf


@nb.njit(parallel=True, cache=True)
def run_target(G, W, Wf, L, K, ncell, q3, u, fact, inv, b3, b3f, two_s3):
    outs = np.zeros((K, NP), dtype=np.int64)
    outf = np.zeros(K)
    nl = np.zeros(K, dtype=np.int64)
    dummy = np.zeros((1, NP), dtype=np.int64)
    dummyf = np.zeros(1)
    for r0 in prange(K):
        o, of, n_ = run_root(r0, G, W, Wf, L, K, ncell, q3, u, fact, inv, b3, b3f, True, dummy, dummyf, two_s3, 0)
        for i in range(NP): outs[r0, i] = o[i]
        outf[r0] = of
        nl[r0] = n_
    return outs, outf, nl


def groups_of(cnt, perm):
    def c(Tn):
        return cnt[sum(1 << perm[i] for i in range(3) if Tn >> i & 1)]
    return dict(D=c(0), A=c(4), B=c(2), C=c(1), s1=c(6), s2=c(5), s3=c(3), z=c(7))


def cost_of(g):
    K = (2 ** g['s1'] + 1) ** (2 ** g['B']) * (2 ** g['s2'] + 1) ** (2 ** g['C'])
    comp = comb(2 ** g['A'] + K - 1, K - 1)
    return comp * (2 ** (g['B'] + g['C'])) * (2 ** g['s3'] + 1)


def best_groups(cnt):
    return min((cost_of(groups_of(cnt, p)), p) for p in itertools.permutations(range(3)))


def local_dist(g, u):
    """distribution of the local (one D-slice) histogram; returns (dist mod primes, distf, U1)"""
    A, B, C, s1, s2, s3 = g['A'], g['B'], g['C'], g['s1'], g['s2'], g['s3']
    G, W, Wf = build_types(B, C, s1, s2)
    K = G.shape[0]; ncell = G.shape[1]; L = 1 << A
    fact, inv, b3, b3f = modtables(L, s3)
    U1 = u + 1
    dist = np.zeros((U1 ** 7, NP), dtype=np.int64)
    distf = np.zeros(U1 ** 7)
    for r0 in range(K):
        run_root(r0, G, W, Wf, L, K, ncell, 1 << s3, u, fact, inv, b3, b3f, False, dist, distf, 1 << s3, 0)
    return dist, distf


@nb.njit(cache=True)
def conv_step(Ls, Lsf, sA, sumA, Ld, Ldf, sB, sumB, U1, u, out, outf):
    """out[h+h'] += Ls[h]*Ld[h'] for h in sA (total sumA), h' in sB (total sumB), all 8 cells <= u."""
    for ia in range(sA.shape[0]):
        a = sA[ia]
        ca = np.zeros(7, dtype=np.int64)
        x = a; sa = 0
        for k in range(7):
            ca[k] = x % U1; x //= U1; sa += ca[k]
        la = sumA - sa
        for ib in range(sB.shape[0]):
            b = sB[ib]
            x = b; sb = 0; idx = 0; mul = 1; ok = True
            for k in range(7):
                cb = x % U1; x //= U1; sb += cb
                cc = ca[k] + cb
                if cc > u:
                    ok = False
                    break
                idx += cc * mul; mul *= U1
            if not ok:
                continue
            if la + (sumB - sb) > u:
                continue
            for i in range(NP):
                out[idx, i] = (out[idx, i] + Ls[a, i] * Ld[b, i]) % PR[i]
            outf[idx] += Lsf[a] * Ldf[b]


@nb.njit(cache=True)
def pair_at_u(La, Laf, sA, sumA, Lb, Lbf, U1, u):
    """sum_h La[h] Lb[u-h]."""
    out = np.zeros(NP, dtype=np.int64); outf = 0.0
    for ia in range(sA.shape[0]):
        a = sA[ia]
        x = a; idx = 0; mul = 1
        for k in range(7):
            c = x % U1; x //= U1
            idx += (u - c) * mul; mul *= U1
        for i in range(NP):
            out[i] = (out[i] + La[a, i] * Lb[idx, i]) % PR[i]
        outf += Laf[a] * Lbf[idx]
    return out, outf


def support(Lf, L):
    s = np.nonzero(Lf > 0)[0]
    # sanity: residues vanish outside float support
    return s.astype(np.int64)


def N_class(cnt, n, verbose=False, perm=None):
    """N(J1,J2,J3) for the type-count vector cnt (index = 3-bit mask T of rows ignoring the variable)."""
    z = cnt[7]
    npr = n - z
    if npr < 3:
        return 0
    if perm is None:
        cost, perm = best_groups(cnt)
    g = groups_of(cnt, perm)
    u = 1 << (npr - 3)
    D = g['D']
    if D == 0:
        G, W, Wf = build_types(g['B'], g['C'], g['s1'], g['s2'])
        K = G.shape[0]; ncell = G.shape[1]; L = 1 << g['A']
        fact, inv, b3, b3f = modtables(L, g['s3'])
        outs, outf, nl = run_target(G, W, Wf, L, K, ncell, 1 << g['s3'], u, fact, inv, b3, b3f, 1 << g['s3'])
        res = [int(outs[:, i].astype(object).sum()) % int(PR[i]) for i in range(NP)]
        val, M = crt(res)
        fl = float(outf.sum())
    else:
        dist, distf = local_dist(g, u)
        U1 = u + 1
        m = npr - D
        Kc = 1 << D
        half = Kc // 2
        cur, curf, tot = dist, distf, 1 << m
        for _ in range(half - 1):
            out = np.zeros_like(dist); outf_ = np.zeros_like(distf)
            conv_step(cur, curf, support(curf, cur), tot, dist, distf, support(distf, dist), 1 << m, U1, u, out, outf_)
            cur, curf, tot = out, outf_, tot + (1 << m)
        r, fl = pair_at_u(cur, curf, support(curf, cur), tot, cur, curf, U1, u)
        val, M = crt(r)
    if val > M // 2:
        raise RuntimeError("CRT range")
    if fl > 0 and abs(val - fl) > 1e-9 * fl + 1:
        raise RuntimeError(f"float mismatch {val} {fl} {cnt}")
    if fl == 0 and val != 0:
        raise RuntimeError(f"float zero but val {val} {cnt}")
    return val
