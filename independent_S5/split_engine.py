"""M(E) via splitting on one column j (meet in the middle over the two halves x_j=0 / x_j=1).

Rows R (constrained rows, A_k nonempty).  S = {k : j in A_k} (rows invariant under e_j), T = R minus S.
X' = F_2^{n-1} (all variables but x_j).  F_S(x',0) = F_S(x',1) =: g(x').  On half b the T rows are
arbitrary functions H^b on X' with the invariances V_{A_k}.  F_R balanced  <=>  h(g,H^0) + h(g,H^1) = u
where h(g,H)(y) = #{x' : (g(x'),H(x')) = y}, u = 2^{n-r}.
M = sum_g sum_h C_g(h) C_g(u-h).   g ranges over S-tuples balanced on X' (necessary), reduced to orbits
under translations of X' and complementation of S rows (both preserve Phi(g)=sum_h C_g(h)C_g(u-h)).
"""
import numpy as np, numba as nb
from numba import prange


def popcount(x):
    return bin(x).count('1')


def funcs_on(m, Ainv, balanced):
    """all functions on F_2^m (as 2^m-bit masks) invariant under span(e_i, i in Ainv)."""
    N = 1 << m
    reps = [x for x in range(N) if x & Ainv == 0]
    W = [x for x in range(N) if x & ~Ainv == 0]
    out = []
    for bits in range(1 << len(reps)):
        if balanced and popcount(bits) * 2 != len(reps):
            continue
        mask = 0
        for i, rp in enumerate(reps):
            if bits >> i & 1:
                for w in W:
                    mask |= 1 << (rp | w)
        out.append(mask)
    return out


def restrict_mask(A, j, n):
    """A (over n columns) -> mask over the n-1 columns != j"""
    out = 0
    t = 0
    for c in range(n):
        if c == j:
            continue
        if A >> c & 1:
            out |= 1 << t
        t += 1
    return out


def enum_g(m, Slist):
    """all tuples of functions (masks on F_2^m) for the S rows, jointly balanced on F_2^m."""
    N = 1 << m
    s = len(Slist)
    if s == 0:
        return [()]
    cands = [funcs_on(m, A, True) for A in Slist]
    res = []
    full = (1 << N) - 1

    def rec(d, fibers, cur):
        if d == s:
            res.append(tuple(cur))
            return
        half = (N >> d) // 2
        for f in cands[d]:
            if all(popcount(F & f) == half for F in fibers):
                cur.append(f)
                rec(d + 1, [F & ~f for F in fibers] + [F & f for F in fibers], cur)
                cur.pop()

    rec(0, [full], [])
    return res


def transl(mask, c, N):
    out = 0
    for x in range(N):
        if mask >> x & 1:
            out |= 1 << (x ^ c)
    return out


def g_orbits(m, gs):
    """orbits of g tuples under translations of F_2^m and complementation of each S row."""
    N = 1 << m
    full = (1 << N) - 1
    seen = set()
    out = []
    gset = set(gs)
    for g in gs:
        if g in seen:
            continue
        orb = {g}
        stack = [g]
        while stack:
            h = stack.pop()
            nbrs = [tuple(transl(f, c, N) for f in h) for c in range(N)]
            for k in range(len(h)):
                nbrs.append(tuple((f ^ full) if i == k else f for i, f in enumerate(h)))
            for q in nbrs:
                if q not in orb:
                    orb.add(q)
                    stack.append(q)
        assert orb <= gset
        seen |= orb
        out.append((g, len(orb)))
    assert sum(sz for _, sz in out) == len(gs)
    return out


@nb.njit(cache=True)
def pc32(x):
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) & 0xFFFFFFFF) >> 24


@nb.njit(cache=True)
def t_leaves(init_cls, s, tl, tlen, nT, caps, bbits, buf):
    """DFS over T rows. init_cls: 2^s point masks (classes by g value).
    tl: nT x L function masks, caps[d] = max class size allowed after d T rows.
    Writes histogram keys of leaves to buf (grown if needed); returns (buf, count)."""
    ncls0 = 1 << s
    maxc = ncls0 << nT
    cls = np.zeros((nT + 1, maxc), dtype=np.int64)
    for i in range(ncls0):
        cls[0, i] = init_cls[i]
    idx = np.zeros(nT + 1, dtype=np.int64)
    cnt = 0
    if nT == 0:
        key = 0
        for y in range(ncls0):
            key |= pc32(cls[0, y]) << (bbits * y)
        buf[0] = key
        return buf, 1
    d = 0
    idx[0] = 0
    while d >= 0:
        if idx[d] >= tlen[d]:
            d -= 1
            if d >= 0:
                idx[d] += 1
            continue
        f = tl[d, idx[d]]
        nc = ncls0 << d
        cap = caps[d + 1]
        ok = True
        for i in range(nc):
            a = cls[d, i] & f
            b = cls[d, i] & ~f
            if pc32(a) > cap or pc32(b) > cap:
                ok = False
                break
            cls[d + 1, i] = b
            cls[d + 1, i + nc] = a
        if ok:
            if d + 1 == nT:
                key = 0
                for y in range(nc * 2):
                    key |= pc32(cls[d + 1, y]) << (bbits * y)
                if cnt >= buf.shape[0]:
                    nb_ = np.empty(buf.shape[0] * 2, dtype=np.int64)
                    nb_[:cnt] = buf[:cnt]
                    buf = nb_
                buf[cnt] = key
                cnt += 1
            else:
                d += 1
                idx[d] = 0
                continue
        idx[d] += 1
    return buf, cnt


@nb.njit(cache=True)
def phi_from_keys(buf, cnt, ukey):
    a = np.sort(buf[:cnt])
    uk = np.empty(cnt, dtype=np.int64)
    uc = np.empty(cnt, dtype=np.int64)
    m = 0
    i = 0
    while i < cnt:
        k = a[i]
        c = 0
        while i < cnt and a[i] == k:
            c += 1
            i += 1
        uk[m] = k
        uc[m] = c
        m += 1
    tot = 0
    totf = 0.0
    for i in range(m):
        other = ukey - uk[i]
        p = np.searchsorted(uk[:m], other)
        if p < m and uk[p] == other:
            tot += uc[i] * uc[p]
            totf += float(uc[i]) * float(uc[p])
    return tot, totf, cnt, m


@nb.njit(parallel=True, cache=True)
def phi_batch(inits, s, tl, tlen, nT, caps, bbits, ukey, out, outf, leaves):
    G = inits.shape[0]
    for gi in prange(G):
        buf = np.empty(1 << 16, dtype=np.int64)
        buf, cnt = t_leaves(inits[gi], s, tl, tlen, nT, caps, bbits, buf)
        t, tf, c, m = phi_from_keys(buf, cnt, ukey)
        out[gi] = t
        outf[gi] = tf
        leaves[gi] = c


def M_split(n, rows, j, verbose=False):
    r = len(rows)
    if r == 0:
        return 1
    m = n - 1
    N = 1 << m
    S = [A for A in rows if A >> j & 1]
    T = [A for A in rows if not A >> j & 1]
    Sp = [restrict_mask(A, j, n) for A in S]
    Tp = [restrict_mask(A, j, n) for A in T]
    s = len(S)
    nT = len(T)
    gs = enum_g(m, Sp)
    if len(gs) == 0:
        return 0
    orbs = g_orbits(m, gs) if s > 0 else [((), 1)]
    u = 1 << (n - r)
    bbits = (n - r) + 1
    ukey = 0
    for y in range(1 << r):
        ukey |= u << (bbits * y)
    tls = [funcs_on(m, A, False) for A in Tp]
    tls.sort(key=len)
    L = max([len(x) for x in tls] + [1])
    tl = np.zeros((max(nT, 1), L), dtype=np.int64)
    for i, x in enumerate(tls):
        tl[i, :len(x)] = x
    tlen = np.array([len(x) for x in tls] + ([0] if nT == 0 else []), dtype=np.int64)
    caps = np.array([u << (nT - d) for d in range(nT + 1)], dtype=np.int64)
    inits = np.zeros((len(orbs), 1 << s), dtype=np.int64)
    for gi, (g, _) in enumerate(orbs):
        for x in range(N):
            v = 0
            for k, f in enumerate(g):
                if f >> x & 1:
                    v |= 1 << k
            inits[gi, v] |= 1 << x
    out = np.zeros(len(orbs), dtype=np.int64)
    outf = np.zeros(len(orbs))
    leaves = np.zeros(len(orbs), dtype=np.int64)
    phi_batch(inits, s, tl, tlen, nT, caps, bbits, ukey, out, outf, leaves)
    for a, b in zip(out, outf):
        assert abs(float(a) - b) <= 1e-9 * max(1.0, b) + 0.5, "int64 overflow"
    tot = sum(int(o) * sz for o, (g, sz) in zip(out, orbs))
    if verbose:
        print("  j=", j, "|S|=", s, "#g=", len(gs), "orbits=", len(orbs), "max leaves/g=", int(leaves.max()),
              "total leaves=", int(leaves.sum()))
    return tot


# ---------------------------------------------------------------------------------------------
# Memory-bounded variant: leaves are buffered in chunks, each chunk is sorted / deduplicated and
# merged into an accumulated sorted (key, count) table.  Same mathematics as t_leaves + phi_from_keys.

@nb.njit(cache=True)
def _compress_merge(chunk, cnt, ak, ac, am):
    a = np.sort(chunk[:cnt])
    # unique of chunk
    ck = np.empty(cnt, dtype=np.int64)
    cc = np.empty(cnt, dtype=np.int64)
    m = 0
    i = 0
    while i < cnt:
        k = a[i]
        c = 0
        while i < cnt and a[i] == k:
            c += 1
            i += 1
        ck[m] = k
        cc[m] = c
        m += 1
    # merge (ak,ac)[:am] with (ck,cc)[:m]
    nk = np.empty(am + m, dtype=np.int64)
    nc = np.empty(am + m, dtype=np.int64)
    p = 0
    q = 0
    t = 0
    while p < am or q < m:
        if q >= m or (p < am and ak[p] < ck[q]):
            nk[t] = ak[p]; nc[t] = ac[p]; p += 1
        elif p >= am or ck[q] < ak[p]:
            nk[t] = ck[q]; nc[t] = cc[q]; q += 1
        else:
            nk[t] = ak[p]; nc[t] = ac[p] + cc[q]; p += 1; q += 1
        t += 1
    return nk, nc, t


@nb.njit(cache=True)
def t_table(init_cls, s, tl, tlen, nT, caps, bbits, CH):
    ncls0 = 1 << s
    maxc = ncls0 << nT
    cls = np.zeros((nT + 1, maxc), dtype=np.int64)
    for i in range(ncls0):
        cls[0, i] = init_cls[i]
    ak = np.empty(0, dtype=np.int64)
    ac = np.empty(0, dtype=np.int64)
    am = 0
    chunk = np.empty(CH, dtype=np.int64)
    cnt = 0
    leaves = 0
    if nT == 0:
        key = 0
        for y in range(ncls0):
            key |= pc32(cls[0, y]) << (bbits * y)
        ak = np.empty(1, dtype=np.int64); ac = np.ones(1, dtype=np.int64); ak[0] = key
        return ak, ac, 1, 1
    idx = np.zeros(nT + 1, dtype=np.int64)
    d = 0
    while d >= 0:
        if idx[d] >= tlen[d]:
            d -= 1
            if d >= 0:
                idx[d] += 1
            continue
        f = tl[d, idx[d]]
        nc = ncls0 << d
        cap = caps[d + 1]
        ok = True
        for i in range(nc):
            a = cls[d, i] & f
            b = cls[d, i] & ~f
            if pc32(a) > cap or pc32(b) > cap:
                ok = False
                break
            cls[d + 1, i] = b
            cls[d + 1, i + nc] = a
        if ok:
            if d + 1 == nT:
                key = 0
                for y in range(nc * 2):
                    key |= pc32(cls[d + 1, y]) << (bbits * y)
                chunk[cnt] = key
                cnt += 1
                leaves += 1
                if cnt == CH:
                    ak, ac, am = _compress_merge(chunk, cnt, ak, ac, am)
                    cnt = 0
            else:
                d += 1
                idx[d] = 0
                continue
        idx[d] += 1
    if cnt > 0:
        ak, ac, am = _compress_merge(chunk, cnt, ak, ac, am)
    return ak, ac, am, leaves


@nb.njit(cache=True)
def phi_from_table(uk, uc, m, ukey):
    tot = 0
    totf = 0.0
    for i in range(m):
        other = ukey - uk[i]
        p = np.searchsorted(uk[:m], other)
        if p < m and uk[p] == other:
            tot += uc[i] * uc[p]
            totf += float(uc[i]) * float(uc[p])
    return tot, totf


@nb.njit(parallel=True, cache=True)
def phi_batch2(inits, s, tl, tlen, nT, caps, bbits, ukey, out, outf, leaves, distinct, CH):
    G = inits.shape[0]
    for gi in prange(G):
        uk, uc, m, lv = t_table(inits[gi], s, tl, tlen, nT, caps, bbits, CH)
        t, tf = phi_from_table(uk, uc, m, ukey)
        out[gi] = t
        outf[gi] = tf
        leaves[gi] = lv
        distinct[gi] = m


def M_split2(n, rows, j, verbose=False, threads=None, CH=1 << 24):
    import numba
    r = len(rows)
    if r == 0:
        return 1
    m = n - 1
    N = 1 << m
    S = [A for A in rows if A >> j & 1]
    T = [A for A in rows if not A >> j & 1]
    Sp = [restrict_mask(A, j, n) for A in S]
    Tp = [restrict_mask(A, j, n) for A in T]
    s = len(S)
    nT = len(T)
    gs = enum_g(m, Sp)
    if len(gs) == 0:
        return 0
    orbs = g_orbits(m, gs) if s > 0 else [((), 1)]
    u = 1 << (n - r)
    bbits = (n - r) + 1
    ukey = 0
    for y in range(1 << r):
        ukey |= u << (bbits * y)
    tls = [funcs_on(m, A, False) for A in Tp]
    tls.sort(key=len)
    L = max([len(x) for x in tls] + [1])
    tl = np.zeros((max(nT, 1), L), dtype=np.int64)
    for i, x in enumerate(tls):
        tl[i, :len(x)] = x
    tlen = np.array([len(x) for x in tls] + ([0] if nT == 0 else []), dtype=np.int64)
    caps = np.array([u << (nT - d) for d in range(nT + 1)], dtype=np.int64)
    # shuffle orbit order (load balancing of prange chunks); the sum does not depend on the order
    import random as _random
    _rng = _random.Random(12345)
    orbs = list(orbs)
    _rng.shuffle(orbs)
    inits = np.zeros((len(orbs), 1 << s), dtype=np.int64)
    for gi, (g, _) in enumerate(orbs):
        for x in range(N):
            v = 0
            for k, f in enumerate(g):
                if f >> x & 1:
                    v |= 1 << k
            inits[gi, v] |= 1 << x
    out = np.zeros(len(orbs), dtype=np.int64)
    outf = np.zeros(len(orbs))
    leaves = np.zeros(len(orbs), dtype=np.int64)
    distinct = np.zeros(len(orbs), dtype=np.int64)
    old = numba.get_num_threads()
    if threads:
        numba.set_num_threads(threads)
    try:
        phi_batch2(inits, s, tl, tlen, nT, caps, bbits, ukey, out, outf, leaves, distinct, CH)
    finally:
        numba.set_num_threads(old)
    for a, b in zip(out, outf):
        assert abs(float(a) - b) <= 1e-9 * max(1.0, b) + 0.5, "int64 overflow"
    tot = sum(int(o) * sz for o, (g, sz) in zip(out, orbs))
    if verbose:
        print("  j=", j, "|S|=", s, "#g=", len(gs), "orbits=", len(orbs), "max leaves/g=", int(leaves.max()),
              "max distinct/g=", int(distinct.max()), "total leaves=", int(leaves.sum()), flush=True)
    return tot
