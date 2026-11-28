"""M(E) via free columns (a different decomposition from split_engine).

Let Z = columns j with no row k having j in A_k ("free" variables), z = |Z|, C = the other c = n-z columns.
Writing x = (x_C, x_Z), every constrained row f_k is invariant only under directions inside C, so for each fixed
x_Z the local map  phi_{x_Z} = (f_k(., x_Z))_k : F_2^c -> F_2^r  is an arbitrary tuple of V_{A_k}-invariant
functions on F_2^c, chosen independently for the 2^z values of x_Z.  The histogram of F_R is the sum of the
local histograms, so with D_0(h) = #{local maps with histogram h},
    M(E) = D_0^{*2^z}(u),  u = 2^{n-r} everywhere,
computed by repeated squaring D_{t+1} = D_t * D_t (histograms with an entry > u are dropped, they can never
be completed), and finally M = sum_h D_{z-1}(h) D_{z-1}(u-h).
"""
import numpy as np, numba as nb
from split_engine import funcs_on, pc32


def restrict(A, cols):
    out = 0
    for t, c in enumerate(cols):
        if A >> c & 1:
            out |= 1 << t
    return out


@nb.njit(cache=True)
def local_keys(tl, tlen, r, npts, u, bbits):
    """enumerate all local maps (product of function lists), return histogram keys (dropping overfull)."""
    total = 1
    for d in range(r):
        total *= tlen[d]
    out = np.empty(total, dtype=np.int64)
    cnt = 0
    idx = np.zeros(r, dtype=np.int64)
    for it in range(total):
        rem = it
        for d in range(r):
            idx[d] = rem % tlen[d]
            rem //= tlen[d]
        hist = np.zeros(1 << r, dtype=np.int64)
        ok = True
        for x in range(npts):
            y = 0
            for d in range(r):
                if (tl[d, idx[d]] >> x) & 1:
                    y |= 1 << d
            hist[y] += 1
            if hist[y] > u:
                ok = False
                break
        if ok:
            key = 0
            for y in range(1 << r):
                key |= hist[y] << (bbits * y)
            out[cnt] = key
            cnt += 1
    return out[:cnt]


@nb.njit(cache=True)
def uniq(a):
    a = np.sort(a)
    n = a.shape[0]
    uk = np.empty(n, dtype=np.int64)
    uc = np.empty(n, dtype=np.int64)
    m = 0
    i = 0
    while i < n:
        k = a[i]
        c = 0
        while i < n and a[i] == k:
            c += 1
            i += 1
        uk[m] = k
        uc[m] = c
        m += 1
    return uk[:m], uc[:m]


@nb.njit(cache=True)
def fits(a, b, nbins, bbits, u):
    mask = (1 << bbits) - 1
    for y in range(nbins):
        if ((a >> (bbits * y)) & mask) + ((b >> (bbits * y)) & mask) > u:
            return False
    return True


@nb.njit(cache=True)
def square(uk, uc, nbins, bbits, u):
    """D*D as (keys, counts); counts may get large -> keep as float64 shadow to detect overflow."""
    m = uk.shape[0]
    # first pass count
    tot = 0
    for i in range(m):
        for j in range(m):
            if fits(uk[i], uk[j], nbins, bbits, u):
                tot += 1
    keys = np.empty(tot, dtype=np.int64)
    vals = np.empty(tot, dtype=np.int64)
    valf = np.empty(tot, dtype=np.float64)
    t = 0
    for i in range(m):
        for j in range(m):
            if fits(uk[i], uk[j], nbins, bbits, u):
                keys[t] = uk[i] + uk[j]
                vals[t] = uc[i] * uc[j]
                valf[t] = float(uc[i]) * float(uc[j])
                t += 1
    order = np.argsort(keys)
    keys = keys[order]
    vals = vals[order]
    valf = valf[order]
    ok = np.empty(tot, dtype=np.int64)
    oc = np.empty(tot, dtype=np.int64)
    of = np.empty(tot, dtype=np.float64)
    mm = 0
    i = 0
    while i < tot:
        k = keys[i]
        s = 0
        sf = 0.0
        while i < tot and keys[i] == k:
            s += vals[i]
            sf += valf[i]
            i += 1
        ok[mm] = k
        oc[mm] = s
        of[mm] = sf
        mm += 1
    return ok[:mm], oc[:mm], of[:mm]


@nb.njit(cache=True)
def final_pair(uk, uc, ukey):
    tot = 0
    totf = 0.0
    m = uk.shape[0]
    for i in range(m):
        other = ukey - uk[i]
        p = np.searchsorted(uk, other)
        if p < m and uk[p] == other:
            tot += uc[i] * uc[p]
            totf += float(uc[i]) * float(uc[p])
    return tot, totf


def M_free(n, rows, verbose=False):
    r = len(rows)
    if r == 0:
        return 1
    used = 0
    for A in rows:
        used |= A
    Ccols = [c for c in range(n) if used >> c & 1]
    z = n - len(Ccols)
    assert z >= 1
    c = len(Ccols)
    npts = 1 << c
    u = 1 << (n - r)
    bbits = (n - r) + 1
    nbins = 1 << r
    Ap = [restrict(A, Ccols) for A in rows]
    tls = [funcs_on(c, A, False) for A in Ap]
    L = max(len(x) for x in tls)
    tl = np.zeros((r, L), dtype=np.int64)
    for i, x in enumerate(tls):
        tl[i, :len(x)] = x
    tlen = np.array([len(x) for x in tls], dtype=np.int64)
    keys = local_keys(tl, tlen, r, npts, u, bbits)
    uk, uc = uniq(keys)
    sizes = [len(uk)]
    for t in range(z - 1):
        uk, uc, uf = square(uk, uc, nbins, bbits, u)
        assert np.all(np.abs(uc.astype(np.float64) - uf) <= 1e-9 * np.maximum(uf, 1.0) + 0.5), "overflow"
        sizes.append(len(uk))
    ukey = 0
    for y in range(nbins):
        ukey |= u << (bbits * y)
    tot, totf = final_pair(uk, uc, ukey)
    assert abs(float(tot) - totf) <= 1e-9 * max(totf, 1.0) + 0.5, "overflow"
    if verbose:
        print("  free columns z=", z, "distribution sizes", sizes)
    return int(tot)
