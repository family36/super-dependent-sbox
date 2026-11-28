"""'Fix one row, DP the other two' engine for M(J_1, J_2, J_3) (3 rows, any union size u, including u = n).

Choose a row r with |J_r| >= 2 (f_r depends on m_r = n - |J_r| <= n-2 variables). Enumerate every balanced f_r,
reduced by the group (translations of F_2^{m_r}) x (complement of f_r): translating the whole configuration and
complementing row r are bijections that preserve the pattern and the uniform target, so M_r(f_r) is constant on
orbits. For fixed f_r the other rows s, t factor over the cosets ('positions') of span(J_s u J_t): on each
position the local pair (f_s, f_t) is free, and the 8-bin histogram of (f_r, f_s, f_t) is the sum over positions of
local histograms (which depend on the restriction of f_r to the position). The count of local choices with total
histogram = uniform target is computed by a DP over positions with an open-addressing hash table, exactly modulo
several primes (< 2^31) and recombined by CRT.
"""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "8")
import numpy as np
import numba as nb
from itertools import combinations
from math import comb
from blockcount import crt, is_prime

BITS = 5  # bits per bin in packed histograms (bins <= 31)


def primes_below(count, start=(1 << 31) - 1):
    ps, p = [], start
    while len(ps) < count:
        if is_prime(p):
            ps.append(p)
        p -= 2
    return ps


def bits_of(mask, n):
    return [b for b in range(n) if mask >> b & 1]


def compress(x, positions):
    r = 0
    for t, b in enumerate(positions):
        r |= (x >> b & 1) << t
    return r


@nb.njit(cache=True)
def _local_keys(bg, ys, yt, npts):
    """bg: f_r values on block points (array npts); ys: (Cs, npts), yt: (Ct, npts). Packed keys for all configs."""
    Cs = ys.shape[0]
    Ct = yt.shape[0]
    out = np.empty(Cs * Ct, dtype=np.int64)
    h = np.zeros(8, dtype=np.int64)
    i = 0
    for a in range(Cs):
        for b in range(Ct):
            for k in range(8):
                h[k] = 0
            for x in range(npts):
                h[bg[x] | (ys[a, x] << 1) | (yt[b, x] << 2)] += 1
            key = 0
            for k in range(8):
                key |= h[k] << (5 * k)
            out[i] = key
            i += 1
    return out


@nb.njit(cache=True)
def _dp(seq, lk_start, lk_len, lkeys, lw, T, primes):
    """seq: sequence of local-type indices (one per position). Returns count of total histogram (T,...,T) mod primes."""
    npr = primes.shape[0]
    cap = 1 << 10
    keys = np.full(cap, -1, dtype=np.int64)
    vals = np.zeros((cap, npr), dtype=np.int64)
    # insert zero state
    keys[0] = 0
    for pi in range(npr):
        vals[0, pi] = 1
    nstate = 1
    maxbin = T
    for step in range(seq.shape[0]):
        ty = seq[step]
        s0 = lk_start[ty]
        ln = lk_len[ty]
        ncap = cap
        # estimate size: grow until load < 0.5 (rehash on the fly if needed)
        nkeys = np.full(ncap, -1, dtype=np.int64)
        nvals = np.zeros((ncap, npr), dtype=np.int64)
        ncount = 0
        for i in range(cap):
            k0 = keys[i]
            if k0 < 0:
                continue
            for j in range(ln):
                lkey = lkeys[s0 + j]
                nk = k0 + lkey
                ok = True
                for b in range(8):
                    if (nk >> (5 * b)) & 31 > maxbin:
                        ok = False
                        break
                if not ok:
                    continue
                # grow if needed
                if 2 * (ncount + 1) > ncap:
                    ncap2 = ncap * 2
                    k2 = np.full(ncap2, -1, dtype=np.int64)
                    v2 = np.zeros((ncap2, npr), dtype=np.int64)
                    for q in range(ncap):
                        if nkeys[q] >= 0:
                            hh = ((nkeys[q] ^ (nkeys[q] >> 17)) * 0x2545F491) & (ncap2 - 1)
                            while k2[hh] >= 0:
                                hh = (hh + 1) & (ncap2 - 1)
                            k2[hh] = nkeys[q]
                            for pi in range(npr):
                                v2[hh, pi] = nvals[q, pi]
                    nkeys = k2
                    nvals = v2
                    ncap = ncap2
                hh = ((nk ^ (nk >> 17)) * 0x2545F491) & (ncap - 1)
                while nkeys[hh] >= 0 and nkeys[hh] != nk:
                    hh = (hh + 1) & (ncap - 1)
                if nkeys[hh] < 0:
                    nkeys[hh] = nk
                    ncount += 1
                w = lw[s0 + j]
                for pi in range(npr):
                    p = primes[pi]
                    nvals[hh, pi] = (nvals[hh, pi] + vals[i, pi] * (w % p)) % p
        keys = nkeys
        vals = nvals
        cap = ncap
        nstate = ncount
    target = 0
    for b in range(8):
        target |= T << (5 * b)
    res = np.zeros(npr, dtype=np.int64)
    for i in range(cap):
        if keys[i] == target:
            for pi in range(npr):
                res[pi] = vals[i, pi]
    return res


def row_values(J, block_bits, n):
    """All local configs of a row ignoring J on a block spanned by block_bits: (C, npts) 0/1 array."""
    u = len(block_bits)
    freeb = [t for t, b in enumerate(block_bits) if not (J >> b & 1)]
    ncos = 1 << len(freeb)
    idx = np.array([compress(x, freeb) for x in range(1 << u)], dtype=np.int64)
    C = np.array([[(c >> idx[x]) & 1 for x in range(1 << u)] for c in range(1 << ncos)], dtype=np.int64)
    return C


def balanced_functions(m):
    """All balanced f on F_2^m as integer bitmasks (bit x = f(x))."""
    N = 1 << m
    out = []
    for S in combinations(range(N), N // 2):
        v = 0
        for x in S:
            v |= 1 << x
        out.append(v)
    return np.array(out, dtype=np.int64) if N <= 62 else out


def orbit_reps(m):
    """Orbit representatives (with sizes) of balanced functions on F_2^m under translations and complement."""
    N = 1 << m
    funcs = balanced_functions(m)
    full = (1 << N) - 1
    seen = {}
    reps = []
    fl = [int(f) for f in funcs]
    for f in fl:
        if f in seen:
            continue
        orb = set()
        for c in range(N):
            g = 0
            for x in range(N):
                if f >> x & 1:
                    g |= 1 << (x ^ c)
            orb.add(g)
            orb.add(g ^ full)
        for g in orb:
            seen[g] = True
        reps.append((f, len(orb)))
    assert sum(s for _, s in reps) == len(fl)
    return reps


def M_R1(n, Js, r, nprimes=None, verbose=False):
    s, t = [i for i in range(3) if i != r]
    Up = Js[s] | Js[t]
    block_bits = bits_of(Up, n)
    pos_bits = [b for b in range(n) if not (Up >> b & 1)]
    u = len(block_bits)
    T = 1 << (n - 3)
    ys = row_values(Js[s], block_bits, n)
    yt = row_values(Js[t], block_bits, n)
    rfree = [b for b in range(n) if not (Js[r] >> b & 1)]
    m = len(rfree)
    reps = orbit_reps(m)
    if nprimes is None:
        nprimes = (3 * (1 << n)) // 30 + 2
    primes = np.array(primes_below(nprimes), dtype=np.int64)
    # point x = block part + position part; f_r index = compress(x, rfree)
    pts_block = []
    for x_b in range(1 << u):
        xb = 0
        for t_, b in enumerate(block_bits):
            if x_b >> t_ & 1:
                xb |= 1 << b
        pts_block.append(xb)
    pos_list = []
    for p in range(1 << len(pos_bits)):
        xp = 0
        for t_, b in enumerate(pos_bits):
            if p >> t_ & 1:
                xp |= 1 << b
        pos_list.append(xp)
    ridx = np.array([[compress(xp | xb, rfree) for xb in pts_block] for xp in pos_list], dtype=np.int64)
    total = [0] * nprimes
    cache = {}
    for f, size in reps:
        bgs = (f >> ridx) & 1  # (P, npts)
        types = {}
        seq = []
        for row in bgs:
            key = row.tobytes()
            if key not in types:
                types[key] = row
            seq.append(list(types).index(key))
        lk_start, lk_len, lks, lws = [], [], [], []
        off = 0
        for key, row in types.items():
            if key not in cache:
                keys = _local_keys(row.astype(np.int64), ys, yt, 1 << u)
                uk, cnt = np.unique(keys, return_counts=True)
                cache[key] = (uk, cnt.astype(np.int64))
            uk, cnt = cache[key]
            lk_start.append(off)
            lk_len.append(len(uk))
            lks.append(uk)
            lws.append(cnt)
            off += len(uk)
        res = _dp(np.array(seq, dtype=np.int64), np.array(lk_start, dtype=np.int64),
                  np.array(lk_len, dtype=np.int64), np.concatenate(lks), np.concatenate(lws), T, primes)
        for i in range(nprimes):
            total[i] = (total[i] + int(res[i]) * size) % int(primes[i])
    x, mod = crt(total, [int(p) for p in primes])
    assert x < mod >> 20
    return x
