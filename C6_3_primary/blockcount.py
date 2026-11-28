"""Exact counting of jointly balanced 3-tuples (or k <= 3) with a block factorization.

Pattern (J_1..J_k): f_i ignores the variables in J_i. U = union, u = |U|, block = span(e_j : j in U) (2^u points),
positions = 2^{n-u} cosets. On each block the rows are independent local functions (constant on cosets of
span(J_i) inside the block), so the global histogram of (f_1..f_k) (2^k bins) is the sum of N = 2^{n-u}
independent local histograms, and
    M(J) = [z^target] P(z)^N,   P(z) = sum_{local configs} z^{local histogram},  target = 2^{n-k} in every bin.

Coefficient extraction ('alias-free torus'): with T = 2^{n-k} and L = T + 1, using the 2^k - 1 bin variables
z_1..z_{2^k-1} (bin 0 implicit), the coefficient at (T,..,T) equals L^{-(2^k-1)} sum_{omega in mu_L^{2^k-1}} P(omega)^N.
Proof: a monomial with h_i = T mod L for all i >= 1 and h_0 = 2^k T - sum h_i >= 0 has h_i = T + m_i L, m_i >= 0,
sum m_i L <= T < L, so all m_i = 0.  The sum is evaluated exactly modulo several primes p = 1 (mod L) and
recombined by CRT (bound: M <= (#local configs)^N).
"""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "8")
import numpy as np
import numba as nb
from math import prod


def popcount(x):
    return bin(x).count("1")


def local_configs_rows(u, J):
    """For a row ignoring mask J inside a block of dimension u: coset index of every block point."""
    free = [b for b in range(u) if not (J >> b & 1)]
    idx = np.zeros(1 << u, dtype=np.int64)
    for x in range(1 << u):
        c = 0
        for t, b in enumerate(free):
            c |= (x >> b & 1) << t
        idx[x] = c
    return idx, 1 << len(free)


@nb.njit(cache=True)
def _enum3(idx1, n1, idx2, n2, idx3, n3, npts, out):
    # out: histogram counts keyed by packed histogram (8 bins x 6 bits) -> we return array of packed keys
    cnt = 0
    for c1 in range(1 << n1):
        for c2 in range(1 << n2):
            for c3 in range(1 << n3):
                key = 0
                h = np.zeros(8, dtype=np.int64)
                for x in range(npts):
                    y = ((c1 >> idx1[x]) & 1) | (((c2 >> idx2[x]) & 1) << 1) | (((c3 >> idx3[x]) & 1) << 2)
                    h[y] += 1
                for b in range(8):
                    key |= h[b] << (7 * b)
                out[cnt] = key
                cnt += 1
    return cnt


def local_hist(u, Js):
    """Distribution of local histograms for rows ignoring masks Js (within block dim u). Returns (H, W):
    H int64 array (#distinct, 2^k) and W int64 multiplicities."""
    k = len(Js)
    rows = [local_configs_rows(u, J) for J in Js]
    total = prod(1 << r[1] for r in rows)
    if k < 3:
        # pad with dummy rows ignoring everything (constant 0 function only) -> handled by k-specific bins
        raise NotImplementedError
    assert total <= 1 << 28, total
    out = np.zeros(total, dtype=np.int64)
    _enum3(rows[0][0], rows[0][1], rows[1][0], rows[1][1], rows[2][0], rows[2][1], 1 << u, out)
    keys, W = np.unique(out, return_counts=True)
    H = np.array([[(int(kk) >> (7 * b)) & 127 for b in range(8)] for kk in keys], dtype=np.int64)
    return H, W.astype(np.int64), total


# ---------------- primes / roots ----------------
def is_prime(m):
    if m < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if m % p == 0:
            return m == p
    d, s = m - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, m)
        if x in (1, m - 1):
            continue
        for _ in range(s - 1):
            x = x * x % m
            if x == m - 1:
                break
        else:
            return False
    return True


def prime_factors(m):
    f, d = set(), 2
    while d * d <= m:
        while m % d == 0:
            f.add(d)
            m //= d
        d += 1
    if m > 1:
        f.add(m)
    return f


def primes_1modL(L, count, start=(1 << 31) - 1):
    ps = []
    p = start - (start - 1) % L
    while len(ps) < count:
        if is_prime(p):
            ps.append(p)
        p -= L
    return ps


def root_of_order(L, p):
    qs = prime_factors(L)
    for r in range(2, 10000):
        z = pow(r, (p - 1) // L, p)
        if all(pow(z, L // q, p) != 1 for q in qs) and pow(z, L, p) == 1:
            return z
    raise RuntimeError


@nb.njit(parallel=True, cache=True)
def _torus_sum(H, W, L, D, N, primes, zetapows, Tt):
    """sum over k in Z_L^D of P(zeta^k)^N zeta^{-T sum k} mod each prime. H: (J, D) exponents mod L."""
    J = H.shape[0]
    npr = primes.shape[0]
    acc = np.zeros((L, npr), dtype=np.int64)
    rest = L ** (D - 2)
    for k1 in nb.prange(L):
        e = np.empty(J, dtype=np.int64)
        c = np.zeros(L, dtype=np.int64)
        loc = np.zeros(npr, dtype=np.int64)
        kk = np.zeros(D, dtype=np.int64)
        kk[0] = k1
        hl = H[:, D - 1].copy()
        for r in range(rest):
            t = r
            for d in range(D - 2, 0, -1):
                kk[d] = t % L
                t //= L
            ksum0 = 0
            for d in range(D - 1):
                ksum0 += kk[d]
            for j in range(J):
                s = 0
                for d in range(D - 1):
                    s += kk[d] * H[j, d]
                e[j] = s % L
            for kl in range(L):
                for e_ in range(L):
                    c[e_] = 0
                for j in range(J):
                    c[e[j]] += W[j]
                    x = e[j] + hl[j]
                    if x >= L:
                        x -= L
                    e[j] = x
                sh = (L - (Tt * (ksum0 + kl)) % L) % L
                for pi in range(npr):
                    p = primes[pi]
                    v = 0
                    for e_ in range(L):
                        v = (v + (c[e_] % p) * zetapows[pi, e_]) % p
                    res = 1
                    b = v
                    m = N
                    while m > 0:
                        if m & 1:
                            res = res * b % p
                        b = b * b % p
                        m >>= 1
                    res = res * zetapows[pi, sh] % p
                    loc[pi] = (loc[pi] + res) % p
        for pi in range(npr):
            acc[k1, pi] = loc[pi]
    return acc


def crt(residues, primes):
    x, m = 0, 1
    for r, p in zip(residues, primes):
        t = ((r - x) * pow(m, -1, p)) % p
        x += m * t
        m *= p
    return x, m


def coeff_uniform(H, W, N, T, bound_bits):
    """[z^(T,...,T)] (sum_j W_j z^{H_j})^N for 8-bin histograms H (bins sum to the block size)."""
    L = T + 1
    D = H.shape[1] - 1
    Hr = (H[:, 1:] % L).astype(np.int64)
    npr = bound_bits // 30 + 2
    primes = primes_1modL(L, npr)
    zp = np.array([[pow(root_of_order(L, p), e, p) for e in range(L)] for p in primes], dtype=np.int64)
    acc = _torus_sum(Hr, W.astype(np.int64), L, D, N, np.array(primes, dtype=np.int64), zp, T)
    res = []
    for pi, p in enumerate(primes):
        s = int(acc[:, pi].sum()) % p
        res.append(s * pow(pow(L, D, p), -1, p) % p)
    x, m = crt(res, primes)
    assert x < m // 2 ** 20, "CRT bound too tight"
    return x


def M_pattern(n, Js_global):
    """Exact M for 3 rows ignoring masks Js_global (subsets of [n]) via block factorization (any u)."""
    U = 0
    for J in Js_global:
        U |= J
    ub = [b for b in range(n) if U >> b & 1]
    u = len(ub)
    Js = []
    for J in Js_global:
        m = 0
        for t, b in enumerate(ub):
            if J >> b & 1:
                m |= 1 << t
        Js.append(m)
    H, W, total = local_hist(u, Js)
    N = 1 << (n - u)
    T = 1 << (n - 3)
    if N == 1:
        hit = np.all(H == T, axis=1)
        return int(W[hit].sum())
    bits = int(N * np.log2(float(total))) + 2
    return coeff_uniform(H, W, N, T, bits)
