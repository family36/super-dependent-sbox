"""Spot-check rows of certificate_n5.tsv.gz with deliberately naive, definition-level code.

Pure Python, no numba, no XOR reformulation, no bitset triangles. For a row (a, b, weight, m, edges, tris):
  - weight must equal the size of the orbit of the pair (a, b) under
      G = {x -> pi(x) xor c} (acting on both rows) x {complement row 1} x {complement row 2};
  - L' = degenerate balanced f with f(0) = 0 such that (a, b, f) is jointly balanced
         (checked by counting how many of the 32 inputs fall in each of the 8 value classes);
  - m = |L'|; edges = #{i<j : (a, b, f_i, f_j) jointly balanced};
    tris = #{i<j<k : (a, b, f_i, f_j, f_k) jointly balanced}   (i.e. a permutation of F_2^5).
Also checks that every function in L' is degenerate by testing each variable directly.
"""

import os as _os


def _data(name):
    """Find a data file in the current directory or in ../data (public repository layout)."""
    if _os.path.exists(name):
        return name
    alt = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "data", name)
    return alt
import gzip
import random
import sys
from itertools import combinations, permutations

n, N = 5, 32


def bit(f, x):
    return (f >> x) & 1


def depends(f, j):
    return any(bit(f, x) != bit(f, x ^ (1 << j)) for x in range(N))


def degenerate(f):
    return any(not depends(f, j) for j in range(n))


def jointly_balanced(fs):
    counts = {}
    for x in range(N):
        key = tuple(bit(f, x) for f in fs)
        counts[key] = counts.get(key, 0) + 1
    target = N >> len(fs)
    return len(counts) == (1 << len(fs)) and all(v == target for v in counts.values())


def all_degenerate_balanced():
    out = []
    for j in range(n):
        others = [i for i in range(n) if i != j]
        for ones in combinations(range(16), 8):
            ones = set(ones)
            f = 0
            for x in range(N):
                y = sum(((x >> i) & 1) << t for t, i in enumerate(others))
                if y in ones:
                    f |= 1 << x
            out.append(f)
    return sorted(set(out))


def point_maps():
    maps = []
    for pi in permutations(range(n)):
        for c in range(N):
            maps.append([sum(((x >> j) & 1) << pi[j] for j in range(n)) ^ c for x in range(N)])
    return maps


def act(mp, f):
    g = 0
    for x in range(N):
        if bit(f, x):
            g |= 1 << mp[x]
    return g


def check_row(a, b, weight, m, edges, tris, funcs, maps):
    full = (1 << N) - 1
    orbit = set()
    for mp in maps:
        ga, gb = act(mp, a), act(mp, b)
        for e1 in (0, full):
            for e2 in (0, full):
                orbit.add((ga ^ e1, gb ^ e2))
    problems = []
    if len(orbit) != weight:
        problems.append(f"weight {weight} != orbit size {len(orbit)}")
    L = [f for f in funcs if bit(f, 0) == 0 and jointly_balanced([a, b, f])]
    if not all(degenerate(f) for f in L):
        problems.append("non-degenerate function in L'")
    if len(L) != m:
        problems.append(f"m {m} != {len(L)}")
    adj = {i: set() for i in range(len(L))}
    e = 0
    for i, j in combinations(range(len(L)), 2):
        if jointly_balanced([a, b, L[i], L[j]]):
            adj[i].add(j); adj[j].add(i); e += 1
    if e != edges:
        problems.append(f"edges {edges} != {e}")
    t = 0
    for i in range(len(L)):
        for j in adj[i]:
            if j <= i:
                continue
            for k in adj[i] & adj[j]:
                if k > j and jointly_balanced([a, b, L[i], L[j], L[k]]):
                    t += 1
    if t != tris:
        problems.append(f"tris {tris} != {t}")
    return problems


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    max_m = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rows = []
    with gzip.open(_data("certificate_n5.tsv.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            a, b, w, m, e, t = line.split()
            rows.append((int(a, 16), int(b, 16), int(w), int(m), int(e), int(t)))
    print(f"{len(rows)} rows; total weight = {sum(r[2] for r in rows)} (should be D_2 = 1277145000)")
    funcs = all_degenerate_balanced()
    print(f"{len(funcs)} degenerate balanced functions (should be 63700)", flush=True)
    maps = point_maps()
    random.seed(seed)
    pool = [r for r in rows if r[3] <= max_m]
    sample = random.sample(pool, min(count, len(pool)))
    bad = 0
    for r in sample:
        p = check_row(*r, funcs, maps)
        print(f"{r[0]:08x} {r[1]:08x} m={r[3]} edges={r[4]} tris={r[5]}: {'OK' if not p else p}", flush=True)
        bad += bool(p)
    print(f"checked {len(sample)} rows (m <= {max_m}, seed {seed}): {bad} with problems")
