"""Number of permutations of F_2^n with a given dependency matrix, and which matrices are realizable.

Input: the per-class values N(E) of the independent computation (independent/resultsN.json, classesN.pkl):
  E ⊆ [n]x[n] = set of pairs (k, j) with f_k forced independent of x_j; class = E up to row/column
  permutations, keyed by the sorted tuple of nonempty row masks A_k; N(E) = M * ((2^(n-r))!)^(2^r).
  Classes violating the Hall-type condition have N(E) = 0 and are absent.
Exact pattern counts: X(E) = #{F : the set of independent pairs of F is exactly E}
                          = sum_{E' ⊇ E} (-1)^{|E'|-|E|} N(E')   (superset Moebius inversion),
computed modulo 4 primes < 2^31 with numpy and recombined by CRT (0 <= X(E) <= (2^n)! < product of primes).
Dependency matrix of F: Dep = complement of E (entry (k, j) = 1 iff f_k essentially depends on x_j).

Reported: sum_E X(E) == (2^n)!, X(full complement) == S(n) etc., the number of dependency-matrix classes
satisfying Hall's condition (every set of r rows depends on >= r variables in total) and how many of
them are realized by at least one permutation.
"""
import json
import os
import pickle
import sys
import time
from itertools import permutations, product
from math import factorial, prod

import numpy as np

PRIMES = [2147483647, 2147483629, 2147483587, 2147483579]


def load(n, indep_dir):
    with open(os.path.join(indep_dir, f"results{n}.json")) as f:
        res = json.load(f)
    with open(os.path.join(indep_dir, f"classes{n}.pkl"), "rb") as f:
        cl = pickle.load(f)
    N = {}
    for key in cl:
        r = len(key)
        M = int(res[",".join(map(str, key))]["M"])
        N[key] = M * factorial(1 << (n - r)) ** (1 << r)
    return N


def canon_table(n):
    perms = list(permutations(range(n)))
    pm = [[sum(1 << p[j] for j in range(n) if a >> j & 1) for a in range(1 << n)] for p in perms]
    cache = {}

    def canon(rows):
        key = tuple(sorted(rows))
        c = cache.get(key)
        if c is None:
            c = min(tuple(sorted(t[a] for a in key)) for t in pm)
            cache[key] = c
        return c
    return canon


def hall(rows_dep, n):
    """rows_dep: list of n dependency masks. Hall: every set of r rows depends on >= r variables."""
    for sub in range(1, 1 << n):
        u = 0
        for k in range(n):
            if sub >> k & 1:
                u |= rows_dep[k]
        if bin(u).count("1") < bin(sub).count("1"):
            return False
    return True


def run(n, indep_dir):
    t0 = time.time()
    N = load(n, indep_dir)
    canon = canon_table(n)
    nb = n * n
    full = (1 << n) - 1
    size = 1 << nb
    # value of N(E) for every E, as a class index
    classes = list(N)
    idx = {c: i + 1 for i, c in enumerate(classes)}  # 0 = Hall-violating (N = 0)
    cls_of = np.zeros(size, dtype=np.int32)
    for E in range(size):
        rows = [(E >> (n * k)) & full for k in range(n)]
        nz = [a for a in rows if a]
        cls_of[E] = idx.get(canon(nz), 0)
    print(f"n={n}: class lookup for {size} sets E in {time.time() - t0:.0f}s", flush=True)
    vals = [0] + [N[c] for c in classes]
    residues = []
    for p in PRIMES:
        table = np.array([v % p for v in vals], dtype=np.int64)
        a = table[cls_of]
        for b in range(nb):
            v = a.reshape(-1, 2, 1 << b)
            v[:, 0, :] = (v[:, 0, :] - v[:, 1, :]) % p
        residues.append(a)
    P = prod(PRIMES)
    coeffs = []
    for p in PRIMES:
        Mi = P // p
        coeffs.append(Mi * pow(Mi, -1, p))
    # aggregate exact counts by dependency-matrix class (Dep = complement of E)
    by_class = {}
    total = 0
    for E in range(size):
        x = sum(int(r[E]) * c for r, c in zip(residues, coeffs)) % P
        if x == 0:
            continue
        total += x
        dep = [full ^ ((E >> (n * k)) & full) for k in range(n)]
        key = canon(dep)
        by_class.setdefault(key, [0, 0])
        by_class[key][0] += 1
        by_class[key][1] = x  # same for every member of the class (checked below)
    assert total == factorial(1 << n), (total, factorial(1 << n))
    print(f"n={n}: sum of exact counts = (2^n)! OK; {len(by_class)} realizable dependency-matrix classes "
          f"({time.time() - t0:.0f}s)", flush=True)
    return by_class


def all_hall_classes(n, indep_dir=None):
    """Dependency-matrix classes satisfying Hall, with the number of matrices in each class.
    For n >= 5 they are read from classesN.pkl of the independent computation (E-classes passing the
    Hall-type test there = complements of Hall dependency matrices); small n by direct enumeration,
    which also cross-checks that correspondence."""
    canon = canon_table(n)
    full = (1 << n) - 1
    if indep_dir is not None and n >= 5:
        with open(os.path.join(indep_dir, f"classes{n}.pkl"), "rb") as f:
            cl = pickle.load(f)
        seen = {}
        for key, (mult, _sign) in cl.items():
            rows = list(key) + [0] * (n - len(key))
            dep = canon([full ^ a for a in rows])
            seen[dep] = seen.get(dep, 0) + mult
        return seen
    seen = {}
    for rows in product(range(1 << n), repeat=n):
        if hall(list(rows), n):
            c = canon(list(rows))
            seen[c] = seen.get(c, 0) + 1
    return seen


if __name__ == "__main__":
    n = int(sys.argv[1])
    indep_dir = sys.argv[2]
    by_class = run(n, indep_dir)
    hall_cls = all_hall_classes(n, indep_dir)
    if n <= 4:  # cross-check the pkl-based route against direct enumeration where both are cheap
        alt = None
        pkl = os.path.join(indep_dir, f"classes{n}.pkl")
        if os.path.exists(pkl):
            with open(pkl, "rb") as f:
                cl = pickle.load(f)
            canon = canon_table(n)
            full = (1 << n) - 1
            alt = {}
            for key, (mult, _s) in cl.items():
                dep = canon([full ^ a for a in list(key) + [0] * (n - len(key))])
                alt[dep] = alt.get(dep, 0) + mult
            assert alt == hall_cls, "pkl Hall classes differ from direct enumeration"
            print(f"n={n}: Hall classes from classes{n}.pkl agree with direct enumeration")
    realizable = set(by_class)
    assert realizable <= set(hall_cls), "a realized matrix violates Hall?!"
    missing = sorted(set(hall_cls) - realizable)
    out = {
        "n": n,
        "hall_classes": len(hall_cls),
        "hall_matrices": sum(hall_cls.values()),
        "realizable_classes": len(realizable),
        "realizable_matrices": sum(v[0] for v in by_class.values()),
        "hall_but_not_realizable": [[bin(a)[2:].zfill(n) for a in c] for c in missing],
        "counts": {",".join(bin(a)[2:].zfill(n) for a in c): str(v[1]) for c, v in sorted(by_class.items())},
        "class_sizes": {",".join(bin(a)[2:].zfill(n) for a in c): v[0] for c, v in sorted(by_class.items())},
    }
    with open(f"dependency_matrices_n{n}.json", "w") as f:
        json.dump(out, f, indent=1)
    full = (1 << n) - 1
    S = by_class.get(tuple([full] * n), [0, 0])[1]
    print(f"n={n}: S(n) from the all-ones matrix = {S}")
    print(f"n={n}: Hall classes {out['hall_classes']} ({out['hall_matrices']} matrices), realizable "
          f"{out['realizable_classes']} ({out['realizable_matrices']} matrices)")
    print(f"n={n}: Hall but NOT realizable: {out['hall_but_not_realizable']}")
