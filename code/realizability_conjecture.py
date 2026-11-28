"""Test: a dependency matrix is realizable by a permutation of F_2^n iff
  (H) Hall: every set of r rows depends on >= r variables in total, and
  (L) the rows with at most two dependencies are linearly independent over GF(2) when row k is
      identified with its dependency vector (e_a for one dependency, e_a + e_b for two).

Why (L) is necessary: a balanced Boolean function that essentially depends on exactly the variables
x_a, x_b is x_a + x_b + c (the only balanced functions of two variables using both); one depending only
on x_a is x_a + c. So those rows of F are affine with linear parts e_a or e_a + e_b. If these linear
parts are dependent, a nonzero combination of those rows of F is constant, so F is not a bijection.
(H) is necessary because r rows depending on fewer than r variables take fewer than 2^r values.

The script compares the prediction with the realizable classes computed from exact counts.
"""

import os as _os


def _data(name):
    """Find a data file in the current directory or in ../data (public repository layout)."""
    if _os.path.exists(name):
        return name
    alt = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "data", name)
    return alt
import json
import sys
from itertools import permutations, product


def canon(rows, n):
    best = None
    for p in permutations(range(n)):
        t = tuple(sorted(sum(1 << p[j] for j in range(n) if a >> j & 1) for a in rows))
        if best is None or t < best:
            best = t
    return best


def hall(rows, n):
    for sub in range(1, 1 << n):
        u = 0
        for k in range(n):
            if sub >> k & 1:
                u |= rows[k]
        if bin(u).count("1") < bin(sub).count("1"):
            return False
    return True


def low_rows_independent(rows):
    vecs = [a for a in rows if 1 <= bin(a).count("1") <= 2]
    basis = []
    for v in vecs:
        for b in basis:
            v = min(v, v ^ b)
        if v == 0:
            return False
        basis.append(v)
    return True


if __name__ == "__main__":
    for n in map(int, sys.argv[1:]):
        data = json.load(open(_data(f"dependency_matrices_n{n}.json")))
        realizable = {canon([int(x, 2) for x in k.split(",")], n) for k in data["counts"]}
        seen = set()
        fp = fn = agree = 0
        bad = []
        for rows in product(range(1 << n), repeat=n):
            c = canon(list(rows), n)
            if c in seen:
                continue
            seen.add(c)
            pred = hall(list(c), n) and low_rows_independent(list(c))
            real = c in realizable
            if pred == real:
                agree += 1
            else:
                bad.append(([bin(a)[2:].zfill(n) for a in c], "predicted" if pred else "not predicted", "realizable" if real else "not realizable"))
        print(f"n={n}: {len(seen)} classes of n x n 0/1 matrices; prediction agrees on {agree}; disagreements: {len(bad)}")
        for b in bad[:20]:
            print("   ", b)
