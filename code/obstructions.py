"""Explain non-realizable dependency matrices by 'tight blocks'.

A set R of output rows is tight if the union of their dependency sets has exactly |R| variables.
Then (f_k)_{k in R} is a function of those |R| variables only and must be a permutation of F_2^{|R|}
(it is balanced onto F_2^{|R|}), so its |R| x |R| block must itself be a realizable dependency matrix.
Hence: if some tight block is non-realizable, the whole matrix is non-realizable.

A non-realizable matrix all of whose PROPER tight blocks are realizable is called primitive.
This script lists, for each n, the primitive obstructions (up to row/column permutations), using the
realizable sets computed by dependency_matrices.py for smaller n.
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
from itertools import combinations, permutations


def canon(rows, n):
    best = None
    for p in permutations(range(n)):
        t = tuple(sorted(sum(1 << p[j] for j in range(n) if a >> j & 1) for a in rows))
        if best is None or t < best:
            best = t
    return best


def parse(s):
    return [int(x, 2) for x in s.split(",")] if isinstance(s, str) else [int(x, 2) for x in s]


def proper_tight_blocks(rows, n):
    """Yield (size, block canon) for each proper nonempty tight row set."""
    for r in range(1, n):
        for R in combinations(range(n), r):
            u = 0
            for k in R:
                u |= rows[k]
            cols = [j for j in range(n) if u >> j & 1]
            if len(cols) == r:
                block = [sum(((rows[k] >> c) & 1) << i for i, c in enumerate(cols)) for k in R]
                yield r, canon(block, r)


if __name__ == "__main__":
    nmax = int(sys.argv[1])
    data = {n: json.load(open(_data(f"dependency_matrices_n{n}.json"))) for n in range(2, nmax + 1)}
    realizable = {n: {canon(parse(k), n) for k in data[n]["counts"]} for n in data}
    realizable[1] = {(1,)}
    for n in range(2, nmax + 1):
        bad = [parse(m) for m in data[n]["hall_but_not_realizable"]]
        primitive, explained = [], 0
        for rows in bad:
            if any(c not in realizable[r] for r, c in proper_tight_blocks(rows, n)):
                explained += 1
            else:
                primitive.append(rows)
        # converse check: every Hall matrix whose proper tight blocks are all realizable and is not primitive
        print(f"n={n}: {len(bad)} Hall-but-non-realizable classes; {explained} explained by a smaller tight block; "
              f"primitive: {[[bin(a)[2:].zfill(n) for a in p] for p in primitive]}")
