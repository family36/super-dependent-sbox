"""Super-dependence of real S-boxes.

For each S-box (from sboxes.json = primary-ish sources, sboxes_secondary_unverified.json = SageMath only):
  - checks it is a permutation,
  - dependency matrix (row k = output bit k, column j = input bit j),
  - super-dependent?  (every coordinate depends on every input bit)
  - number of degenerate coordinates,
  - component version: every nonzero component v.F depends on every input bit?  (and how many v fail)
Bit numbering does not affect any of these answers (they are invariant under permuting input/output bits).
Keccak chi (5-bit) is built from the formula b_i = a_i xor ((not a_{i+1}) and a_{i+2}), indices mod 5.
"""
import json
import sys


def load(path, status):
    out = []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for name, d in data.items():
        if name.startswith("_"):
            continue
        n = d["n"]
        tab = d.get("table") or [int(x, 16) for x in d.get("table_hex", [])]
        if not tab and "chi" in name.lower():
            tab = []
            for x in range(1 << n):
                a = [(x >> i) & 1 for i in range(n)]
                b = [a[i] ^ ((1 - a[(i + 1) % n]) & a[(i + 2) % n]) for i in range(n)]
                tab.append(sum(b[i] << i for i in range(n)))
        out.append((name, n, tab, status, d.get("source", "")))
    return out


def analyse(n, tab):
    N = 1 << n
    assert len(tab) == N, "wrong length"
    perm = sorted(tab) == list(range(N))

    def depends(g, j):
        return any(g[x] != g[x ^ (1 << j)] for x in range(N))
    dep = []
    for k in range(n):
        g = [(tab[x] >> k) & 1 for x in range(N)]
        dep.append("".join("1" if depends(g, j) else "0" for j in reversed(range(n))))
    degenerate_coords = sum("0" in r for r in dep)
    bad_components = 0
    for v in range(1, N):
        g = [bin(tab[x] & v).count("1") & 1 for x in range(N)]
        if not all(depends(g, j) for j in range(n)):
            bad_components += 1
    return perm, dep, degenerate_coords, bad_components


if __name__ == "__main__":
    rows = load("sboxes.json", "primary") + load("sboxes_secondary_unverified.json", "secondary (Sage only)")
    print(f"{'S-box':28s} {'n':>2s} {'perm':>5s} {'super-dep':>9s} {'#deg coord':>10s} {'#deg comp':>9s}  source status")
    results = {}
    for name, n, tab, status, src in rows:
        perm, dep, dc, bc = analyse(n, tab)
        results[name] = {"n": n, "permutation": perm, "dependency_matrix_rows_msb_first": dep,
                         "super_dependent": dc == 0, "degenerate_coordinates": dc,
                         "degenerate_components": bc, "status": status, "source": src}
        print(f"{name:28s} {n:2d} {str(perm):>5s} {str(dc == 0):>9s} {dc:10d} {bc:9d}  {status}")
        if dc:
            print(f"{'':31s} dependency rows (output bit 0..n-1, input bits msb..lsb): {dep}")
    with open("sbox_table.json", "w") as f:
        json.dump(results, f, indent=1)
