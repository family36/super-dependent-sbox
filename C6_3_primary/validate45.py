"""Validate engines on n = 4, 5 against independent/results{n}.json and C^n(3)."""
import json, sys, time
from itertools import permutations
from patterns import orbits
from r1dp import M_R1
from blockcount import M_pattern

def ref_key(J, n, ref):
    for perm in permutations(range(n)):
        ms = []
        for x in J:
            y = 0
            for b in range(n):
                if x >> b & 1:
                    y |= 1 << perm[b]
            ms.append(y)
        k = ",".join(map(str, sorted(ms)))
        if k in ref:
            return k
    return None

for n in map(int, sys.argv[1:]):
    ref = json.load(open(f"../../independent/results{n}.json"))
    C = 0
    nb = nr = 0
    t0 = time.time()
    for cc, cnt, sign, J, zero in orbits(n):
        k = ref_key(J, n, ref)
        Mref = int(ref[k]["M"]) if k else 0
        if zero:
            assert Mref == 0
            continue
        sizes = [bin(x).count("1") for x in J]
        Mb = M_pattern(n, J) if sum(2 ** (bin(J[0] | J[1] | J[2]).count("1") - s) for s in sizes) <= 26 else None
        Mr = [M_R1(n, J, r) for r in range(3) if sizes[r] >= 2]
        vals = set(([Mb] if Mb is not None else []) + Mr)
        assert vals == {Mref}, (n, cc, J, Mb, Mr, Mref)
        nb += Mb is not None
        nr += len(Mr)
        C += cnt * sign * Mref
    print(f"n={n}: all orbits agree with reference (block checks {nb}, R1 checks {nr}); C^{n}(3) = {C}  ({time.time()-t0:.1f}s)")
