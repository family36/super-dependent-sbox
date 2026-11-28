"""Exact C^6(3) = sum over orbits of (J1,J2,J3) of count * sign * M(J).  Resumable: results in run6_results.json.

Method per orbit: block/torus engine when the block's local configurations are few (always the case when every
|J_i| = 1), otherwise the fix-one-row DP engine (r1dp) with the cheapest row; when both are cheap both are run
and compared.
"""
import json, os, sys, time
from math import comb
from patterns import orbits
from r1dp import M_R1
from blockcount import M_pattern

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
only_est = "--est" in sys.argv
OUT = f"run{n}_results.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def popc(x):
    return bin(x).count("1")


def est(J):
    sizes = [popc(x) for x in J]
    u = popc(J[0] | J[1] | J[2])
    lc = sum(2 ** (u - s) for s in sizes)
    opts = []
    if lc <= 22:
        opts.append((2.0 ** lc * 2 ** u + (0 if u >= n - 1 else 4.8e6 * min(2 ** lc, 3000) * 1.0), "block", None))
    for r in range(3):
        if sizes[r] < 2:
            continue
        m = n - sizes[r]
        reps = comb(2 ** m, 2 ** (m - 1)) / (2 ** (m + 1)) + 1
        S = [i for i in range(3) if i != r]
        up = popc(J[S[0]] | J[S[1]])
        P = 2 ** (n - up)
        loc = sum(2 ** (up - sizes[i]) for i in S)
        opts.append((reps * (P * min(2 ** loc, 2000) * 3000 + 2 ** loc * 2 ** up), "R1", r))
    return sorted(opts)


todo = []
for cc, cnt, sign, J, zero in orbits(n):
    if zero:
        continue
    todo.append((est(J), cc, cnt, sign, J))
todo.sort(key=lambda z: z[0][0][0])
if only_est:
    for e, cc, cnt, sign, J in todo[-15:]:
        print(f"{e[0][0]:.2e} {e[0][1]} {e[0][2]} venn={cc} sizes={[popc(x) for x in J]}")
    print("total est", sum(e[0][0] for e, *_ in todo))
    sys.exit()

C = 0
for e, cc, cnt, sign, J in todo:
    key = ",".join(map(str, cc))
    if key not in res:
        t = time.time()
        vals = {}
        for i_m, (cost, meth, r) in enumerate(e[:2]):
            if i_m == 1 and cost > 5e9:  # second (cross-check) method only if cheap
                break
            if meth == "block":
                vals["block"] = M_pattern(n, J)
            else:
                vals[f"R1_{r}"] = M_R1(n, J, r)
        assert len(set(vals.values())) == 1, (cc, vals)
        M = next(iter(vals.values()))
        res[key] = dict(J=J, cnt=cnt, sign=sign, M=str(M), methods=list(vals), time=time.time() - t)
        json.dump(res, open(OUT, "w"), indent=0)
        print(f"{key} sizes={[popc(x) for x in J]} M={M} {list(vals)} {time.time()-t:.1f}s", flush=True)
    C += cnt * sign * int(res[key]["M"])
print(f"C^{n}(3) = {C}")
json.dump(res, open(OUT, "w"), indent=0)
with open(f"C{n}_3.txt", "w") as f:
    f.write(str(C) + "\n")
