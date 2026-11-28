"""compute N for all classes at n (default 6); results{n}.json (cnt -> N), resumable."""
import sys, json, time, os, ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL
from classes3 import classes
from engine import N_class, best_groups, groups_of
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
maxcost = float(sys.argv[2]) if len(sys.argv) > 2 else 1e30
fn = f"results{n}.json"
res = json.load(open(fn)) if os.path.exists(fn) else {}
cl = classes(n)
order = sorted(cl, key=lambda c: best_groups(c)[0])
for cnt in order:
    key = ",".join(map(str, cnt))
    if key in res: continue
    cost, p = best_groups(cnt)
    if cost > maxcost: continue
    t0 = time.time()
    v = N_class(cnt, n)
    dt = time.time() - t0
    m, s = cl[cnt]
    res[key] = dict(N=str(v), mult=m, sign=s, time=dt, perm=list(p), groups=groups_of(cnt, p), cost=cost)
    json.dump(res, open(fn, "w"), indent=0)
    print(key, groups_of(cnt, p), "cost %.2e" % cost, "time %.1f" % dt, "N", v, flush=True)
print("done", len(res), "of", len(cl))
if len(res) == len(cl):
    C = sum(int(r['N']) * r['mult'] * r['sign'] for r in res.values())
    print(f"C^{n}(3) =", C)
