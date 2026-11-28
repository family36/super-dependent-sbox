"""n = 3, 4, 5: engine vs naive per class, and C^n(3)."""
import sys, json, itertools, time
sys.path.insert(0, '../independent')
from classes3 import classes
from engine import N_class
from brute import N_brute, rep_J, C3_direct

def canon_key(J, n):
    best = None
    for p in itertools.permutations(range(n)):
        t = tuple(sorted(sum(1 << p[j] for j in range(n) if A >> j & 1) for A in J))
        if best is None or t < best: best = t
    return ",".join(map(str, best))

KNOWN = {3: 768, 4: 1687296, 5: 5088826059360}
for n in [3, 4, 5]:
    cl = classes(n)
    ref = {}
    if n == 5:
        r5 = json.load(open('../independent/results5.json'))
        rc = json.load(open('../independent/recheck5.json'))
    tot = 0; nb_ = 0; nr = 0; t0 = time.time()
    for cnt, (m, s) in sorted(cl.items()):
        v = N_class(cnt, n)
        tot += s * m * v
        J = rep_J(cnt)
        lm = sum(2 ** (n - bin(x).count('1')) for x in J)
        if n <= 4 or lm <= 34:
            b = N_brute(cnt, n); nb_ += 1
            assert b == v, (n, cnt, v, b)
        if n == 5:
            k = canon_key(J, n)
            rv = int(rc[k]['new']) if k in rc else (int(r5[k]['M']) if k in r5 else 0)
            nr += 1
            assert rv == v, (n, cnt, v, rv)
    print(f"n={n}: classes={len(cl)} brute-checked={nb_} results5-checked={nr} C^n(3)={tot} known={KNOWN[n]} ok={tot==KNOWN[n]} time={time.time()-t0:.1f}s", flush=True)
for n in [3, 4]:
    print("direct (no IE):", n, C3_direct(n))
