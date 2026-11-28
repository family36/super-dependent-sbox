"""n = 6 cross-checks: (1) every alternative row labelling (different DP row / multiset group) with cost <= limit;
(2) naive triple enumeration for classes with few invariant functions; (3) Hall-violating classes are 0."""
import json, itertools, time, ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
from classes3 import classes
from engine import N_class, groups_of, cost_of
from brute import N_brute, rep_J
n = 6
res = json.load(open("results6.json"))
cl = classes(n)
def hall(cnt):
    for R in range(1, 8):
        if sum(cnt[T] for T in range(8) if (T & R) == R) > n - bin(R).count('1'): return False
    return True
nalt = 0; nbr = 0; nh = 0; t0 = time.time()
for cnt in cl:
    v = int(res[",".join(map(str, cnt))]['N'])
    if not hall(cnt):
        assert v == 0, cnt; nh += 1
    used = res[",".join(map(str, cnt))]['perm']
    for p in itertools.permutations(range(3)):
        if list(p) == used or cost_of(groups_of(cnt, p)) > 3e9: continue
        if groups_of(cnt, p) == groups_of(cnt, tuple(used)): continue
        w = N_class(cnt, n, perm=p); nalt += 1
        assert w == v, (cnt, p, v, w)
    J = rep_J(cnt)
    lm = sum(2 ** (n - bin(x).count('1')) for x in J)
    if lm <= 36:
        b = N_brute(cnt, n); nbr += 1
        assert b == v, (cnt, v, b)
print("alt labellings checked", nalt, "brute-checked classes", nbr, "hall-zero", nh, "time", time.time() - t0)
