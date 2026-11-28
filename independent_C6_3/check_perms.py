"""every row labelling (which row is the DP row, etc.) gives the same N, n = 4, 5"""
import itertools
from classes3 import classes
from engine import N_class, groups_of, cost_of
for n in [4, 5]:
    bad = 0; tested = 0
    for cnt in classes(n):
        vals = set()
        for p in itertools.permutations(range(3)):
            if cost_of(groups_of(cnt, p)) > 5e7: continue
            vals.add(N_class(cnt, n, perm=p)); tested += 1
        if len(vals) > 1: bad += 1; print("MISMATCH", cnt, vals)
    print(n, "tested", tested, "mismatches", bad)
