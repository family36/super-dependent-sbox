"""n=5 cross-checks of M(E): (a) plain DFS over all rows (ie_simple.M_simple) for cheap classes,
(b) split engine with a different column j than the production run."""
import json, random, sys, time
from math import comb
from ie_simple import M_simple
from split_engine import M_split
from run_ie import choose_j
n=5; pc=lambda x:bin(x).count('1')
res=json.load(open("results5.json"))
keys=list(res); random.seed(int(sys.argv[1]) if len(sys.argv)>1 else 0); random.shuffle(keys)
na=nb=0; bad=0
for key in keys:
    rows=[int(a) for a in key.split(",")] if key else []
    if not rows: continue
    M=int(res[key]["M"]); j0=res[key]["j"]
    # (a) plain DFS if cheap: product of balanced counts of the r-1 most constrained rows
    srt=sorted(rows,key=lambda A:-pc(A)); c=1
    for A in srt[:-1]:
        p=1<<(n-pc(A)); c*=comb(p,p//2)//2
    if c<3e6 and na<300:
        a=M_simple(n,rows); na+=1
        if a!=M: bad+=1; print("MISMATCH simple",key,a,M)
    # (b) other j with acceptable cost
    if nb<300:
        for j in range(n):
            if j==j0: continue
            S=[A for A in rows if A>>j&1]; T=[A for A in rows if not A>>j&1]
            g=1
            for A in S:
                p=1<<(n-1-(pc(A)-1)); g*=comb(p,p//2)
            t=1
            for A in T: t*=2**(1<<(n-1-pc(A)))
            if g<2e5 and g*t<1e9:
                b=M_split(n,rows,j); nb+=1
                if b!=M: bad+=1; print("MISMATCH split",key,j,b,M)
                break
print("plain-DFS checks",na,"other-j checks",nb,"mismatches",bad)
