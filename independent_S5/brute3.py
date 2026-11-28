"""Brute force over all 8! permutations of F_2^3: S(3), and N(E) for every class of E (checks split engine)."""
import itertools, json, pickle
from collections import Counter
n=3; N=8
pat=Counter()
for P in itertools.permutations(range(N)):
    indep=0  # bit (k*n+j) set if f_k independent of x_j
    for k in range(n):
        for j in range(n):
            if all(((P[x]>>k)&1)==((P[x^(1<<j)]>>k)&1) for x in range(N)): indep|=1<<(k*n+j)
    pat[indep]+=1
print("S(3) brute =",pat[0])
res=json.load(open("results3.json"))
from math import factorial
ok=0
for key,v in res.items():
    rows=[int(a) for a in key.split(",")] if key else []
    E=0
    for k,A in enumerate(rows):
        for j in range(n):
            if A>>j&1: E|=1<<(k*n+j)
    NE=sum(c for p,c in pat.items() if p&E==E)
    r=len(rows); NE2=int(v["M"])*factorial(1<<(n-r))**(1<<r)
    assert NE==NE2,(key,NE,NE2); ok+=1
print("N(E) brute == engine for",ok,"classes")
