"""Assemble S(n) from per-class M values (results{n}.json) and class multiplicities/signs (classes{n}.pkl)."""
import json, pickle, sys
from math import factorial
n=int(sys.argv[1])
cl=pickle.load(open(f"classes{n}.pkl","rb")); res=json.load(open(f"results{n}.json"))
assert all(",".join(map(str,r)) in res for r in cl), "missing classes"
S=0
for rows,(mult,sign) in cl.items():
    r=len(rows); S+=sign*mult*int(res[",".join(map(str,rows))]["M"])*factorial(1<<(n-r))**(1<<r)
print(f"S({n}) =",S)
print("divisible by n!*2^n:", S%(factorial(n)*2**n)==0, " S/(2^n)! =", S/factorial(1<<n))
cand=262991443122826122033804556173127680
if n==5: print("candidate match:", S==cand, " diff =", S-cand)
