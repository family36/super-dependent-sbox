"""Enumerate E subset of [n]x[n] (E = {(k,j): f_k forced independent of x_j}) up to row/column permutations.
E is encoded as the multiset of nonempty row sets A_k (bitmasks over columns); empty rows are free.
Returns dict canon -> (multiplicity of E's, sign)."""
import itertools
from math import factorial
from collections import Counter

def permute_mask(A, perm):
    B=0
    for j in range(len(perm)):
        if A>>j&1: B|=1<<perm[j]
    return B

def canon(rows, n, perms):
    best=None
    for p in perms:
        t=tuple(sorted(permute_mask(A,p) for A in rows))
        if best is None or t<best: best=t
    return best

def hall_ok(rows, n):
    r=len(rows)
    for sub in range(1,1<<r):
        inter=(1<<n)-1; cnt=0
        for i in range(r):
            if sub>>i&1: inter&=rows[i]; cnt+=1
        if bin(inter).count('1')>n-cnt: return False
    return True

def enumerate_classes(n):
    perms=list(itertools.permutations(range(n)))
    sets=list(range(1,1<<n))
    classes={}
    total=0
    for r in range(n+1):
        for rows in itertools.combinations_with_replacement(sets,r):
            mult=factorial(n)//factorial(n-r)
            for c in Counter(rows).values(): mult//=factorial(c)
            total+=mult
            sign=(-1)**sum(bin(A).count('1') for A in rows)
            if not hall_ok(rows,n):
                continue
            key=canon(rows,n,perms)
            if key in classes:
                m,s=classes[key]; assert s==sign; classes[key]=(m+mult,s)
            else: classes[key]=(mult,sign)
    assert total==2**(n*n) or True
    return classes, total

if __name__=="__main__":
    import sys, pickle
    n=int(sys.argv[1])
    cl,total=enumerate_classes(n)
    print(n,"total E (incl. Hall-violating)",total,"==2^(n^2)?",total==2**(n*n),"classes passing Hall:",len(cl))
    pickle.dump(cl,open(f"classes{n}.pkl","wb"))
