"""S(n) = sum_E (-1)^|E| N(E), N(E) = M(E) * ((2^{n-r})!)^(2^r); M by plain DFS (only for n<=4)."""
import sys, pickle
from math import factorial
import numpy as np
from probe import inv_funcs, dfs_counts

def M_simple(n, rows):
    r=len(rows)
    if r==0: return 1
    rows=sorted(rows, key=lambda A:-bin(A).count('1'))
    Ls=[inv_funcs(n,A) for A in rows]
    L=max(len(x) for x in Ls)
    arr=np.zeros((r,L),dtype=np.int64)
    for i,x in enumerate(Ls): arr[i,:len(x)]=x
    lens=np.array([len(x) for x in Ls],dtype=np.int64)
    cnt=np.zeros(r,dtype=np.int64)
    dfs_counts(arr,lens,r,n,cnt)
    return (1<<r)*int(cnt[r-1])

if __name__=="__main__":
    n=int(sys.argv[1])
    cl=pickle.load(open(f"classes{n}.pkl","rb"))
    S=0
    for rows,(mult,sign) in cl.items():
        r=len(rows)
        N=M_simple(n,list(rows))*factorial(1<<(n-r))**(1<<r)
        S+=sign*mult*N
    print("S(%d) ="%n,S)
