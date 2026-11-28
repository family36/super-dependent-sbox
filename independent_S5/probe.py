import numpy as np, numba as nb, itertools, sys, time
from math import comb

def inv_funcs(n, A):
    """balanced f on F_2^n (as 2^n-bit int mask), invariant under e_j for j in A, f(0)=0"""
    N=1<<n
    W=[x for x in range(N) if x & ~A ==0]  # coset of span e_A containing 0
    reps=[x for x in range(N) if x & A ==0]
    m=len(reps); out=[]
    for bits in range(1<<m):
        if bits&1: continue
        if bin(bits).count('1')!=m//2: continue
        mask=0
        for i,r in enumerate(reps):
            if bits>>i&1:
                for w in W: mask|=1<<(r|w)
        out.append(mask)
    return np.array(out,dtype=np.int64)

@nb.njit(cache=True)
def popc(x):
    c=0
    while x:
        x&=x-1; c+=1
    return c

@nb.njit(cache=True)
def dfs_counts(lists, lens, r, n, cnt):
    # lists: r x L array; count prefixes at each depth
    N=1<<n
    full=(1<<N)-1
    fib=np.zeros((r+1, 1<<r),dtype=np.int64)
    fib[0,0]=full
    idx=np.zeros(r+1,dtype=np.int64)
    d=0; idx[0]=0
    while d>=0:
        if idx[d]>=lens[d]:
            d-=1
            if d>=0: idx[d]+=1
            continue
        f=lists[d,idx[d]]
        nf=1<<d; s=N>>d; ok=True
        for i in range(nf):
            if popc(fib[d,i]&f)!=s//2:
                ok=False;break
        if ok:
            cnt[d]+=1
            for i in range(nf):
                fib[d+1,2*i]=fib[d,i]&f
                fib[d+1,2*i+1]=fib[d,i]&~f
            if d+1<r:
                d+=1; idx[d]=0; continue
        idx[d]+=1
    return cnt

def probe(n, As, maxdepth=None):
    Ls=[inv_funcs(n,A) for A in As]
    L=max(len(x) for x in Ls)
    arr=np.zeros((len(As),L),dtype=np.int64)
    for i,x in enumerate(Ls): arr[i,:len(x)]=x
    lens=np.array([len(x) for x in Ls])
    cnt=np.zeros(len(As),dtype=np.int64)
    t=time.time(); dfs_counts(arr,lens,len(As),n,cnt); 
    return cnt, time.time()-t

if __name__=="__main__":
    n=int(sys.argv[1]); As=[int(a) for a in sys.argv[2:]]
    print(probe(n,As))
