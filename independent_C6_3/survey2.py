from classes3 import classes
from math import comb, log10
import itertools
n=6
cl=classes(n)
def hall(cnt,n):
    J=[[T for T in range(8) if T>>i&1] for i in range(3)]
    for R in range(1,8):
        inter=sum(cnt[T] for T in range(8) if (T&R)==R)
        if inter>n-bin(R).count('1'): return False
    return True
def groups(cnt,perm):
    # perm: new row i <- old row perm[i]
    def c(T):  # T in new labels -> old mask
        return cnt[sum(1<<perm[i] for i in range(3) if T>>i&1)]
    D=c(0); A=c(4); B=c(2); C=c(1); s1=c(6); s2=c(5); s3=c(3)
    return D,A,B,C,s1,s2,s3
def cost(g):
    D,A,B,C,s1,s2,s3=g
    K=(2**s1+1)**(2**B)*(2**s2+1)**(2**C)
    comp=comb(2**A+K-1,K-1)
    dp=2**(B+C)*(2**s3+1)
    return comp, comp*dp
res=[]
for cnt,(m,s) in cl.items():
    if not hall(cnt,n): continue
    best=min((cost(groups(cnt,p)),p) for p in itertools.permutations(range(3)))
    res.append((best[0][1],best[0][0],cnt,groups(cnt,best[1]),m))
res.sort()
print(len(res))
for r in res[-40:]: print("%.2e %.2e"%(r[0],r[1]), r[2], r[3], r[4])
