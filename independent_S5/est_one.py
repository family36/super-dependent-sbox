import sys, time, numpy as np
import split_engine as se
n=5; j=int(sys.argv[1]); rows=[int(a,2) for a in sys.argv[2:]]
m=n-1; N=16
S=[A for A in rows if A>>j&1]; T=[A for A in rows if not A>>j&1]
Sp=[se.restrict_mask(A,j,n) for A in S]; Tp=[se.restrict_mask(A,j,n) for A in T]
s=len(S); nT=len(T); r=len(rows)
gs=se.enum_g(m,Sp); orbs=se.g_orbits(m,gs) if s else [((),1)]
print("#g",len(gs),"orbits",len(orbs))
u=1<<(n-r); bbits=n-r+1
tls=sorted([se.funcs_on(m,A,False) for A in Tp],key=len)
L=max(len(x) for x in tls); tl=np.zeros((nT,L),dtype=np.int64)
for i,x in enumerate(tls): tl[i,:len(x)]=x
tlen=np.array([len(x) for x in tls]); caps=np.array([u<<(nT-d) for d in range(nT+1)])
import random; random.seed(0)
for g,sz in random.sample(orbs,min(3,len(orbs))):
    init=np.zeros(1<<s,dtype=np.int64)
    for x in range(N):
        v=sum(((f>>x)&1)<<k for k,f in enumerate(g)); init[v]|=1<<x
    t=time.time(); buf,c=se.t_leaves(init,s,tl,tlen,nT,caps,bbits,np.empty(1<<16,dtype=np.int64)); 
    print("orbit size",sz,"leaves",c,"distinct",len(np.unique(buf[:c])),"time",time.time()-t)
