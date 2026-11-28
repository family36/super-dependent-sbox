"""Check that Phi(g) is constant on the orbits used for reduction (diag class, n=5, j=0):
compute Phi for several random members of a few orbits (not just the representative)."""
import random, numpy as np
import split_engine as se
n=5; j=0; rows=[1,2,4,8,16]; m=4; N=16
S=[A for A in rows if A>>j&1]; T=[A for A in rows if not A>>j&1]
Sp=[se.restrict_mask(A,j,n) for A in S]; Tp=[se.restrict_mask(A,j,n) for A in T]
gs=se.enum_g(m,Sp); orbs=se.g_orbits(m,gs)
tls=sorted([se.funcs_on(m,A,False) for A in Tp],key=len)
tl=np.array(tls,dtype=np.int64); tlen=np.array([len(x) for x in tls]); nT=4; s=1; u=1; bbits=1
caps=np.array([u<<(nT-d) for d in range(nT+1)],dtype=np.int64); ukey=(1<<32)-1
def phi(g):
    init=np.zeros(2,dtype=np.int64)
    for x in range(N): init[(g[0]>>x)&1]|=1<<x
    uk,uc,mm,lv=se.t_table(init,s,tl,tlen,nT,caps,bbits,1<<22)
    return se.phi_from_table(uk,uc,mm,ukey)[0]
random.seed(5); full=(1<<N)-1
for rep,sz in random.sample(orbs,3):
    vals={phi(rep)}
    for _ in range(3):
        c=random.randrange(N); comp=random.randrange(2)
        g=(se.transl(rep[0],c,N)^(full if comp else 0),)
        vals.add(phi(g))
    print("orbit size",sz,"Phi values",vals)
