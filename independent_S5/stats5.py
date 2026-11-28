import pickle, math
from collections import Counter
n=5
cl=pickle.load(open("classes5.pkl","rb"))
pc=lambda x: bin(x).count('1')
def cost(rows,j):
    S=[A for A in rows if A>>j&1]; T=[A for A in rows if not A>>j&1]
    # rough #g: product of balanced counts on X' (2^{n-1-(|A|-1)} points)
    g=1
    for A in S:
        m=1<<(n-1-(pc(A)-1)); g*=math.comb(m,m//2)
    t=1
    for A in T: t*=2**(1<<(n-1-pc(A)))
    return g,t
hist=Counter(); hard=[]
for rows,(mult,sign) in cl.items():
    best=min((cost(rows,j)[0]*cost(rows,j)[1],j) for j in range(n))
    hist[(len(rows),tuple(sorted(pc(A) for A in rows)))]+=1
    hard.append((best[0],rows,best[1]))
hard.sort(reverse=True)
for h in hard[:30]: print("%.2e"%h[0],[bin(A)[2:].zfill(5) for A in h[1]],"j=",h[2])
print(sum(1 for h in hard if h[0]>1e10), sum(1 for h in hard if h[0]>1e8))
