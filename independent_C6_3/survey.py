from classes3 import classes
import math
n=6
cl=classes(n)
rows=[]
for cnt,(m,s) in cl.items():
    z=cnt[7]; npr=n-z; D=cnt[0]
    deps=[sum(cnt[T] for T in range(7) if not T>>i&1 and T!=0) for i in range(3)]  # local deps (excluding D)
    loc=sum(deps) # log2 log2...
    lm=sum(2**d for d in deps)  # log2 #local maps
    rows.append((D,npr,lm,deps,cnt,m))
rows.sort()
from collections import Counter
print(Counter((r[0],r[1]) for r in rows))
for r in rows:
    if r[2]>=24: print(r)
