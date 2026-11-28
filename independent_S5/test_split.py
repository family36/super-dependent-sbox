import pickle, sys, random, time
from ie_simple import M_simple
from split_engine import M_split
n=int(sys.argv[1])
cl=pickle.load(open(f"classes{n}.pkl","rb"))
bad=0; cnt=0
items=list(cl.items()); random.seed(1); random.shuffle(items)
for rows,(mult,sign) in items[:int(sys.argv[2])]:
    a=M_simple(n,list(rows))
    for j in range(n):
        b=M_split(n,list(rows),j)
        cnt+=1
        if a!=b: bad+=1; print("MISMATCH",rows,j,a,b)
print("checked",cnt,"bad",bad)
