import pickle, json, sys
from freecol_engine import M_free
from ie_simple import M_simple
bad=0; cnt=0
for n in (3,4):
    cl=pickle.load(open(f"classes{n}.pkl","rb"))
    for rows in cl:
        if not rows: continue
        used=0
        for A in rows: used|=A
        if used==(1<<n)-1: continue
        a=M_simple(n,list(rows)); b=M_free(n,list(rows)); cnt+=1
        if a!=b: bad+=1; print("MISMATCH",n,rows,a,b)
print("n<=4 checked",cnt,"bad",bad)
