import pickle, json
from split_engine import M_split2
from ie_simple import M_simple
bad=cnt=0
for n in (3,4):
    cl=pickle.load(open(f"classes{n}.pkl","rb"))
    for rows in cl:
        a=M_simple(n,list(rows))
        for j in range(n):
            b=M_split2(n,list(rows),j,CH=7); cnt+=1
            if a!=b: bad+=1; print("MISMATCH",n,rows,j,a,b)
# n=5: compare with already computed (split_engine.M_split) results for a sample
res=json.load(open("results5.json")); k=0
for key,v in res.items():
    if v.get("method","split")!="split" or v["j"] is None or v["time"]>0.5 or not key: continue
    rows=[int(a) for a in key.split(",")]
    b=M_split2(5,rows,v["j"],CH=1000); cnt+=1; k+=1
    if b!=int(v["M"]): bad+=1; print("MISMATCH5",key,b,v["M"])
    if k>=200: break
print("checked",cnt,"bad",bad)
