"""CPU (numba, split_engine.M_split2) recomputation of the diagonal class E = {(k,k)} that was computed on GPU."""
import time, json
import split_engine as se
t=time.time(); M=se.M_split2(5,[1,2,4,8,16],0,verbose=True)
res=json.load(open("results5.json"))
print("DIAG_CPU M",M,"gpu",res["1,2,4,8,16"]["M"],"match",str(M)==res["1,2,4,8,16"]["M"],f"{time.time()-t:.0f}s",flush=True)
