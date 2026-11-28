import sys, time
from math import factorial
rows=[1,1,1,1,14]
import gpu_split as gs
for j in (1,2,3):
    t=time.time(); print("gpu j",j, gs.M_gpu(5,rows,j,verbose=False), "expected 4*16! =",4*factorial(16), f"{time.time()-t:.0f}s", flush=True)
