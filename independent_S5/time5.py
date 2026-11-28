import sys, time
from split_engine import M_split
rows=[int(a,2) for a in sys.argv[2:]]; j=int(sys.argv[1])
t=time.time(); M=M_split(5,rows,j,verbose=True); print("M=",M,"time",time.time()-t)
