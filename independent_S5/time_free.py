import sys,time
from freecol_engine import M_free
rows=[int(a,2) for a in sys.argv[1:]]
t=time.time(); print(M_free(5,rows,verbose=True), time.time()-t)
