"""Write the per-prefix table behind S(5): one line per (f1, f2) orbit representative.
Columns: f1 (hex truth table, bit x = f(x)), f2, weight, m, edges, tris.
D_1 = sum over f1-orbits (separately listed), D_2 = sum weight, D_3 = sum weight*2m,
D_4 = sum weight*8*edges, D_5 = sum weight*48*tris  (see degenerate_tri.py for the meaning).
"""
import gzip, hashlib, sys
import numpy as np, cupy as cp
sys.path.insert(0, ".")
import degenerate_tri as dtri, gpu_tri
from math import comb, factorial
funcs, D1, D2, A, B, Wt = dtri.prefixes(5)
fd = cp.asarray(funcs.astype(np.uint32))
res = np.zeros((len(A), 3), dtype=np.int64)
for s in range(0, len(A), 512):
    res[s:s+512] = gpu_tri.tri_batch(fd, A[s:s+512].astype(np.uint32), B[s:s+512].astype(np.uint32), 16)
D = [1, D1, sum(Wt), 0, 0, 0]
with gzip.open("certificate_n5.tsv.gz", "wt", encoding="utf-8") as f:
    f.write("# f1\tf2\tweight\tm\tedges\ttris\n")
    for a, b, w, (m, e, t) in zip(A.tolist(), B.tolist(), Wt, res.tolist()):
        f.write(f"{a:08x}\t{b:08x}\t{w}\t{m}\t{e}\t{t}\n")
        D[3] += w*2*m; D[4] += w*8*e; D[5] += w*48*t
S = sum((-1)**r*comb(5,r)*D[r]*factorial(1<<(5-r))**(1<<r) for r in range(6))
print("D =", D); print("S(5) =", S)
print("sha256", hashlib.sha256(open("certificate_n5.tsv.gz","rb").read()).hexdigest())
