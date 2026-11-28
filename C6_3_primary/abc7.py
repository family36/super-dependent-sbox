import time, json
from blockcount import M_pattern
from threebody import rho
from twobody import rho_d_exact
t = time.time()
M = M_pattern(7, [1, 2, 4])
r = rho(7, M)
rd = rho_d_exact(7)
res = dict(n=7, M_abc=str(M), rho_abc=float(r), u3_abc_over_q3=float(r - 3 * rd + 2), time_s=time.time() - t)
print(json.dumps(res))
json.dump(res, open("abc7_result.json", "w"), indent=1)
