"""Second-method cross-check for the n=6 orbits that run6.py computed with only one method."""
import sys, json, time
sys.argv = ['x', '6', '--est']
src = open('run6.py').read().split('if only_est:')[0]
exec(src)
from threebody import M_aaa, M_aab
from fractions import Fraction
r = json.load(open('run6_results.json'))
out = {}
for e, cc, cnt, sign, J in todo:
    k = ','.join(map(str, cc))
    if len(r[k]['methods']) >= 2:
        continue
    M = int(r[k]['M'])
    t = time.time()
    if k == '5,0,0,0,0,0,0,1':
        alt, how = M_aaa(6), 'closed multinomial (aaa)'
    elif k == '4,0,0,1,1,0,0,0':
        alt, how = M_aab(6), 'closed sum (aab)'
    elif len(e) >= 2 and e[1][0] <= 2e10:
        c, m, rr = e[1]
        alt = M_pattern(6, J) if m == 'block' else M_R1(6, J, rr)
        how = m + ('' if rr is None else str(rr))
    else:
        continue
    out[k] = dict(agree=(alt == M), method=how, time=time.time() - t)
    print(k, out[k], flush=True)
    assert alt == M
json.dump(out, open('crosscheck6.json', 'w'), indent=1)
print('all cross-checks agree:', len(out))
