"""n=6: brute-force N(J1,J2) for every class where both quotients have <=4 free variables
and |F1|*|F2| <= 3e8 (others skipped and reported)."""
import brute_c2 as B
import numpy as np
from c2_dp import N as N_dp
n = 6
bad = 0; done = 0; skipped = []
for i in range(n + 1):
    for a in range(n - i + 1):
        for b in range(n - i - a + 1):
            c = n - i - a - b
            if i + a == 0 or i + b == 0:
                continue
            if n - (i + a) > 4 or n - (i + b) > 4:
                skipped.append((i, a, b, c)); continue
            J1 = list(range(i + a)); J2 = list(range(i)) + list(range(i + a, i + a + b))
            F1 = [f for f in B.invariant_funcs(n, J1) if B.popc(f) == 32]
            F2 = np.array([g for g in B.invariant_funcs(n, J2) if B.popc(g) == 32], dtype=np.uint64)
            if len(F1) * len(F2) > 3e8:
                skipped.append((i, a, b, c)); continue
            cnt = 0
            for f in F1:
                x = np.bitwise_and(F2, np.uint64(f))
                pc = np.zeros(len(F2), dtype=np.int64)
                for s in range(0, 64, 8):
                    pc += B.POP8[((x >> np.uint64(s)) & np.uint64(255)).astype(np.int64)]
                cnt += int(np.count_nonzero(pc == 16))
            d = N_dp(i, a, b, c); done += 1; bad += cnt != d
            print((i, a, b, c), cnt, d, "OK" if cnt == d else "MISMATCH", flush=True)
print("n=6 checked", done, "bad", bad, "skipped", skipped)
