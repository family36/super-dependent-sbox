"""Brute-force checks for C^n(2) (n<=5) and for each N(J1,J2) class (n<=5).
Functions are bitmasks over 2^n inputs. Independent of c2_dp's formula."""
import sys, itertools
import numpy as np
from math import factorial
from c2_dp import N as N_dp

def invariant_funcs(n, J):
    """All f: F_2^n -> F_2 invariant under e_j for j in J, as python ints (bitmask)."""
    free = [j for j in range(n) if j not in J]
    out = []
    for bits in range(1 << (1 << len(free))):
        m = 0
        for x in range(1 << n):
            y = 0
            for t, j in enumerate(free):
                if x >> j & 1:
                    y |= 1 << t
            if bits >> y & 1:
                m |= 1 << x
        out.append(m)
    return out

def popc(v):
    return bin(v).count("1")

def balanced_pair(n, f, g):
    h = 1 << (n - 1); q = 1 << (n - 2)
    return popc(f) == h and popc(g) == h and popc(f & g) == q

def brute_C2(n):
    degs = set()
    for j in range(n):
        degs.update(invariant_funcs(n, [j]))
    h = 1 << (n - 1)
    D = np.array([f for f in degs if popc(f) == h], dtype=np.uint64)
    q = 1 << (n - 2)
    tot = 0
    for f in D:
        x = np.bitwise_and(D, f)
        # popcount on uint64
        cnt = np.zeros(len(D), dtype=np.int64)
        for s in range(0, 64, 8):
            cnt += POP8[((x >> np.uint64(s)) & np.uint64(255)).astype(np.int64)]
        tot += int(np.count_nonzero(cnt == q))
    return tot

POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)

def check_classes(n):
    bad = 0
    for i in range(n + 1):
        for a in range(n - i + 1):
            for b in range(n - i - a + 1):
                c = n - i - a - b
                if i + a == 0 or i + b == 0:
                    continue
                J1 = list(range(i)) + list(range(i, i + a))
                J2 = list(range(i)) + list(range(i + a, i + a + b))
                F1 = [f for f in invariant_funcs(n, J1) if popc(f) == 1 << (n - 1)]
                F2 = [g for g in invariant_funcs(n, J2) if popc(g) == 1 << (n - 1)]
                if len(F1) * len(F2) > 3e8:
                    print("skip", (i, a, b, c), len(F1), len(F2)); continue
                F2a = np.array(F2, dtype=np.uint64)
                cnt = 0
                q = 1 << (n - 2)
                for f in F1:
                    x = np.bitwise_and(F2a, np.uint64(f))
                    pc = np.zeros(len(F2a), dtype=np.int64)
                    for s in range(0, 64, 8):
                        pc += POP8[((x >> np.uint64(s)) & np.uint64(255)).astype(np.int64)]
                    cnt += int(np.count_nonzero(pc == q))
                d = N_dp(i, a, b, c)
                ok = cnt == d
                bad += not ok
                print(n, (i, a, b, c), cnt, d, "OK" if ok else "MISMATCH", flush=True)
    return bad

if __name__ == "__main__":
    for n in (2, 3, 4):
        print("brute C2", n, brute_C2(n), flush=True)
    for n in (3, 4, 5):
        print("bad classes n=%d:" % n, check_classes(n), flush=True)
