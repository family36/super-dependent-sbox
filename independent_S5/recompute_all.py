"""Recompute every n=5 class with a second code path and compare with results5.json.
 - r=5 classes: GPU engine (gpu_split.M_gpu) with the column j (nT in {3,4}) that has the fewest g's.
 - other classes: freecol_engine if >=2 free columns, else split_engine.M_split2 (chunked tables) with
   a column j different from the stored one when that is cheap, otherwise the same j.
Writes recheck5.json {key: {"old":..., "new":..., "how":...}}."""
import json, pickle, time, os, sys
from math import comb
import split_engine as se
from freecol_engine import M_free
import gpu_split as gs

pc = lambda x: bin(x).count('1')
n = 5
res = json.load(open("results5.json"))
out = json.load(open("recheck5.json")) if os.path.exists("recheck5.json") else {}


def gcount(rows, j):
    g = 1
    for A in rows:
        if A >> j & 1:
            p = 1 << (n - 1 - (pc(A) - 1)); g *= comb(p, p // 2)
    return g


def tprod(rows, j):
    t = 1
    for A in rows:
        if not A >> j & 1: t *= 2 ** (1 << (n - 1 - pc(A)))
    return t


t0 = time.time(); bad = 0; done = 0
for key, v in res.items():
    if key in out or not key:
        continue
    rows = [int(a) for a in key.split(",")]
    r = len(rows)
    old = int(v["M"])
    how = None
    if r == 5:
        js = [j for j in range(n) if 1 <= sum(1 for A in rows if A >> j & 1) <= 2 and gcount(rows, j) <= 40000]
        if js:
            j = min(js, key=lambda j: gcount(rows, j))
            new = gs.M_gpu(n, rows, j, verbose=False); how = f"gpu j={j}"
    if how is None:
        used = 0
        for A in rows: used |= A
        if v.get("method") == "free" or n - pc(used) < 2:
            cands = [j for j in range(n) if any(A >> j & 1 for A in rows) and gcount(rows, j) <= 2e5
                     and tprod(rows, j) <= 5e9 and j != v.get("j")]
            if not cands:
                cands = [v["j"]] if v.get("j") is not None else []
            if cands:
                j = min(cands, key=lambda j: max(1, gcount(rows, j) / 16) * tprod(rows, j))
                new = se.M_split2(n, rows, j); how = f"split2 j={j}"
        if how is None:
            new = M_free(n, rows); how = "free"
    out[key] = {"old": str(old), "new": str(new), "how": how}
    done += 1
    if new != old:
        bad += 1
        print("MISMATCH", key, "old", old, "new", new, how, flush=True)
    if done % 100 == 0:
        print(done, "done", f"{time.time()-t0:.0f}s", flush=True)
        json.dump(out, open("recheck5.json", "w"))
json.dump(out, open("recheck5.json", "w"))
print("finished; rechecked", len(out), "mismatches this run", bad, flush=True)
