# Super dependent S-boxes: the number of permutations of F₂ⁿ whose coordinates depend on all input bits

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24621884.svg)](https://doi.org/10.5281/zenodo.24621884)

**Cite as:** Keita Yamamoto, *Super dependent S-boxes: exact number of 5-bit permutations whose coordinates depend on
all input bits*, version 1.1, 2026. Zenodo, https://doi.org/10.5281/zenodo.24621884 (all versions; this version: https://doi.org/10.5281/zenodo.24654694)

## In plain words

**What is an S-box?** Block ciphers such as AES scramble data by repeating two simple steps many times. One of them
uses a small lookup table called an *S-box*: it takes a few bits (say 5) and replaces them by other bits according to
a fixed table. For example, the 4-bit S-box of the cipher PRESENT replaces 0 by C, 1 by 5, 2 by 6, and so on. Every
output value appears exactly once, so the table can be undone; mathematically it is a *permutation*.

**What does "super dependent" mean?** A good S-box should mix its input thoroughly. A basic requirement, studied since
the late 1970s, is that **every output bit changes for some change of every input bit**. If some output bit never
reacts to some input bit, that input's influence is partly lost, which weakens the mixing. An S-box in which every
output bit depends on every input bit is called *super dependent* (or *nondegenerate*).

**What was the open question?** How many n-bit S-boxes are super dependent? This number, S(n), was studied by
L. O'Connor in 1991, who wrote down a formula for it but described the numbers it needs as "a hard combinatorial
problem". The question was posed again as an open problem at the International Olympiad in Cryptography
NSUCRYPTO in 2022. Exact values were known only up to n = 4 bits.

**What is new here?** We computed the exact number for **5-bit S-boxes**:

> S(5) = 262,991,443,122,826,122,033,804,556,173,127,680

There are about 2.6 × 10³⁵ possible 5-bit S-boxes in total, far too many to check one by one, and 99.947% of them
(all but about 1 in 1,888) are super dependent. The count was obtained by reformulating the problem cleverly enough
that a graphics card finishes it in about a minute. We also determined the first 31 of the 90 digits of the 6-bit
number S(6), the first 35 of the 216 digits of S(7), and several related counts, and we checked which S-boxes of
well-known ciphers are super dependent (AES and PRESENT are; the 5-bit S-boxes of Keccak/SHA-3 and Ascon are not —
by design, since they trade this property for speed and compensate elsewhere).

**Why should anyone believe the number?** Every main number was computed twice, by two programs written
independently using different methods, and the results agree digit for digit. A certificate file lets anyone re-check
any part of the computation with a short, simple script.

---

A permutation F = (f₁, …, fₙ) of 𝔽₂ⁿ (an n-bit S-box) is **super dependent** (O'Connor: *nondegenerate*) if every
coordinate function fₖ essentially depends on every input variable xⱼ. Let **S(n)** be the number of such permutations.

This repository contains exact computations of S(5) and related quantities, two independent implementations of
every main number, a certificate for S(5), and scripts to reproduce or spot-check everything.

> **Status.** These results have not been peer reviewed. A manuscript describing them is included in
> [`paper/main.pdf`](paper/main.pdf). The computations and proofs were carried out with AI assistance (see
> [AI use](#ai-use)); every main number was confirmed by at least two independently written programs.

## Background
- L. O'Connor introduced the problem (*Enumerating Nondegenerate Permutations*, EUROCRYPT '91, LNCS 547, 368–377,
  doi:10.1007/3-540-46416-6_31), proved
  S(n) = Σₖ (−1)ᵏ C(n,k) Cⁿ(k) ((2ⁿ⁻ᵏ)!)^(2ᵏ),
  where **Cⁿ(k)** is the number of ordered k-tuples of degenerate Boolean functions that are jointly balanced, and
  showed S(n)/(2ⁿ)! → 1. In later papers (Cryptologia 17(1), 1993; Discrete Appl. Math. 73, 1997,
  doi:10.1016/0166-218X(95)00117-A) he wrote that finding an exact expression for the Cⁿ(i) "appears to be a hard
  combinatorial problem". (The 1991 paper refers to a 1991 University of Waterloo technical report for an exact but
  "cumbersome" expression of these coefficients; we could not obtain it.)
- I. A. Pankratova (Prikl. Diskr. Mat. Prilozh. 8, 2015, doi:10.17223/2226308X/8/14; Minsk 2016) determined for which k
  there are permutations of 𝔽₂ⁿ all of whose coordinates depend on exactly k variables (none for k = 2), and gave a
  construction of super dependent permutations.
- S(3) = 24576 was computed by exhaustive search (Karpova–Pankratova, Prikl. Diskr. Mat. Prilozh. 10, 2017,
  doi:10.17223/2226308X/10/15).
- The question was posed again as an open problem at the International Olympiad in Cryptography **NSUCRYPTO 2022**
  (Problem 5, "Super dependent S-box": *find the number for arbitrary n*). The solutions paper (arXiv:2310.05641,
  Sect. 4.15) reports S(4) = 19344102217728 and Monte Carlo estimates for n = 5. The problem is listed as unsolved at
  https://nsucrypto.nsu.ru/unsolved-problems/.

## Results

### S(n)
| n | S(n) | S(n)/(2ⁿ)! |
|---|---|---|
| 2 | 0 | 0 |
| 3 | 24576 | 0.6095 |
| 4 | 19344102217728 | 0.92455 |
| **5** | **262991443122826122033804556173127680** | **0.99947025** |
| 6 | 1268869306877335952292678653978… (first 31 of 90 digits) | 0.99999998819 |
| 7 | 38562048236258042028989352132525181… (first 35 of 216 digits) | 1 − 3.7×10⁻¹⁸ |

The S(6) bracket combines Bonferroni inequalities with a conditional bound on the probability that the fourth
coordinate is degenerate given that the first three are degenerate. The resulting 31-digit certificate uses the
exact C⁶(3) below, which two independent implementations confirmed. For S(7), the first two Bonferroni truncations certify the digits shown.

The manuscript also gives a second-order expansion for the probability of a degenerate permutation, with explicit
remainder bounds, and corrects the relative-error rate printed by O'Connor in 1993 and 1997.

### Cⁿ(k)
| n \ k | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 2 | 4 | 8 | | | |
| 3 | 12 | 120 | 768 | | |
| 4 | 252 | 31000 | 1687296 | 37804032 | |
| **5** | 63700 | 1277145000 | 5088826059360 | 3450892322434560 | 630999279088619520 |
| **6** | 3606290612 | 2786452083993019880 | 187770206225230020626622240 | | |
| **7** | 12828368973975893660 | 24627833865335104239904574155922651736 | | | |

### Further exact data
- **Number of degenerate coordinates.** Exact distribution of the number of degenerate coordinates of a random
  permutation for n ≤ 5 (`data/degenerate_count_distribution.txt`). At n = 5 degeneracies are positively correlated
  (about 14% more pairs than independence predicts).
- **Dependency matrices.** For n ≤ 5, the exact number of permutations with every prescribed dependency matrix
  (`data/dependency_matrices_n*.json`). Realizable matrices (up to row/column permutations): n = 2: 2 of 3 Hall
  matrices, n = 3: 11/15, n = 4: 120/149, n = 5: 2813/3237.
  **Original conjecture (now refuted)** (verified for all n ≤ 5): a 0/1 matrix is the dependency matrix of some permutation iff
  (H) every r rows depend on ≥ r variables in total and (L) the rows with one or two dependencies are linearly
  independent as vectors eₐ / eₐ + e_b over 𝔽₂. Necessity is elementary.

  **Correction (2026-11-29).** The conjecture is false at n = 6. Exactly 7 of the 164455 classes
  satisfying (H) and (L) at n = 6 are unrealizable.
  The Fano plane incidence matrix is unrealizable at n = 7. The conjecture holds for matrices
  of corank at most 1 (rank over 𝔽₂ at least n − 1), as proved in the forthcoming second paper,
  *Exact interaction graphs of bijective Boolean networks over F₂* (in preparation),
  which also presents the counterexamples, with hand proofs and certificates for the seven classes.
- **Output-basis-free version** S*(n) counts permutations for which every nonzero component
  v·F depends on all variables, a condition independent of the choice of output basis.
  Equivalently, for every input direction eⱼ, the differences F(x) + F(x + eⱼ) span 𝔽₂ⁿ
  as x varies, with the input directions eⱼ still distinguished.
  S*(2) = 0, S*(3) = 13440,
  S*(4) = 15602985861120 (two independent implementations). S*(5) = 262267822440298786727221756963061760
  (one implementation with internal consistency checks; **not yet independently confirmed**).
- **S-boxes used in practice** (`data/sbox_table.json`). Tables checked against the primary sources: PRESENT, GIFT,
  SKINNY-64 S4, SKINNY-128 S8, Midori Sb0/Sb1, Ascon, AES (`data/sboxes_primary_check.json`), and Kuznyechik,
  Camellia s1, SM4 (RFC / IETF texts), Keccak χ (from its defining formula). Not super dependent: Keccak χ, Ascon,
  Midori Sb0, SKINNY-64 S4, SKINNY-128 S8.

## Verification
| Quantity | Implementation A | Implementation B (written independently, without reading A) |
|---|---|---|
| S(5), every C⁵(k) | `code/degenerate_tri.py`, `code/gpu_tri.py`: inclusion–exclusion over sets of degenerate rows, orbit reduction of (f₁, f₂), XOR reformulation and bitset triangle counting | `independent_S5/`: inclusion–exclusion over sets of (row, variable) pairs, 3237 classes, meet-in-the-middle over one input variable. Each C⁵(k) is reassembled from its per-class data and agrees |
| C⁶(2), C⁷(2) | `code/d2_general.py` (Walsh-sum DP) | `independent_C2_Sstar/c2_dp.py` (different inner DP), brute force for n ≤ 4 |
| C⁶(3) | `C6_3_primary/` (block factorisation + row fixing) | `independent_C6_3/` (different inner counting; n = 3, 4, 5 checked class by class) |
| S*(n), n ≤ 4 | `code/component_nondegenerate.py`, `code/gpu_component.py` | `independent_C2_Sstar/sstar_enum.py` (enumeration of AGL(n,2)-normal forms) |

Correctness proof of Algorithm A (the facts the computation relies on): `docs/algorithm_A_correctness.md`.
Additional checks: S(2..4) reproduced; divisibility by n!·2ⁿ; O'Connor's upper bounds on Cⁿ(k); Monte Carlo;
the **certificate** `data/certificate_n5.tsv.gz` (SHA-256 `34cded5e7063123caf2f7f6ed0966c7559ddb01fd629e59cff4915bee4d7cdcd`):
one line per orbit representative (f₁, f₂) with weight and (m, edges, triangles); summing it gives S(5), and any line can
be re-counted by the definition-level script `code/spot_check.py` (pure Python).

## Reproducing
Python ≥ 3.10. Pure-Python checks need nothing else; full recomputation uses numba (CPU) or CuPy (NVIDIA GPU).
```
cd code
python brute.py                                  # S(1..3) by exhaustive search
python d2_general.py 2 3 4 5 6 7                 # C^n(1), C^n(2) without enumerating functions
python spot_check.py 5 1300 0                    # re-count 5 random certificate lines from the definition
python degenerate_count_distribution.py          # distribution of degenerate coordinates (checked by brute force for n<=3)
NUMBA_NUM_THREADS=8 python degenerate_tri.py 5   # S(5) on the CPU (~30 min with 16 threads)
python gpu_tri.py 5                              # S(5) on the GPU (~1 min on an RTX 5070 Ti)
python dependency_matrices.py 5 ../independent_S5  # exact counts for every dependency matrix (n=5: ~2 min, ~2 GB)
```
Summing the certificate (pure Python):
```python
import gzip; from math import comb, factorial
D=[1,63700,0,0,0,0]
for l in gzip.open("data/certificate_n5.tsv.gz","rt"):
    if l[0]=="#": continue
    a,b,w,m,e,t=l.split(); w,m,e,t=int(w),int(m),int(e),int(t)
    D[2]+=w; D[3]+=2*w*m; D[4]+=8*w*e; D[5]+=48*w*t
print(sum((-1)**r*comb(5,r)*D[r]*factorial(1<<(5-r))**(1<<r) for r in range(6)))
```
`code/verify_sboxes_primary.py` compares S-box tables with text extracted from the primary documents, which are not
redistributed here.

## AI use
Claude (Anthropic) models handled the original problem search, literature study, algorithms, code, independent
re-implementations and verification as separate agents (generation and verification in
separate contexts). The human author did not verify the computations or proofs line by line; correctness rests on the
agreement of independently written implementations and on the checks listed above.

Claude derived and separately reviewed the conditional bound. An isolated Codex (gpt-6.2-astra) review checked
the proof and recomputed the S(6) bracket. Codex (gpt-6.2-astra) produced the second-order result, and an
independent Claude skeptic verified it.

## License
Code: MIT License. Data, results and documentation: CC BY 4.0. Copyright (c) 2026 Keita Yamamoto. See `LICENSE`.

## Version 1.1, 2026-11-29

- Added the refutation note for the dependency-matrix conjecture.
- Described S* as independent of the output basis.
- Certified the first 31 digits of S(6).
- Added second-order asymptotics with explicit remainder bounds.
- Corrected O'Connor's printed relative-error rate.
