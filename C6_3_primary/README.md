# work/statphys — computations from the statistical-physics memo (2026-11-27)

Everything here was produced by an AI agent (Claude) and has **not yet been independently checked by a separate
skeptic run**. The words "exact" and "derived" are used as defined below. Nothing else in the repository was changed.

| file | content |
|---|---|
| `twobody.py` → `twobody_results.json` | Task 1: exact ρ_s, ρ_d (n = 4..12, rationals), float values to n = 16 |
| `edgeworth.py` → `edgeworth_results.json` | exact (rational) asymptotic constants ρ_∞ and c in ρ = ρ_∞(1 + c/K + O(K⁻²)) |
| `threebody.py` → `threebody_results.json` | Task 2: exact ρ_aaa, ρ_aab (n ≤ 9), ρ_abc (n ≤ 6) |
| `abc7.py` → `abc7_result.json` | exact ρ_abc, n = 7 |
| `abc_float.py`, `abc_gpu.py` → `abc_gpu_n8.json` | ρ_abc for n = 8 (float64 on the GPU; checked against the exact values at n = 5, 6, 7) |
| `blockcount.py` | block factorization + exact coefficient extraction on an "alias-free torus", modulo primes + CRT |
| `r1dp.py` | "fix one row, DP the other two" engine (handles u = n patterns) |
| `patterns.py` | orbits of (J₁, J₂, J₃) under S_n × S₃ (Venn vectors) |
| `validate45.py` | checks both engines on every orbit at n = 4, 5 against `independent/results{4,5}.json` |
| `run6.py` → `run6_results.json`, `C6_3.txt`, `run6b.log` | Task 3b: exact C⁶(3) |
| `crosscheck6.py` → `crosscheck6.json/.log` | second-method check of orbits that run6 computed only once |
| `predict_c63.py`, `predict_check.py`, `predict_level2.py` → `predict_c63.json` | Task 3a: predictions |
| `bonferroni_S6.json` | Bonferroni bounds on S(6) with k ≤ 3 |

Notation: K = 2ⁿ, q = q_n = C(K/2, K/4)/C(K, K/2). For a pattern E, P(E) = M(E)/multinomial(K; K/2ᵏ × 2ᵏ)
with M(E) the number of jointly balanced k-tuples satisfying E; ρ = P/q^k.

## Task 1: ρ_s and ρ_d

**Method.** ρ_s: M = multinomial(K/2; K/8 × 4). ρ_d: the block is span(e_a, e_b), with N = K/4 positions. Per position the
two rows give α, β ∈ {−1, 0, 1} with weights 1:2:1, and the constraints are Σα = Σβ = Σαβ = 0. Split the positions by the
value of α. Then the β sums on the α = ±1 positions must both equal s, and the sum on the α = 0 positions must be −2s.
A weighted β sequence of length L with sum t can be chosen in C(2L, L+t) ways. This gives the closed sum

  M_d = Σ_{m even} C(N,m) 2^{N−m} C(m,m/2) Σ_s C(2(N−m), N−m−2s) · C(m, m/2+s)².

Validation: M_d(4) = 2584 and M_d(5) = 49785304 (classes "1,2"), and multinomial(16; 4⁴) = 63063000 (class "1,1" at n = 5) match the reference data.

| n | ρ_s | ρ_d − 1 | (1 − ρ_s/√2)·K | (ρ_d − 1)·K |
|---|---|---|---|---|
| 4 | 1.3507871720 | 3.850929e-1 | 0.7176 | 6.1615 |
| 5 | 1.3816339580 | 9.073572e-2 | 0.7372 | 2.9035 |
| 6 | 1.3977606772 | 2.459160e-2 | 0.7446 | 1.5739 |
| 7 | 1.4059543131 | 1.078970e-2 | 0.7475 | 1.3811 |
| 8 | 1.4100767894 | 5.122158e-3 | 0.7488 | 1.3113 |
| 9 | 1.4121435230 | 2.499444e-3 | 0.7494 | 1.2797 |
| 10 | 1.4131781464 | 1.235002e-3 | 0.7497 | 1.2646 |
| 11 | 1.4136957574 | 6.139007e-4 | 0.7499 | 1.2573 |
| 12 | 1.4139546359 | 3.060599e-4 | 0.7499 | 1.2536 |
| 16 (float) | 1.4141973780 | 1.90769e-5 | 0.749998 | 1.250225 |

The exact rationals are in `twobody_results.json`. All of the memo's numbers (ρ_s for n = 4..8, ρ_d − 1 for n = 4..7) are **confirmed**.

**Derived constants.**
- c' = 3/4, from Stirling. ρ_s = K!·((K/4)!)⁸ / (((K/8)!)⁴·((K/2)!)⁵). The entropy terms cancel. The ½log(2πm) terms give
  √2. The 1/(12m) terms give (1 − 10 + 32 − 32)/(12K) = −3/(4K). So **ρ_s = √2·(1 − 3/(4K) + O(K⁻²))**.
- c = 5/4, from the lattice Edgeworth expansion (`edgeworth.py`). We derived the exact identity
  ρ = [P(S^Y_N = 0)/Π_i P(S^{Y_i}_N = 0)] / [P(S^F_K = 0)/P(S^{F_1}_K = 0)^k].
  Here Y is the per-block vector of the 2ᵏ − 1 Walsh sums, Y_i its single-row parts, and F the walk of K free points.
  Each factor is the local probability at 0 of a lattice walk:
  det(Λ)(2πN)^{−d/2}det Σ^{−1/2}(1 + A/N + …), with
  A = κ₄·σσ/8 − (κ₃κ₃σσσ)/12 − (κ₃σ)σ(κ₃σ)/8.
  Everything is rational, and the lattice determinants are computed by Hermite reduction. Results: ρ_d = 1 + (5/4)/K + O(K⁻²),
  and for ρ_s, c = −3/4 again (consistent with Stirling). The float data agree: (ρ_d − 1)K − 5/4 ≈ 14.7/K.
- So the memo's "c ≈ 1.25, c' ≈ 0.75" is **confirmed and derived exactly**: c = 5/4, c' = 3/4. The Edgeworth step uses the
  standard lattice local expansion (Bhattacharya–Rao type); this was not proved separately here, but it matches the exact numbers.

## Task 2: three-body ρ

Methods:
- aaa: M = multinomial(K/2; K/16 × 8).
- aab: closed sum (`threebody.M_aab`). Rows 1 and 2 give a 4-bin histogram on 2N points, and row 3 gives G ∈ {−1,0,1}. The
  constraints force the histograms on the G = +1 and G = −1 positions to be equal.
- abc: block of 8 points with N = K/8 positions. M = [z^{(T,…,T)}] P(z)^N, where P has 459 distinct local histograms.
  **Coefficient extraction:** take L = T + 1 (T = K/8) and the 7 bin variables. Then
  M = L⁻⁷ Σ_{k∈Z_L⁷} ζ^{−TΣk} P(ζᵏ)^N exactly, because a monomial with h_i ≡ T (mod L) and h₀ ≥ 0 must have every h_i = T.
  The sum is evaluated modulo 31-bit primes p ≡ 1 (mod L) and combined by CRT. This gives exact values for n ≤ 7.
- n = 8 uses a closed form of the block polynomial: P(z) = Σ_{p,p'} [(GᵀG)_{pp'}]², where G = Σ_{y₂} A_{y₂} ⊗ A_{y₂} and
  (A_{y₂})_{y₁y₃} = z_{y₁+2y₂+4y₃}. It was evaluated in float64 on the GPU in 30 s, and matches the exact values at n = 5, 6, 7
  to about 1e-13.

Validation: n = 4: M = 40320 / 50688 / 37088, and n = 5: M = 81729648000 / 52386364800 / 30808330240 for the classes
"1,1,1" / "1,1,2" / "1,2,4". All equal the reference data. For n ≤ 6 the aab closed sum was also checked against the block engine.

U denotes the 3-body Ursell function divided by q³:
U_aaa = ρ_aaa − 3ρ_s + 2, U_aab = ρ_aab − ρ_s − 2ρ_d + 2, U_abc = ρ_abc − 3ρ_d + 2.

| n | ρ_aaa | ρ_aab | ρ_abc | U_aaa | U_aab | K·U_aab | U_abc | K²·U_abc |
|---|---|---|---|---|---|---|---|---|
| 4 | 3.066072 | 3.854491 | 2.820300 | 1.0137 | 1.7335 | 27.7 | 6.650e-1 | 170 |
| 5 | 3.483051 | 2.232536 | 1.312951 | 1.3381 | 0.66943 | 21.4 | 4.074e-2 | 41.7 |
| 6 | 3.729509 | 1.577485 | 1.072235 | 1.5362 | 0.13054 | 8.36 | −1.540e-3 | −6.31 |
| 7 | 3.861963 | 1.474584 | 1.031879 | 1.6441 | 0.047050 | 6.02 | −4.903e-4 | −8.03 |
| 8 | 3.930320 | 1.441449 | 1.015244 (float) | 1.7001 | 0.021128 | 5.41 | −1.227e-4 | −8.04 |
| 9 | 3.965000 | 1.427209 | — | 1.7286 | 0.010066 | 5.15 | — | — |

The exact M values are in `threebody_results.json` and `abc7_result.json`. ρ_abc(9) would take about 1 hour on the GPU and was not run.

**Derived asymptotics** (same Edgeworth machinery, exact rationals):
- ρ_aaa = 4(1 − 9/(2K) + …). This confirms the memo's ρ_same(3) → 4; exact n = 8 gives 3.9303.
- ρ_aab = √2(1 + 9/(2K) + …).
- ρ_abc = 1 + (15/4)/K + …

Consequences:
- U_abc: the 1/K terms cancel (15/4 − 3·5/4 = 0), so **U_abc = O(K⁻²) = O(4⁻ⁿ)**. The data give K²U_abc ≈ −8.0 at n = 7, 8.
- U_aab → (21√2/4 − 5/2)/K ≈ 4.925/K. The data give 6.02, 5.41, 5.15 for n = 7, 8, 9, approaching 4.925.
- U_aaa → 6 − 3√2 ≈ 1.757 does not decay, as expected when all three rows ignore the same variable.

Memo claims:
- ρ_aab → √2 and ρ_abc → 1: **confirmed** (derived, with the 1/K coefficients above).
- The n = 5 values 3.483 / 2.233 / 1.313: **confirmed**.
- "3-body Ursell is O(2⁻ⁿ)": **partly confirmed, partly sharpened.** For aab it is Θ(2⁻ⁿ). For abc it is actually O(4⁻ⁿ).
  For aaa it is Θ(1), but that is a same-variable effect.

## Task 3: C⁶(3)

### (b) Exact value

**C⁶(3) = 187770206225230020626622240** (≈ 1.877702062e26). This corresponds to p₃ = C⁶(3)·(8!)⁸/64! ≈ 1.03369e-26.

Method. C^n(3) = Σ_{J₁,J₂,J₃ ≠ ∅} Π(−1)^{|J_i|+1} M(J). M depends only on the Venn vector (how many variables lie in each
of the 8 regions), up to permuting the rows. For n = 6 that gives 280 nonzero orbits; zero orbits are removed by the Hall condition.
- Engine 1 (`blockcount`): block factorization over span(J₁∪J₂∪J₃), with the local histogram distribution enumerated and
  coefficients extracted on the torus as above. Used when the block has few configurations, which includes every pattern with
  all |J_i| = 1.
- Engine 2 (`r1dp`): fix a row r with |J_r| ≥ 2, so f_r depends on ≤ 4 variables and has ≤ 12870 balanced choices.
  Reduce f_r modulo translations and complement. The other two rows then factor over the cosets of span(J_s ∪ J_t),
  with f_r restricted to each coset as background. Count them with a hash-table DP over 8-bin histograms, exactly modulo
  8 primes, then CRT. This engine also handles every u = 6 pattern, i.e. those where the ignored variables cover all six.

Validation:
- Every one of the 39 (n = 4) and 117 (n = 5) orbits agrees with `independent/results{4,5}.json`, by engine 1 and by
  engine 2 for every admissible r.
- **C⁴(3) = 1687296 and C⁵(3) = 5088826059360 are reproduced.**
- At n = 6, 248 of the 280 orbits were computed by two methods that agree. Of the other 32:
  - aaa matches the closed multinomial, and aab matches the closed sum.
  - abc matches the float GPU closed form to ~13 digits.
  - 14 more were cross-checked by a second engine (`crosscheck6.log`; 16 checks counting aaa and aab). These include
    the three largest of the 32 (shares 5.3e-5, 1.6e-6 and 1.2e-6 of the total).
  - The remaining 15 orbits were computed only once, by engine 2 with r = 2. Together they make up less than 1.1e-6 of the
    total (the largest is 5.9e-7). Engine 2 in this form was validated on every n = 4, 5 orbit.
  - Separately, the 3a prediction agrees with the total to 1.7e-6.
- Runtime: about 10 minutes in total (8 numba threads, BelowNormal priority).
- Side remark: C⁶(3) ≡ 0 mod 16 and mod 3 and 5.

Corollary (Bonferroni): with k ≤ 3, T₃ ≤ S(6) ≤ T₂. These agree in the **first 25 of 90 digits** of S(6), up from 16 with k ≤ 2.
S(6)/64! = 0.9999999881930272…; T₂ and T₃ are in `bonferroni_S6.json`.

### (a) Prediction by the memo's method

p₃ = p₁³ + 3p₁u₂ + u₃, with p₁ and p₂ exact from C⁶(1) and C⁶(2). By multilinearity,
u₃ = Σ_J Π(−1)^{|J_i|+1} κ(A_{1J₁}, A_{2J₂}, A_{3J₃}).
- Single ignores only: u₃ ≈ q³(6U_aaa + 90U_aab + 120U_abc) = 7.3325e-28 (7.1% of p₃). This predicts
  **C⁶(3) ≈ 1.877792e26, relative error +4.8e-5**: 4 digits correct. The a-priori error estimate made before seeing the exact
  value was ~1e-5, from (|J| = 2 correction to u₃ ~ 3·C(6,2)·q₂/(6q) ≈ 1.6e-4) × (u₃/p₃ = 0.07). That was the right order but
  about 4× too small.
- Adding every term with |J_i| ≤ 2 (exact cumulants): **C⁶(3) ≈ 1.8776988202e26, relative error −1.7e-6**: 6 digits correct.
- The same method at smaller n, against the known exact values:

  | n | single ignores only | with \|J_i\| ≤ 2 |
  |---|---|---|
  | 5 | +2.5% | −0.41% |
  | 4 | +31% | −6% |

  This shows the expansion parameter q₂/q shrinking (n = 5: 5.4e-3, n = 6: 2.1e-5).

The memo's "the top 3–4 digits should match" is **confirmed** (4 digits with single ignores, 6 with |J| ≤ 2).

## Summary vs the memo

- Confirmed:
  - All quoted numbers for ρ_s, ρ_d, and the three-body ρ at n = 5.
  - c = 5/4 and c' = 3/4, now derived exactly rather than fitted.
  - ρ_aab → √2, ρ_abc → 1, ρ_same(3) → 4.
  - The C⁶(3) prediction to 3–4 digits.
  - Block factorization, as a method that works.
- Refined:
  - The abc 3-body Ursell function is O(4⁻ⁿ), not O(2⁻ⁿ), because the 1/K terms cancel exactly.
  - The aab one is ≈ 4.925·2⁻ⁿ.
- Not supported: the memo's view (sec. 5) that "the computational wall cannot be crossed" for C⁶(3).
  - The u = n terms are tractable by fixing a row with |J| ≥ 2, and C⁶(3) took about 10 min.
  - Whether the same works for C⁶(4..6) was not tested. With 4 or more rows, patterns where every |J_i| = 1 and
    u = n exist (e.g. the diagonal pattern), and engine 2 does not apply to them.
- Still open: the K⁻² coefficient of U_abc (data ≈ −8.0), and an analytic proof of the Edgeworth step.
