# Correctness of Algorithm A (computation of C^n(k) and S(n), 2 ≤ n ≤ 5)

Scope: the statements below are general, but the code is only claimed correct for 2 ≤ n ≤ 5 (bitmasks fit in 32/64 bits;
`degenerate_tri.prefixes` would overflow `np.uint64((1<<N)-1)` at n = 6, and `degenerate_balanced` needs n ≥ 2).

Draft for the appendix of the paper. Written by the generating side; to be verified by an independent skeptic.
Code referred to (in this repository: `code/`): `work/degenerate_tri.py` (`prefixes`, `tri_ab`), `work/degenerate_fast.py` (`degenerate_balanced`,
`group_H`, `images`, `orbit_reps`), `work/gpu_tri.py` (same quantities on the GPU).

## Notation
V = F_2^n, N = 2^n. A Boolean function f : V → F_2 is identified with its truth table, a bitmask with bit x equal to
f(x). f *ignores* x_j if f(x) = f(x + e_j) for all x; f is *degenerate* if it ignores some x_j; f is *balanced* if
|f^{-1}(1)| = N/2. A k-tuple G = (f_1, …, f_k) is *jointly balanced* if every v ∈ F_2^k has |G^{-1}(v)| = N/2^k.
𝒟 = set of degenerate balanced functions. C^n(k) = number of ordered k-tuples of elements of 𝒟 that are jointly
balanced (a jointly balanced tuple consists of balanced functions, so "degenerate functions" and "elements of 𝒟"
give the same count). C^n(0) = 1.

## Fact 1 (O'Connor's formula; L. O'Connor, EUROCRYPT '91, doi:10.1007/3-540-46416-6_31, Theorem 4.1)
  S(n) = Σ_{k=0}^{n} (−1)^k C(n,k) · C^n(k) · ((2^{n−k})!)^{2^k}.

*Proof.* (a) Extension count. Let G = (f_1, …, f_k) be jointly balanced. The permutations F of V whose first k
coordinates are G are exactly the maps obtained by choosing, for every v ∈ F_2^k, a bijection from the fibre
G^{-1}(v) (size 2^{n−k}) onto {y ∈ V : (y_1, …, y_k) = v} (size 2^{n−k}): such an F is injective on each fibre and
maps different fibres into disjoint sets, hence is a bijection, and conversely every permutation with first
coordinates G arises this way. So there are ((2^{n−k})!)^{2^k} of them. If G is not jointly balanced there are none,
because the first k coordinates of a permutation take every value of F_2^k exactly 2^{n−k} times.
(b) Let A_i be the set of permutations whose i-th coordinate is degenerate. S(n) = N! − |A_1 ∪ … ∪ A_n|, and by
inclusion–exclusion S(n) = Σ_{K ⊆ [n]} (−1)^{|K|} |∩_{i∈K} A_i|. Permuting output coordinates is a bijection on
permutations that maps ∩_{i∈K} A_i onto ∩_{i∈σ(K)} A_i, so |∩_{i∈K} A_i| depends only on |K| = k, and taking
K = {1, …, k}, by (a), |A_1 ∩ … ∩ A_k| = C^n(k) ((2^{n−k})!)^{2^k}. ∎

## Fact 2 (joint balance via XOR combinations)
G = (f_1, …, f_k) is jointly balanced iff for every nonzero u ∈ F_2^k the function u·G = ⊕_{i: u_i = 1} f_i is balanced.

*Proof.* Let c(v) = |G^{-1}(v)|. For u ∈ F_2^k, Σ_{x∈V} (−1)^{u·G(x)} = Σ_v c(v)(−1)^{u·v} =: ĉ(u), and u·G is balanced iff
this sum is 0. G is jointly balanced iff c is constant (= N/2^k). If c is constant then ĉ(u) = 0 for u ≠ 0. Conversely,
if ĉ(u) = 0 for all u ≠ 0, Fourier inversion c(v) = 2^{−k} Σ_u ĉ(u)(−1)^{u·v} = 2^{−k} ĉ(0) = N/2^k. ∎

Also, every prefix (f_1, …, f_j) of a jointly balanced tuple is jointly balanced (each fibre of the prefix is a disjoint union
of 2^{k−j} fibres of the full tuple).

Consequently, if (f_1, …, f_{k−1}) is jointly balanced, then (f_1, …, f_k) is jointly balanced iff f_k ⊕ s is balanced
for every s in the linear span ⟨f_1, …, f_{k−1}⟩ (all combinations with u_k = 1).

## Fact 3 (orbit reduction with weights)
Let H = {h_{π,c} : x ↦ P_π x ⊕ c} (π a permutation of the n coordinates, P_π e_j = e_{π(j)}, c ∈ V), |H| = 2^n n!, acting on functions by
(h·f)(h(x)) = f(x), i.e. h·f = f ∘ h^{-1}. Then:
(i) h·f is balanced iff f is; h·f ignores x_{π(j)} iff f ignores x_j; so H preserves 𝒟. Complementing (f ↦ f ⊕ 1)
preserves balance and degeneracy.
(ii) For a tuple G, (h·f_1, …, h·f_k) = G ∘ h^{-1} has the same fibre sizes as G, and complementing coordinate i
composes G with the translation v ↦ v ⊕ e_i of F_2^k, which permutes fibres. So the group 𝒢_k = H × (Z_2)^k
(h acting on all coordinates, the i-th Z_2 complementing coordinate i) acts on the set T_k of degenerate jointly
balanced k-tuples.

*Level 1.* Let Γ = H × Z_2 act on 𝒟 (h and complement). For f_1 ∈ 𝒟 let N_k(f_1) = #{G ∈ T_k : first coordinate = f_1}.
For γ = (h, ε) ∈ Γ, the map (f_1, f_2, …, f_k) ↦ (h·f_1 ⊕ ε, h·f_2, …, h·f_k) is a bijection (it is an element of 𝒢_k)
from tuples with first coordinate f_1 onto tuples with first coordinate γ·f_1. Hence N_k is constant on Γ-orbits and
  C^n(k) = Σ_{f_1 ∈ 𝒟} N_k(f_1) = Σ_{a ∈ R_1} |Γ a| · N_k(a),
where R_1 is a set of representatives of the Γ-orbits on 𝒟.

*Level 2.* Fix a ∈ R_1. By the prefix remark after Fact 2, every tuple in T_k with first coordinate a has a second coordinate
in L_2(a) = {f ∈ 𝒟 : (a, f) jointly balanced}, so N_k(a) = Σ_{f_2 ∈ L_2(a)} N_k(a, f_2). Let
K_a = {(h, ε_1, ε_2) ∈ H × Z_2 × Z_2 : h·a ⊕ ε_1 = a}, acting on L_2(a) by f ↦ h·f ⊕ ε_2.
(For each h with h·a ∈ {a, a ⊕ 1} there is exactly one ε_1, since a ≠ a ⊕ 1.) The element (h, ε_1, ε_2, 0, …, 0) of 𝒢_k maps
tuples with prefix (a, f_2) bijectively onto tuples with prefix (a, h·f_2 ⊕ ε_2). Hence N_k(a, f_2) := #{G ∈ T_k : prefix
(a, f_2)} is constant on K_a-orbits and
  N_k(a) = Σ_{b ∈ R_2(a)} |K_a b| · N_k(a, b),
R_2(a) a set of representatives of the K_a-orbits on L_2(a). The weight used is w(a, b) = |Γ a| · |K_a b|.

*Implementation check.* `orbit_reps(items, images)` scans items, and for an unseen f forms the set {f} ∪ images(f),
where `images` returns h·f and its complement for all group elements given; it records (f, size of that set) and marks
the whole set as seen. For Level 1 the group elements are all of H, so the set is exactly Γ f. For Level 2 the elements
are exactly those h with h·a ∈ {a, a ⊕ 1} (`Ka`), and the set {h·b, h·b ⊕ 1 : h ∈ Ka} is exactly K_a b. The code selects L_2(a) by popcount(f ∧ a) = N/4; since a and f
are both balanced, this is equivalent to all four fibres of (a, f) having size N/4, i.e. to (a, f) being jointly balanced. Because
orbits partition the set, every element is in exactly one recorded orbit. Sanity check performed: Σ_{a,b} w(a, b) =
C^n(2) (n = 5: 1277145000), equal to the value from the independent Walsh-sum formula.

## Fact 4 (triangle counting for k = 3, 4, 5)
Fix a jointly balanced prefix (a, b), S = ⟨a, b⟩ = {0, a, b, a ⊕ b}. By Fact 2 applied repeatedly:
- (a, b, f_3) is jointly balanced iff f_3 ⊕ s is balanced for all s ∈ S. Let L = {f ∈ 𝒟 : f ⊕ s balanced ∀ s ∈ S}.
- (a, b, f_3, f_4) is jointly balanced iff f_3, f_4 ∈ L and f_3 ⊕ f_4 ⊕ s is balanced ∀ s ∈ S ("edge").
- (a, b, f_3, f_4, f_5) is jointly balanced iff f_3, f_4, f_5 ∈ L, the three pairs are edges, and f_3 ⊕ f_4 ⊕ f_5 ⊕ s
  is balanced ∀ s ∈ S ("good triangle").
Every one of these conditions is unchanged if any f_i is replaced by f_i ⊕ 1 (a function is balanced iff its
complement is) and is symmetric in f_3, f_4, f_5. Also, if (f_3, f_4) is an edge then f_4 ∉ {f_3, f_3 ⊕ 1}, because
f_3 ⊕ f_4 must be balanced and hence not constant (n ≥ 1).

Let L' = {f ∈ L : f(0) = 0}. Exactly one of f, f ⊕ 1 lies in L', and L is closed under complement, so L is the disjoint
union of L' and its complements: |L| = 2|L'|. Let m = |L'|, e = number of unordered pairs {i, j} ⊆ L' that are edges,
t = number of unordered triples of L' that form a good triangle. Then
  N_3(a, b) = |L| = 2m,
  N_4(a, b) = #{ordered (f_3, f_4)} = 2^2 · 2! · e = 8e,
  N_5(a, b) = #{ordered (f_3, f_4, f_5)} = 2^3 · 3! · t = 48t,
because each ordered tuple corresponds to exactly one choice of (unordered set of representatives, order,
complement pattern), the representatives being distinct by the remark above.

*Implementation check.* `tri_ab` builds L' with the test (f & 1) == 0 and popcount(f ⊕ s) = N/2 for s ∈ {0(implicit:
f ∈ 𝒟 is balanced), a, b, a ⊕ b}; sets the (symmetric) adjacency bits adj[i][j] and adj[j][i] for i < j iff the four popcounts of f_i ⊕ f_j ⊕ s equal N/2;
counts, for every edge i < j, the k > j adjacent to both (adj[i][k] ∧ adj[j][k]), so every triangle is counted exactly once, with the four popcounts of f_i ⊕ f_j ⊕ f_k ⊕ s equal to N/2.
`run` then forms C^n(3) = Σ w·2m, C^n(4) = Σ w·8e, C^n(5) = Σ w·48t, C^n(1) = Σ_{a ∈ R_1} |Γ a| = |𝒟|,
C^n(2) = Σ w, and applies Fact 1.

## Fact 5 (the list 𝒟)
`degenerate_balanced(n)`: for each j and each set of 2^{n−2} points of F_2^{n−1} (coordinates other than j), the function
equal to 1 exactly at the points whose projection lies in the set. These are exactly the balanced functions ignoring
x_j (a function ignoring x_j is determined by its values on the 2^{n−1} projections, each taken twice, so balance means
exactly 2^{n−2} ones among the projections). The union over j, with duplicates removed (a Python set), is 𝒟.
Sanity check: |𝒟| = Σ_{m=1}^{n−1} (−1)^{m+1} C(n,m) C(2^{n−m}, 2^{n−m−1}) (= 63700 for n = 5); a function ignoring all n
variables is constant, hence not balanced, so the m = n term is 0.

## GPU version (`gpu_tri.py`)
The kernels compute the same (m, e, t) per prefix as `tri_ab`: `build_L` collects L' (order nondeterministic because of
atomicAdd; m, e, t do not depend on the order), `build_adj` sets symmetric adjacency bits and counts edges i < j, `count_tri`
counts k > j adjacent to both with the triple condition. Functions are uint32 (N = 32 suffices for n ≤ 5); the per-prefix
buffer has capacity 32768 ≥ |𝒟|/2 = 31850 and an overflow check; the kernels run in order on one stream. The CPU and GPU
versions give identical totals D_3, D_4, D_5 for n = 5 over all 122536 prefixes, and agree prefix by prefix on
randomly chosen prefixes (512 and 300 in two separate checks).

## Verification record
Checked by an independent skeptic (verification.md, 2026-11-28): all Facts correct; code matches the description; exhaustive
checks for n = 2, 3, 4 (every orbit, every prefix) and sampled checks for n = 5.
