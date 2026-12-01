# TT-SVD Error Identity and Bounds (derivation)

Companion to `SPEC.md §6.4–§6.5`. Two results are needed: an **identity** we can assert exactly, and a **bound** we can quote.

---

## 1. Setup

Tensor `𝓐 ∈ ℝ^{p_1×…×p_d}` (after tensorisation and interleaving), TT-SVD with truncation at each step. Let `r_k` be the chosen rank and

```
X_k ∈ ℝ^{(r_{k-1} p_k) × P_{k+1}},     P_{k+1} := ∏_{j>k} p_j
X_k = U_k Σ_k V_kᵀ                     (economy SVD)
E_k := U_k[:, r_k:] Σ_k[r_k:, r_k:] V_kᵀ[r_k:, :]        (discarded block)
ε_k² := ‖E_k‖_F² = Σ_{i>r_k} σ_{k,i}²
```

Left-canonical construction: `G_k = U_k[:, :r_k]` reshaped; residual `C_k = Σ_k[:r_k] V_kᵀ[:r_k]` reshaped.

## 2. Theorem (error identity)

> In exact arithmetic, `‖𝓐 - 𝓐̃‖_F² = Σ_{k=1}^{d-1} ε_k²`.

**Proof (induction on the isometry of the embedding map).**

Define the embedding `Φ_k : ℝ^{r_k × P_{k+1}} → ℝ^{p_1×…×p_d}`,

```
Φ_k(Y) := contract(G_1, …, G_k, Y)
```

Since each `G_j = U_j[:, :r_j]` has orthonormal columns (on the fusion tree: `Σ_{α_{j-1}, i_j} G_j[α_{j-1},i_j,α_j] G_j[α_{j-1},i_j,α'_j] = δ_{α_j α'_j}`), `Φ_k` preserves the Frobenius inner product: `⟨Φ_k(Y), Φ_k(Z)⟩ = ⟨Y, Z⟩`. Hence `‖Φ_k(Y)‖_F = ‖Y‖_F`.

**Base.** At `k = 1`, `𝓐 = Φ_0(X_1)` with `Φ_0 = identity` on the shape `(p_1, P_2)`. Truncation gives `X_1 = X_1^{ret} + E_1` with `⟨X_1^{ret}, E_1⟩ = 0` because `U_k[:, :r_k]` and `U_k[:, r_k:]` have orthogonal column spaces (SVD). So

```
‖𝓐 - Φ_1(C_1)‖² = ‖E_1‖² = ε_1².
```

**Step.** Suppose after step `k-1` the residual satisfies `𝓐 = Φ_{k-1}(C_{k-1}) + R_{k-1}` with `R_{k-1} ⊥ Φ_{k-1}(C_{k-1})` and `‖R_{k-1}‖² = Σ_{j<k} ε_j²`. At step `k`, `C_{k-1}` is reshaped to `X_k` and truncated: `X_k = X_k^{ret} + E_k` with orthogonality. Then

```
𝓐 = Φ_k(C_k) + Φ_{k-1}(E_k as residual shape) + R_{k-1}
```

and `Φ_{k-1}` is isometric, so `‖Φ_{k-1}(E_k)‖ = ‖E_k‖ = ε_k`. The three terms are mutually orthogonal: `Φ_k(C_k) ⊥ Φ_{k-1}(E_k)` (SVD orthogonality, preserved by the isometry), and both lie in the support of `Φ_{k-1}`, which is orthogonal to `R_{k-1}` by hypothesis. Hence

```
‖𝓐 - Φ_k(C_k)‖² = ‖R_{k-1}‖² + ε_k² = Σ_{j≤k} ε_j².
```

At `k = d-1`, `𝓐̃ = Φ_{d-1}(C_{d-1})` and the claim follows. ∎

**Consequence for engineering.** `ε_k` values reported by the implementation are not estimates: they must sum (in squares) to the measured total error. `AC-032` asserts `rel_error² ≤ Σ ε_k²/‖𝓐‖² + 1e-9`, which fails loudly if any step mis-accounts. It also means a bug in the residual update shows up as an accounting mismatch rather than as a mysterious quality drop.

## 3. Classical bound

Choose the per-step truncation tolerance

```
δ = ε · ‖𝓐‖_F / √(d-1)
```

and truncate so that every discarded block satisfies `‖E_k‖_F ≤ δ`. Then by §2,

```
‖𝓐 - 𝓐̃‖_F ≤ √( (d-1) · δ² ) = ε ‖𝓐‖_F.
```

This is the standard Oseledets (2011) bound. The `√(d-1)` factor is the price of controlling `d-1` independent truncations; a fixed total tolerance must be split across steps.

**Do not confuse this with a quality guarantee for the model.** Bounding weight error does not bound perplexity degradation; that is measured, not derived (`RQ-06`).

## 4. Energy policy

Define retained energy at step `k`:

```
η_k(r) = Σ_{i≤r} σ_{k,i}² / Σ_i σ_{k,i}²
```

The `energy` policy picks the smallest `r` with `η_k(r) ≥ η`. Because `ε_k² = (1 - η_k(r_k)) · ‖X_k‖_F²`, an energy target is equivalent to a **relative** per-step tolerance `‖E_k‖ ≤ √(1-η) ‖X_k‖`, which is *not* the same as a fixed `δ` (it adapts to the scale of each unfolding). Both policies are offered precisely because they differ; the report records which one produced the ranks.

## 5. Quasi-optimality (what TT-SVD does not guarantee)

Let `r_k^opt` be the smallest rank admitting a per-step tolerance `δ`. Then TT-SVD satisfies `r_k ≤ k · r_k^opt` (Oseledets 2011). Two consequences:

1. Ranks found by TT-SVD can exceed the minimal sufficient ranks by at most a factor of the site index.
2. For a **prescribed** rank vector `(r_1,…,r_{d-1})`, TT-SVD does **not** return the best TT approximation; the best-TT-rank problem is NP-hard in general (Hillar & Lim 2013). Reports must therefore say "achieved error", never "optimal error".

## 6. Degenerate cases

| Case | Behaviour | Rationale |
| :--- | :--- | :--- |
| `W = 0` | all cores zero, `r_k = 1`, no NaN | `U` of a zero matrix is arbitrary but finite; `ε_k = 0` |
| `rank(W) = 1` | all `r_k = 1` | The tensor is a single product vector |
| `NaN`/`Inf` present | typed `NumericalError` with mode index | Silent propagation would poison the whole model |
| `r_k` requested > `rank(X_k)` | clamped to `rank(X_k)` | Over-specified ranks are not an error, but are recorded |
| `M'·N'` exceeds memory | pre-flight refuses before allocation | `AC-013` |

## 7. References

- Oseledets (2011), Theorem 2.2 and Corollary 2.3 (bounds and quasi-optimality).
- Hillar & Lim (2013) (NP-hardness of best low-rank tensor approximation).
- Numerical confirmation: `tests/numerical/test_tt_svd_error_accounting.py`.
