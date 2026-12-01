# Activation-Weighted Decomposition: Exact Result and Its Limits

Companion to `SPEC.md §6.8` and `ADR-004`. This document exists because the literature routinely blurs two very different claims.

---

## 1. Objective

For a linear layer `y = Wx`, with input second-moment matrix

```
H = E[xxᵀ] + λI ≻ 0,   H = LLᵀ (lower Cholesky),
```

the activation-weighted reconstruction objective is

```
J(Ŵ) = Tr[(W - Ŵ) H (W - Ŵ)ᵀ] = ‖(W - Ŵ)L‖_F² = ‖B - ŴL‖_F²,   B := WL.
```

## 2. Theorem (matrix-rank case: exact optimality)

> Let `S_r = {M ∈ ℝ^{M×N} : rank(M) ≤ r}`. Then
> `argmin_{Ŵ ∈ S_r} J(Ŵ) = B̂ L⁻¹`, where `B̂` is the rank-`r` truncated SVD of `B`.
> Moreover `min_{Ŵ∈S_r} J(Ŵ) = Σ_{i>r} σ_i(B)²`.

**Proof.**

*(i) Reduction.* `L` is invertible (H is positive definite). The map `φ: Ŵ ↦ ŴL` is a linear bijection of `ℝ^{M×N}`.

*(ii) Rank preservation.* `rank(ŴL) = rank(Ŵ)` for invertible `L`, since right multiplication by an invertible matrix does not change the row space dimension. Hence `φ(S_r) = S_r` **exactly**.

*(iii) Optimality.* Therefore

```
min_{Ŵ∈S_r} ‖B - ŴL‖_F² = min_{M∈S_r} ‖B - M‖_F²,
```

whose minimiser is the truncated SVD `B̂` (Eckart–Young–Mirsky), with value `Σ_{i>r} σ_i(B)²`. Setting `Ŵ* = B̂L⁻¹` is admissible (`rank = rank(B̂) ≤ r`) and attains the minimum. ∎

**Why this matters.** For matrix ranks, whitening is not a heuristic — it is the exact solution of a well-posed problem, and we may say so. The implementation must still use a triangular solve (not an inverse) for numerical stability: with `L` lower triangular,

```
Ŵ*ᵀ = solve_triangular(Lᵀ, B̂ᵀ, upper=True)
```

## 3. Theorem (tensor-rank case: no such guarantee)

> Let `T_r = {Ŵ : TT-rank(Ŵ) ≤ 𝐫}`. Then `φ(T_r) = {ŴL : Ŵ ∈ T_r} ⊄ {B : TT-rank(B) ≤ 𝐫}` in general, and
> `TT-SVD(tensorise(B)) · L⁻¹` is **not** guaranteed to minimise `J` over `T_r`.

**Argument.** TT rank is defined through matricisations of a fixed mode tree. Right multiplication by a dense invertible `L` mixes the columns across all `n_k` factors simultaneously; the matricisation ranks of `B = WL` therefore do not correspond to those of `Ŵ`. Concrete counterexample for `d=2`: with `p = m_1n_1`, `q = m_2n_2` and `r=1`, `T_1` is the set of rank-1 matrices in the `(p,q)` reshaping, while `{B L⁻¹ : B ∈ T_1}` is a different set entirely unless `L` is block-diagonal with respect to the `(p,q)` split. A generic `H` is not.

**Engineering consequence.** The whitened-TT-SVD pipeline is a projection heuristic. We implement it, measure it, and label it. `SPEC §6.8` forbids any user-facing claim of optimality, and `AC-056` requires reporting

```
weighted_error_regret := (J(Ŵ_tt) - J(Ŵ_matrix*)) / J(Ŵ_matrix*)
```

whenever the tensor path is used.

## 4. Where the heuristic can be repaired

| Approach | Exactness | Cost |
| :--- | :--- | :--- |
| `V-A` re-tensorise after unwhitening | Approximate; regret measured | One extra decomposition |
| `V-B` absorb `L⁻¹` into the adjacent layer | Exact for the fused pair | Requires graph support + manifest fusion record |
| ALS/DMRG on `J` directly over the TT manifold | Local optimum only (non-convex) | Sweeps, much slower; `RQ-01` |

`V-B` is attractive because `L⁻¹` acting on the layer *output* side is exactly a linear map that can be commuted into the next linear layer (e.g. `o_proj` or `down_proj`). It fails when the adjacent operation is not linear (activation, normalisation, residual add with a non-commuting scale).

## 5. Covariance estimation

`H` is estimated from calibration activations:

- Streaming accumulation of `xxᵀ` (Welford-style or simple sum with compensated summation) to avoid materialising all activations.
- `λ` regularisation from `trace(H)/N · λ_rel` with an absolute floor, chosen so that `cond(H) ≤ κ_max`.
- If Cholesky fails or `cond` is excessive: eigenvalue floor via `eigh`, `H ← V max(Λ, λ) Vᵀ`. Recorded as `factorisation="eigh"`.
- Undersampled regime (samples < channels) is detected and reported: the covariance is rank-deficient by construction, and the method degrades toward plain TT-SVD. This is a *finding*, not a failure.

## 6. Validation requirements

1. `H = I` ⇒ identical to plain TT-SVD (`AC-050`).
2. Matrix path equals the analytic optimum from `eigh` (`AC-051`).
3. Streaming vs batch covariance agreement (`AC-052`).
4. Singular covariance fallback without exceptions (`AC-053`).
5. Both weighted errors (plain vs aware) on held-out data (`AC-054`).
6. No `torch.linalg.inv` on the path (`AC-055`).
7. Regret recorded (`AC-056`).

## 7. References

- Eckart–Young–Mirsky theorem (optimality of truncated SVD).
- ASVD (arXiv:2312.05821), SVD-LLM (2024), Swift-SVD (2026 technical review).
- `docs/research/activation-aware-decomposition.md`.
