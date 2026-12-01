# Research Note — Activation-Aware Low-Rank Decomposition

- **Sources:** ASVD (Yuan et al., arXiv:2312.05821), SVD-LLM (Wang et al., 2024), FWSVD (Fisher-weighted SVD), AWQ (Lin et al., 2023 — activation-aware *quantization*, related but distinct), CompactifAI (arXiv:2401.14109) for the tensor-network setting.
- **Status:** literature note. The normative objective and the exact optimality statement are in `SPEC §6.8` and `docs/mathematical-foundations/weighted-svd.md`.

---

## 1. The problem with plain weight SVD

For a linear layer `y = Wx`, minimising `‖W - Ŵ‖_F` treats all input directions as equally important. Real LLM activations are strongly anisotropic: a few channels carry enormous magnitude (outliers). A weight error along a high-variance input direction is amplified into a large output error; the same error along a low-variance direction is harmless.

ASVD states the point directly: activation outliers cause large output error under plain SVD, and activation-aware weighting redistributes the error to where it matters less.

## 2. The objective

```
J(Ŵ) = E_x‖(W - Ŵ)x‖² = Tr[(W - Ŵ) H (W - Ŵ)ᵀ],   H = E[xxᵀ] + λI ≻ 0
```

With `H = LLᵀ` (Cholesky), `J(Ŵ) = ‖(W - Ŵ)L‖_F² = ‖WL - ŴL‖_F²`.

## 3. Variants found in the literature

| Variant | Transform | Weakness |
| :--- | :--- | :--- |
| Diagonal scaling (ASVD, AWQ-style) | `S = diag(s)`, decompose `WS`, absorb `S⁻¹` | Cheap, but only handles per-channel scale, not channel *correlation* |
| Full whitening (SVD-LLM `W`-variant, Swift-SVD) | `B = WL` with `H = LLᵀ` | Requires a Cholesky per layer; optimal for the matrix-rank objective |
| Fisher-weighted (FWSVD) | `H` from a Fisher/importance diagonal | Approximation of `H`; cheap |
| Covariance-eigendecomposition (Swift-SVD) | `H = VΛVᵀ`, use `W V_k V_kᵀ` | Equivalent optimum, avoids explicit whitening; one `eigh` per layer |

Our `H = LLᵀ` + triangular-solve route is the second row. The Swift-SVD observation is a valid alternative implementation of the same optimum and is a candidate optimisation (`RQ-01`), not a different objective.

## 4. The critical distinction this project enforces

**Matrix ranks:** the whitening trick is *exactly* optimal. Proof in `docs/mathematical-foundations/weighted-svd.md`. This is a theorem, not a heuristic, and may be claimed.

**Tensor ranks (MPO):** the set of low-TT-rank matrices is **not** invariant under right multiplication by `L⁻¹`. Therefore:

```
tt_svd( tensorise(W L) ) · L⁻¹   ≠   argmin_{Ŵ : TT-rank(Ŵ) ≤ r} J(Ŵ)
```

The left side is a projection heuristic. The literature is frequently loose about this. CompactifAI-style pipelines inherit the looseness. We do not: `SPEC §6.8` mandates measuring the achieved weighted error and reporting `weighted_error_regret` against the matrix-optimal solution (`AC-056`).

Two sanctioned implementations:

- **V-A (retensorise):** unwhiten, then re-tensorise and re-decompose. MPO structure is approximate; error measured.
- **V-B (absorb):** absorb `L⁻¹` into the adjacent layer (as SmoothQuant/ASVD do for scaling matrices). Exact for the fused pair; requires graph support; recorded as a fusion in the manifest.

## 5. Practical notes

- **Regularisation is mandatory**: raw `E[xxᵀ]` is often singular (fewer calibration tokens than channels). `λ` escalation + `eigh` fallback is specified (`AC-053`).
- **Never invert.** `B L⁻¹` is computed as `solve_triangular(Lᵀ, Bᵀ, upper=True)ᵀ`. `AC-055` monkey-patches `torch.linalg.inv` to raise, proving the invariant.
- **Held-out evaluation.** The weighted error must be measured on samples *not* used to estimate `H`, otherwise the number is optimistic. `AC-054` requires both plain and weighted errors on held-out data.
- **Calibration size.** More samples than channels is needed for a full-rank `H`; otherwise regularisation dominates and the method degrades toward plain TT-SVD. This is a *measured* property here, not an assumption.

## 6. What we do not claim

- That whitened TT-SVD is the global optimum under tensor-rank constraints.
- That activation-awareness always helps: on some layers the covariance is nearly isotropic and the gain is negligible. The plan records both errors so the optimiser can choose.

## 7. References

- Yuan et al., *ASVD: Activation-aware Singular Value Decomposition for Compressing Large Language Models*, arXiv:2312.05821.
- Wang et al., *SVD-LLM: Truncation-aware Singular Value Decomposition for LLM Compression*, 2024.
- Lin et al., *AWQ: Activation-aware Weight Quantization*, arXiv:2306.00978.
- SmoothQuant: Xiao et al., arXiv:2211.10438 (scale absorption precedent).
