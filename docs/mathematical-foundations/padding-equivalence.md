# Padding Equivalence and Metadata Contract

Companion to `SPEC.md §6.7`. Padding looks harmless and is a classic source of silent corruption, so the equivalence is proved and the ordering of operations is fixed.

---

## 1. Definition

Given `W ∈ ℝ^{M×N}` and target dims `M' ≥ M`, `N' ≥ N`:

```
W_pad = [ W       0_{(M)×(N'-N)}      ]
        [ 0_{(M'-M)×N}  0_{(M'-M)×(N'-N)} ]
```

i.e. `W_pad[i,j] = W[i,j]` for `i < M`, `j < N`, and `0` otherwise.

## 2. Theorem (lossless in the forward path)

> For any `x ∈ ℝ^N`, let `x_pad = [x; 0_{N'-N}] ∈ ℝ^{N'}`. Then
> `(W_pad x_pad)[:M] = W x` and `(W_pad x_pad)[M:] = 0`.

**Proof.**

```
(W_pad x_pad)_i = Σ_{j=0}^{N'-1} W_pad[i,j] x_pad[j]
                = Σ_{j=0}^{N-1} W_pad[i,j] x[j]          (x_pad[j] = 0 for j ≥ N)
```

For `i < M`: `W_pad[i,j] = W[i,j]`, so the sum is `(Wx)_i`.
For `i ≥ M`: `W_pad[i,j] = 0`, so the sum is `0`. ∎

Hence padding introduces **zero** approximation error; it is bookkeeping, not compression. The compressed layer must therefore:

1. zero-pad the input to `N'` (tail),
2. contract,
3. crop the output to `M`,
4. add bias (of length `M`).

## 3. Why the order of operations is fixed

Padding **must** be applied in the 2-D domain before tensorisation (`docs/mathematical-foundations/tensor-conventions.md §7`). If padding were applied after reshaping, the zeros would land at flat offsets that do not correspond to "extra rows/columns" under the site index mapping, and the reconstruction would be wrong in a way that still executes.

## 4. Metadata contract (mandatory)

Every padded layer stores, in the manifest and in the module:

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `logical_in` / `logical_out` | `int` | original `N` / `M` |
| `padded_in` / `padded_out` | `int` | `N'` / `M'` |
| `in_factors` / `out_factors` | `list[int]` | `(n_1..n_d)`, `(m_1..m_d)` |
| `padding_strategy` | `str` | must be `"trailing-2d-v1"` for format v1.0 |
| `padding_overhead` | `float` | `(M'N')/(MN) - 1` |

`padding_strategy` is versioned so that a future change cannot silently reinterpret old artifacts. The loader rejects an unknown strategy (`AC-116`).

## 5. Cost accounting

Padding is not free:

- Parameter overhead: cores scale with `m_k n_k`, so `padding_overhead` directly inflates `params`.
- Memory overhead: the padded decomposition copy is `M'N'` elements, in addition to the `M·N` source.
- Compute overhead in the forward pass: proportional to `M'N'/(MN)` for the contraction and the padded input.

`SPEC §6.1` therefore requires `padding_overhead` to appear in candidate ranking, and `AC-021` asserts it is computed exactly, not estimated. The shape optimiser rejects candidates whose padding overhead exceeds `max_padding_overhead` (default 5%) unless no exact factorisation exists (`AC-026`).

## 6. Worked example

`M = 11008 = 2^8 · 43`, `N = 4096 = 2^12`, `d = 2`:

- Exact for `N`: `(64, 64)`.
- Exact for `M` requires a factor pair including `43`: `(256, 43)` or `(43, 256)`.
- `(256, 43)` gives a site with `m = 256`, which is large but exact → `padding_overhead = 0`.

For `d = 3` on `M = 11008`: `(16, 16, 43)` is exact (`16·16·43 = 11008`). A "balanced" guess like `(22, 22, 23)` would be wrong and would require padding; the optimiser must enumerate, not assume.

## 7. Verification

| Claim | Test |
| :--- | :--- |
| forward equivalence | `AC-060`, `test_mpo_linear.py::test_forward_matches_dense_reconstruction` |
| padding arithmetic exact | `AC-021` |
| crop correctness / no off-by-one | `AC-022` |
| metadata round-trip | `AC-063` |
