# Research Note — TT-SVD and MPO contraction

- **Primary source:** I. V. Oseledets, *Tensor-Train Decomposition*, SIAM J. Sci. Comput. 33(5):2295–2317, 2011.
- **Supporting:** Halko, Martinsson, Tropp, *Finding structure with randomness*, SIAM Review 53(2), 2011 (randomized SVD); Röhrig-Zöllner et al., 2021 (performance of TT-SVD).
- **Status:** literature note; normative formulas live in `.factory/SPEC.md §6`.

---

## 1. TT format

A tensor `𝓐 ∈ ℝ^{n_1×…×n_d}` in tensor-train form is written as

```
𝓐[i_1,…,i_d] = Σ_{α_1…α_{d-1}} G_1[α_0,i_1,α_1] G_2[α_1,i_2,α_2] … G_d[α_{d-1},i_d,α_d]
```

with `α_0 = α_d = 1`. Storage is `Σ_k r_{k-1} n_k r_k` instead of `∏ n_k`.

For an **MPO** (a linear operator), each site carries two physical legs `(m_k, n_k)`, giving cores `G_k ∈ ℝ^{r_{k-1}×m_k×n_k×r_k}`. Equivalently it is a TT with physical dimension `p_k = m_k n_k`.

## 2. Why the index ordering matters (and where implementations go wrong)

Two distinct operations are commonly conflated:

1. **Splitting a matrix into modes** — `W.reshape(m_1,…,m_d,n_1,…,n_d)` — is a free **view**: row index `i` decomposes as `i = Σ i_k ∏_{j>k} m_j`, column index `j` as `j = Σ j_k ∏_{j>k} n_j`, both in C order.
2. **Interleaving into paired legs** — `(m_1,…,m_d,n_1,…,n_d) → (m_1,n_1,…,m_d,n_d)` — is a **permutation**, i.e. a full copy of `M·N` elements.

An implementation that assumes (2) is a view produces silently wrong weights, and one that ignores the copy under-estimates peak memory by up to 1× the model size.

Counterexample (worked, `M=4, N=6, d=2, m=(2,2), n=(2,3)`):

- Correct: `W' = W.reshape(2,2,2,3)[i1,i2,j1,j2]` with `i = 2i1+i2`, `j = 3j1+j2`. Flat offset `= 12i1 + 6i2 + 3j1 + j2`.
- Wrong: `W.reshape(2,2,2,3)` interpreted as `[i1,j1,i2,j2]`. Flat offset `= 12i1 + 6j1 + 3i2 + j2`.

They differ whenever `i2 ≠ j1`. This is exactly the kind of ambiguity `SPEC §6.1` forbids, and `tests/numerical/test_tensorize_roundtrip.py` (AC-022) pins it down.

## 3. TT-SVD algorithm

For the paired-leg tensor, run the classical algorithm on `p_k = m_k n_k`:

```
C_0 = 𝓐 (reshaped to p_1 × … × p_d), r_0 = 1
for k = 1 … d-1:
    X_k = reshape(C_{k-1}, (r_{k-1} p_k, ∏_{j>k} p_j))
    X_k = U Σ Vᵀ                       # economy SVD
    choose r_k per policy
    G_k = U[:, :r_k].reshape(r_{k-1}, m_k, n_k, r_k)
    C_k = (Σ[:r_k] Vᵀ[:r_k]).reshape(r_k, p_{k+1}, …, p_d)
G_d = C_{d-1}.reshape(r_{d-1}, m_d, n_d, 1)
```

**Complexity:** `Σ_k O(r_{k-1} p_k · min(r_{k-1} p_k, ∏_{j>k} p_j) · …)`, dominated by the SVD of the first unfoldings. For a `4096×4096` matrix with `d=2`, the first SVD is on the full matrix: this is why decomposition memory is a first-class concern and why `d=3` can be *cheaper* than `d=2` for very large matrices.

**Cost of the residual update:** `O(r_k · ∏_{j>k} p_j)` — cheap relative to the SVD, but it materialises a copy of the remaining tensor.

## 4. Error control — established facts

- **Identity (not a bound):** for the left-canonical construction above, `‖𝓐 - 𝓐̃‖_F² = Σ_k ‖E_k‖_F²` where `E_k` is the discarded block at step `k`, in exact arithmetic. Verified numerically as `AC-032`.
- **Classical bound:** choosing `δ = ε‖𝓐‖_F / √(d-1)` and truncating at each step so that discarded mass `≤ δ` yields `‖𝓐 - 𝓐̃‖_F ≤ ε‖𝓐‖_F`.
- **Quasi-optimality:** TT-SVD ranks satisfy `r_k ≤ k · r_k^opt` where `r_k^opt` is the smallest rank meeting the per-step tolerance.
- **Non-optimality:** for a *prescribed rank vector*, TT-SVD is **not** the best TT approximation. Best low-TT-rank approximation is NP-hard in general (Hillar & Lim, 2013). Consequence: results are "achieved", never "optimal" (`SPEC §6.4`).

## 5. Contraction

Two families:

| Strategy | Cost | When |
| :--- | :--- | :--- |
| **Site-by-site (left-to-right)** | `2B Σ_k (∏_{j≤k} m_j) n_k r_{k-1} r_k` | Default; streaming, bounded working set |
| **Balanced / tree** | Lower asymptotics, higher peak memory | Only with an explicit memory budget |

The **peak temporary** is the deciding factor in practice, not FLOPs: at step `k` the working set is `B · (∏_{j≤k} m_j) · r_k` elements. For `B=4096` tokens, `M=4096`, `r=32`, `m_d=64`, this is `4096 · 64 · 32 ≈ 8.4M` elements — eight times the output. Chunking `B` bounds it (`SPEC §6.9`).

**Honest conclusion:** an MPO with bond dimension `χ` is usually **FLOP-heavier** than the dense matmul it replaces, which is exactly why "fewer parameters" must never be reported as "faster". The compression gain is in *storage* and *bandwidth*, and only sometimes in latency.

## 6. Related decompositions we expose

| Method | Reference | Role in this project |
| :--- | :--- | :--- |
| Exact SVD | Golub & Van Loan | Baseline, reference error |
| Truncated SVD | Eckart–Young | Matrix-rank baseline (optimal for rank, by Eckart–Young–Mirsky) |
| Randomized SVD | Halko et al. 2011 | Large-matrix speed, controlled approximation |
| ALS / DMRG sweeps | Schollwöck 2011 | Optional refinement; monotone objective required (`AC-043`) |
| TT-SVD | Oseledets 2011 | Default tensor decomposition |

## 7. References

- Oseledets (2011); Schollwöck, *The density-matrix renormalization group in the age of matrix product states*, Ann. Phys. 326, 2011.
- Halko, Martinsson, Tropp (2011).
- Hillar & Lim, *Most tensor problems are NP-hard*, J. ACM 60(6), 2013.
