# Tensor Conventions (normative derivation)

Companion to `SPEC.md §6.1–§6.2`. Everything here is definitional: if code disagrees with this document, the code is wrong.

---

## 1. Notation

| Symbol | Meaning |
| :--- | :--- |
| `W ∈ ℝ^{M×N}` | dense weight, `y = Wx + b` |
| `d` | tensorisation order (number of sites) |
| `m_k, n_k` | output / input factor at site `k` |
| `M' = ∏ m_k`, `N' = ∏ n_k` | padded dims, `M' ≥ M`, `N' ≥ N` |
| `p_k = m_k n_k` | site physical dimension |
| `r_k` | bond dimension after site `k`, `r_0 = r_d = 1` |
| `𝓦` | tensorised weight |

## 2. Index split (C order, most-significant mode first)

```
i = Σ_{k=1}^{d} i_k · ∏_{j=k+1}^{d} m_j ,     0 ≤ i_k < m_k
j = Σ_{k=1}^{d} j_k · ∏_{j=k+1}^{d} n_j ,     0 ≤ j_k < n_k
```

This is exactly the index decomposition performed by `W.reshape(m_1,…,m_d,n_1,…,n_d)`, because C-order flattening of `(M', N')` is `i·N' + j`, and

```
i·N' + j = Σ_k i_k (∏_{j>k} m_j) N' + Σ_k j_k (∏_{j>k} n_j)
```

which matches the offset of the multi-index `(i_1,…,i_d,j_1,…,j_d)` in a C-contiguous array of shape `(m_1,…,m_d,n_1,…,n_d)`.

**Therefore step 1 is a view (no copy).**

## 3. Interleaving

The MPO form needs each site to carry `(m_k, n_k)` together:

```
(m_1, …, m_d, n_1, …, n_d)  --permute-->  (m_1, n_1, m_2, n_2, …, m_d, n_d)
```

This is **not** a view. After `reshape`, the stride of `i_k` is `(∏_{j>k} m_j)·N'` while the stride of `j_k` is `∏_{j>k} n_j`; interleaving requires new strides that no single-stride assignment can produce for `d ≥ 2`. Hence a copy of `M'N'` elements.

### 3.1 Counterexample (why this is dangerous)

`M=4, N=6, d=2, m=(2,2), n=(2,3)`:

| Interpretation | Flat offset of `(i1,i2,j1,j2)` |
| :--- | :--- |
| Correct (split then permute) | `12 i1 + 6 i2 + 3 j1 + j2` |
| **Wrong** (reshape straight to `(m1,n1,m2,n2)`) | `12 i1 + 6 j1 + 3 i2 + j2` |

Take `(i1,i2,j1,j2) = (1,0,0,0)`: correct offset `12`, wrong offset `12`. Take `(0,1,0,0)`: correct `6`, wrong `18`. They disagree — a silent weight corruption that still "runs". `AC-022` locks this down with a full round-trip assertion, and the test asserts the permuted tensor does **not** share storage with the source.

## 4. Site index convention

Within a site, the physical index is

```
s_k = i_k · n_k + j_k
```

(row-major: the output index varies slowest). This matters for (a) core layout, (b) the padding block position, (c) any kernel that flattens sites. It is fixed here and must not vary between modules.

## 5. Reconstruction

```
W̃[i,j] = Σ_{α_1…α_{d-1}} ∏_{k=1}^{d} G_k[α_{k-1}, i_k, j_k, α_k]
```

Implemented as: contract the core chain over bond indices → tensor `(m_1,n_1,…,m_d,n_d)` → `permute` back to `(m_1,…,m_d,n_1,…,n_d)` → `reshape(M', N')` → crop to `(M, N)`.

## 6. Parameter count

```
params = Σ_{k=1}^{d} r_{k-1} · m_k · n_k · r_k        (bias excluded)
```

Compression occurs iff `params < M·N` (for the unpadded case). Note this is a statement about *element count*, not bytes: a bf16 MPO can be larger on disk than an int8 dense layer of the same element count.

## 7. Ordering of operations (mandatory sequence)

```
1. pad W in the 2-D domain  →  W_pad ∈ ℝ^{M'×N'}   (trailing zeros)
2. reshape W_pad            →  (m_1,…,m_d,n_1,…,n_d)   [view]
3. permute                  →  (m_1,n_1,…,m_d,n_d)     [copy]
4. TT-SVD over sites
```

Step 1 must precede step 2. Padding *after* tensorisation would place zeros in the wrong flat positions relative to the site index mapping, silently changing which weights are dropped. This is why `SPEC §6.7` and `docs/mathematical-foundations/padding-equivalence.md` insist on 2-D padding first.

## 8. Verification hooks

| Claim | Test |
| :--- | :--- |
| reshape is a view, permute is a copy | `test_tensorize_roundtrip.py::test_permute_copies_not_views` |
| full round-trip exactness | `AC-022` |
| site index matches `i_k·n_k+j_k` | `test_tensorize_roundtrip.py::test_site_index_convention` |
| reconstruction equals dense product | `AC-060` |
