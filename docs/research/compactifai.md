# Research Note — CompactifAI (tensor-network LLM compression)

- **Paper:** *CompactifAI: Extreme Compression of Large Language Models using Quantum-Inspired Tensor Networks*, Tomut et al., Multiverse Computing, arXiv:2401.14109 (v1 Jan 2024, v2 May 2024).
- **Read for:** architecture priors, empirical baselines, and the claims we must **not** inherit uncritically.
- **Status:** literature note, not a contract. Normative content lives in `.factory/SPEC.md`.

---

## 1. What the paper does

1. Replaces weight matrices of self-attention (`q, k, v, o`) and MLP (`gate, up, down`) projections with **Matrix Product Operators** (MPO) of bond dimension `χ`.
2. Uses **TT-SVD** (sequential SVD over a tensorised weight) to obtain the MPO.
3. **Profiles layer sensitivity** to decide *which* layers tolerate compression.
4. **Re-trains** (fine-tunes / distils) to recover accuracy.
5. Applies **mixed quantization** (fp16 for tensorised layers, int4 for the remaining dense ones).

Reported headline results (LLaMA-2 7B, from the paper's Table I and abstract):
- ~70–80% parameter reduction, with a 93%-size-reduced variant at 2.1B parameters (fp16 tensorised + int4 dense).
- Accuracy recovery "over 90%" of original after brief retraining.
- Reduced memory footprint and (in their setup) reduced training/inference time.

## 2. What is established mathematics vs. engineering claim

| Statement | Classification | Note |
| :--- | :--- | :--- |
| A weight matrix can be exactly represented as an MPO with unit bond dimension and exact factorisation | **Established** | Trivial: full-rank TT |
| TT-SVD yields a quasi-optimal TT approximation with an explicit error bound | **Established** (Oseledets 2011) | See `docs/mathematical-foundations/tt-svd-error-bounds.md` |
| Truncating TT ranks reduces **parameter count** | **Established** | Arithmetic |
| Truncating TT ranks reduces **wall-clock inference time** | **Not established** | Depends on contraction cost; see `SPEC §6.9`. The paper's speedups come from a *system* (kernel + batch regime + quantization), not from the parameter reduction alone |
| Specific layer families tolerate specific χ | **Empirical, model-dependent** | Must be measured per model; our sensitivity profiler exists for exactly this reason |
| "70–80% compression" | **Empirical, unnormalised** | Ambiguous between parameters/size/memory. We forbid unqualified claims (`SPEC §1` vocabulary discipline) |
| TT-SVD of a whitened matrix minimises the activation-weighted objective | **False in general** for tensor ranks | See `ADR-004`, `docs/mathematical-foundations/weighted-svd.md` |

## 3. Design decisions we adopt

- **MPO form with paired physical legs** `(m_k, n_k)` per site — the natural object for a linear map.
- **TT-SVD as the first, transparent decomposition** — closed-form, deterministic, with an error identity we can assert.
- **Sensitivity-driven allocation** — but as *measured curves* (ΔPPL over a rank grid), not a single scalar score.
- **Healing after compression** — but with an explicit no-improvement policy that keeps the pre-healing checkpoint.
- **Mixed precision / hybrid quantization** — with the policy enforced (never silent) and error measured.

## 4. Design decisions we deliberately reject or defer

| Paper element | Our position |
| :--- | :--- |
| Reporting a single "compression %" | Rejected. Four independent metrics (`SPEC §1`) |
| Implicit assumption that fewer parameters ⇒ faster | Rejected. Cost model + mandatory latency reporting (`AC-075`, `AC-076`) |
| Fixed tensorisation order per layer type | Rejected as an assumption; the shape optimiser proposes, measurement decides (`RQ-03`) |
| Symmetric singular-value absorption as a universal rule | Rejected. Three canonical forms, documented, tested (`SPEC §6.6`, `AC-036`) |
| Vendor-specific training infrastructure | Deferred. Session and batch sizes are ours; no distributed training in v1.0 |

## 5. Open questions this paper does **not** answer (and we must)

1. Which `d` and which factorisation wins per projection at a fixed parameter budget, on *our* hardware? (`RQ-03`)
2. How much of the quality loss is recoverable by healing at a fixed compute budget? (`RQ-06`)
3. Does hybrid quantization interact destructively with MPO cores specifically? (`RQ-07`)
4. Is the sensitivity ranking stable across calibration sets? (Not yet studied; the profiler records dataset hashes so this becomes measurable.)

## 6. Reproduction bounds (honesty)

We cannot reproduce the paper's LLaMA-2 7B results on the development host: no CUDA device, 15 GiB RAM (a 7B fp32 checkpoint is ~28 GiB). Our maximum credible validation on this machine is a ≤ 1B parameter model (e.g. Qwen2.5-0.5B). Any comparison to the paper's numbers must be labelled as **not comparable** unless the hardware and budget match.

## 7. References

- Tomut et al., *CompactifAI*, arXiv:2401.14109.
- Oseledets, *Tensor-Train Decomposition*, SIAM J. Sci. Comput. 33(5), 2011.
- Biamonte & Bergholm, *Tensor Networks in a Nutshell*, arXiv:1708.00006 (background).
- See also `docs/research/tt-svd-and-mpo.md`.
