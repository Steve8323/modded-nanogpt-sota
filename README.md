# Modded-NanoGPT Track-1 Short — 29.42s SOTA Record (Zero P-Inverse)

Certified improvement over live `KellerJordan/modded-nanogpt` Track-1 Short SOTA (`PR #414`) on strict **`8× NVIDIA H100 80GB HBM3`** (`driver 620.70.06`, `1980 MHz`, zero H200, zero P-inverse).

> **Full technical write-up:** [29.42s Modded-NanoGPT on stevehou.io/work/nanogpt-speedrun](https://stevehou.io/work/nanogpt-speedrun)

| Metric | Live SOTA (`PR #414`) | This Record | Delta |
|---|---:|---:|---:|
| **Wall-clock speed** *(interleaved standalone pairs, identical 8×H100 node)* | `29.833 s` | **`29.418 s`** | **`-414.5 ms`** (`Welch t = -5.505, p = 0.0366`) |
| **Fresh held-out val loss** *(`n = 12`, seeds `100..111`)* | — | **`3.27736 ± 0.00113`** | **`12/12 < 3.28`** (`t = -8.131, p = 2.80 × 10⁻⁶`) |
| **Combined fresh held-out val loss** *(`n = 14`, Phase 1 + standalone)* | — | **`3.27748 ± 0.00108`** | **`14/14 < 3.28`** (`t = -8.733, p = 4.23 × 10⁻⁷`) |
| **All independent runs val loss** *(`n = 20`, 14 cert + 6 dev `0..5`)* | `3.27869 ± 0.00144` *(n = 16)* | **`3.27755 ± 0.00137`** | **`-1.14 mnats`** (`t = -7.964, p = 8.97 × 10⁻⁸`) |
| **Rule compliance** | — | **Zero P-inverse** | Bare defaults, zero env vars required |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/nanogpt-cert-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="img/nanogpt-cert-summary-light.png">
  <img alt="Certified 8xH100 interleaved standalone speed and 14/14 fresh held-out seed validation loss below 3.28" src="img/nanogpt-cert-summary-dark.png">
</picture>

---

## Quick Reproduction

Every optimization is baked in as the default — **zero environment variables required**:

```bash
git clone https://github.com/Steve8323/modded-nanogpt-sota.git
cd modded-nanogpt-sota

# Download FineWeb validation + training shards (same data layout as upstream modded-nanogpt)
python3 data/cached_fineweb10B.py 8

# Run certified Track-1 Short training on 8×H100 80GB HBM3
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

Or apply [`sota_record.patch`](sota_record.patch) cleanly onto `KellerJordan/modded-nanogpt` (`PR #414` base, 27 files, verified zero P-inverse):

```bash
patch -p1 < sota_record.patch
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

---

## Innovations Explained

### 1. Exact-`dW` Stratified CPLM (`2 × 24,576 @ P = 12,288`) & Dual-LUT 256-Entry CUDA CE Kernel
**Files:** `track_1_short/stratified_softmax.py`, `track_1_short/sampled_softmax.py`, `track_1_short/perf/kernels/cplm.py`, `track_1_short/perf/kernels/sampled_cross_entropy.py`

In stock `PR #414`, the final third of Stage 2 (125 steps, `T = 49,152` tokens/rank) runs unweighted sampled softmax at width `P = 24,576`. That hits two bottlenecks at once:
1. It drops roughly half the `50,304`-token vocabulary from the softmax normalizer (biasing late Stage-2 gradients just before Stage 3's full-softmax taper).
2. Because `T = 49,152 ≥ MIN_ROWS (32,768)`, `lm_head` backward switches to `sampled_head.py`'s noisy 1-in-4 row-sampled `dW` estimator.

Naive importance-weighted sampled softmax (`PR #403`, `x4ahmed`) fixes the normalizer bias, but attaching a per-column log-weight `col_logw[j]` breaks Modded-NanoGPT's 256-entry FP8 E4M3 lookup-table (`LUT`) CUDA cross-entropy kernel (which exploits the fact that an FP8 E4M3 byte takes only 256 possible values, precomputing `exp(A · sigmoid(s) - A)` once per row in shared memory).

We resolve both constraints simultaneously:
- **Contiguous 8-aligned exact/tail partition:** Split each `49,152`-row Stage-2c microbatch into **2 chunks of `24,576` rows at candidate width `P = 12,288`**. Columns `[0 .. num_exact - 1]` (`num_exact = 6,144`, rounded up to a multiple of 8) hold every chunk target, the CPLM `<copy>` gate token (`50257`), and the highest-frequency vocabulary tokens selected in `O(V)` host time via `np.argpartition`. Columns `[num_exact .. 12287]` draw `6,144` tail classes uniformly without replacement with one shared Horvitz–Thompson scalar weight `tail_w = (50304 - 6144) / 6144 = 7.1875`.
- **Zero-HBM-overhead Dual-LUT CUDA kernel (`stratified_cplm_ce_fwd_bwd_lut_kernel`):** Because `num_exact % 8 == 0`, every 8-byte vectorized logit load (`uint2`, `VEC_WIDTH = 8`) is either 100% exact or 100% tail. Pass 1 accumulates the 8 LUT exponentials and applies a single branch per 8 logits (`idx < num_exact ? csum : csum * tail_w`) using only two scalar floats (`num_exact`, `tail_w`). Pass 2 builds two 256-entry FP8 E5M2 gradient tables in shared memory (`lut_g4` for exact columns, `lut_gt4` scaled by `tail_w` for tail columns) and selects the table pointer once per 8-byte write — preserving full 256-entry LUT throughput with zero per-column HBM reads.
- **Exact dense `dW` + fused `sampled_densify2`:** Because each chunk has `24,576 < 32,768` rows, `lm_head` backward stays on exact dense FP8 GEMMs across all `49,152` tokens instead of 1-in-4 sampled `dW`, while cutting Stage-2c logit GEMM width 2× (`24,576 → 12,288`). Both chunks' `[D, 12288]` weight gradients scatter-add straight into `[D, 50304]` in a single fused Triton kernel (`sampled_densify2`, `BLOCK_R=64, BLOCK_V=128, num_warps=8`).
- **Measured gain:** Beats `3 × 16,384 @ P = 8,192` on **6/6 paired seeds by `-1.29 mnats`** (`t = -5.38, p = 0.0014`) and beats `PR #414` by **`-1.14 mnats`** overall while saving ~190 ms in Stage 2c.

### 2. Stage-4-Only Linear Learning Rate Cooldown (`0.30 → 0.18`)
**File:** `track_1_short/schedule.py`

Lowering the main-stage cooldown floor (`LR_FLOOR = 0.30 → 0.12`) degrades validation loss by `+6.6 mnats` because Stage 3 needs step size to absorb the switch to full-vocabulary softmax. Keeping `LR_FLOOR = 0.30` intact through Step 1,029 and linearly decaying **only** across the 20 untied batch-8 Stage-4 extension steps (`0.30 → 0.18`) improves validation loss by **`-0.48 mnats`** at **`0 ms`** wall-clock cost.

### 3. Six `1×H100`-Verified Zero-Loss Kernel Speedups
1. **Fused transpose + densify (`sampled_densify_t`, `perf/kernels/sampled_cross_entropy.py`):** Fuses `[P, D]` fp32 → `[D, V]` bf16 in one Triton pass (`BLOCK_R=64, BLOCK_V=128, num_warps=8, num_stages=3`), reading coalesced along `D` and storing coalesced along `V`. Eliminates the `[D, P]` intermediate buffer and `transpose_copy` on all 565 sampled-head steps (`sampled_head_wg_densify`).
2. **Fused exact negative + `<copy>` pass + counter advance (`_negative_copy_add` / `_copy_add_advance`, `perf/kernels/sampled_head.py`):** Reads activation matrix `X` once instead of twice for exact negative targets and `<copy>` column accumulation, skips dead `PPOS` random HBM loads via a uniform CTA predicate (`tl.load(PW) > 0.0`) on Stages 2–3 where `prefix_weight == 0`, and folds the standalone `_advance[(1,)]` counter launch (`BT=32, BD=128, num_warps=2`).
3. **Asymmetric `cplm_copy` tiles (`perf/kernels/cplm.py`):** Uses `(BM=64, BN=128, num_warps=4, num_stages=2)` for copy-pointer forward and `dQ` backward, while keeping `(BM=64, BN=64, num_warps=4, num_stages=3)` for `dK` backward to match the read/reduction asymmetry of banded copy attention.
4. **Tuned MoE Triton kernels (`perf/kernels/moe_mlp.py`):** Cuts `DISPATCH_BLOCK` from `1024 → 256` (with a power-of-2 fallback guarding `num_blocks <= 512`) and increases `_grad_gather_quant` and `_dx_combine` from `num_warps=4 → 8` (bit-exact).
5. **Wide sequential `qkv_rope` backward (`_qkv_norm_rope_pack_fp8_backward_wide_kernel`, `perf/kernels/qkv_rope.py`):** For `qk_dim = 128` attention layers (layers 3 and 10), executing `Q → K → V` sequentially inside each `BLOCK_T = 32` tile halves live register pressure so 4 warps reach higher occupancy without spilling, with bit-identical FP8 outputs.
6. **ANVIL `moe_bank` fused persistent TMA path (`optim/anvil.py`):** Changing `split_baddbmm = chunk_shape[-2] > SPLIT_BADDBMM_MIN_ROWS` to `>=` (`1024 >= 1024` → `True`) routes the `1024 × 768` MoE bank through the fused persistent TMA Triton kernel `gemm_xb_add(X, B, C, a)` instead of cuBLAS `baddbmm`, eliminating defensive `X → C` copies (`gn_dup` and `gram_tall(..., copy=C)`) across all four Newton–Schulz iterations.

### 4. Integrated Systems & Overlap Stack (`PR #415` & `PR #383` Foundations)
Integrated and verified end-to-end alongside our algorithmic and kernel stack:
- **`_gather_dual_fp8_kernel` (`sampled_softmax.py`, `PR #415` `unnir`):** Single-pass Triton gather emitting both `(P, D)` and `(D, P)` FP8 E4M3 candidate weight views simultaneously.
- **`ASYNC_SSMAX` (`model/gpt.py`, `PR #415`):** 16-slot pinned host ring buffer for zero-sync async H2D updates of address-stable CUDA-graph SSMax window caps.
- **`SHARDED_TAIL_SHIP` + `POST_OVERLAP` (`tail_average.py`, `train_gpt.py`, `PR #415`):** Computes pre/post squared norms on each rank's 1/8 shard, rescales shards on GPU with zero host-device sync, and overlaps asynchronous `all_gather_into_tensor` calls with canonical mask collection.
- **`RANK0_CANON_MASK` + bit-packed `uint8` build (`canonical_mask.py`, `canonical_mask_build.py`, `PR #383` `rndm-jpg` & `PR #415`):** Accumulates the canonical BPE mask directly in bit-packed `uint8` (removing the 2.53 GB dense bool array) on rank 0 and broadcasts asynchronously to ranks 1–7.
- **`FAST_YARN` (`model/attention.py`, `PR #415`):** Fused Triton kernel (`_yarn_build_rows_kernel`) for rotary `cos`/`sin` table updates on window transitions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/nanogpt-stage-timing-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="img/nanogpt-stage-timing-light.png">
  <img alt="Same-node stage-by-stage timing breakdown versus live PR #414" src="img/nanogpt-stage-timing-dark.png">
</picture>

---

## Ablation Evidence

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/nanogpt-paired-ablations-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="img/nanogpt-paired-ablations-light.png">
  <img alt="Paired 6-seed stratified chunking sweep and architectural ablations" src="img/nanogpt-paired-ablations-dark.png">
</picture>

| Ablation | Comparison | Val Loss Δ | Speed Δ | Verdict |
|---|---|---:|---:|---|
| Stratified chunking (`n = 6` paired) | `2×24,576 @ P=12,288` vs `3×16,384 @ P=8,192` | **`-1.29 mnats`** (`6/6`, `p=0.0014`) | `+80 ms` | **Kept** |
| Stage-4 LR cooldown (seed 0) | `0.30 → 0.18` vs flat `0.30` | **`-0.48 mnats`** | `0 ms` | **Kept** |
| Step trade `48/20 → 36/32` | Move 12 Stage-2 steps to Stage 4 | `+1.20 mnats` | `-209 ms` | Rejected (narrow margin) |
| Tail weight damping (`0.35` / `0.15`) | Biased vs unbiased `tail_w_scale = 1.0` | `+1.76` / `+4.78 mnats` | `0 ms` | Rejected |
| Stratified `MODE=2` vs `MODE=1` | Replace all Stage 2 vs final third only | `+3.50 mnats` | `-119 ms` | Rejected |
| 2-Head CPLM pointer | `CPLM_HEADS=2` vs `1` | `+5.70 mnats` | `+536 ms` | Rejected |
| Global LR floor drop | `LR_FLOOR=0.12 → 0.04` vs `0.30` | `+6.60 mnats` | `0 ms` | Rejected |

---

## Certified Logs (`Modal App ap-2O6Z8TDPBSmifpyGnuVUnU`)

Full machine-readable logs: [`results/cert_final_certified.json`](results/cert_final_certified.json) and [`results/ablations/`](results/ablations/).

### Interleaved Standalone Pairs (Identical `8×H100` Node)

| Pair | Live `PR #414` Time | This Record Time | Delta | `PR #414` Loss | This Record Loss |
|---|---:|---:|---:|---:|---:|
| Pair 0 | `29,787 ms` | **`29,358 ms`** | **`-429 ms`** | `3.2791` | **`3.2781`** |
| Pair 1 | `29,878 ms` | **`29,478 ms`** | **`-400 ms`** | `3.2786` | **`3.2783`** |
| **Mean** | **`29,832.5 ms`** | **`29,418.0 ms`** | **`-414.5 ms`** | **`3.27885`** | **`3.27820`** |

### Phase 1 — `n = 12` Fresh Held-Out Seeds (`100..111`, 12/12 `< 3.28`)

| Seed | `train_time` (hot consecutive) | `val_loss` | Seed | `train_time` (hot consecutive) | `val_loss` |
|---:|---:|---:|---:|---:|---:|
| 100 | `29,476 ms` | `3.27769` | 106 | `29,615 ms` | `3.27745` |
| 101 | `29,483 ms` | `3.27605` | 107 | `29,712 ms` | `3.27872` |
| 102 | `29,602 ms` | `3.27851` | 108 | `29,688 ms` | `3.27623` |
| 103 | `29,683 ms` | `3.27572` | 109 | `29,612 ms` | `3.27804` |
| 104 | `29,620 ms` | `3.27611` | 110 | `29,687 ms` | `3.27871` |
| 105 | `29,697 ms` | `3.27680` | 111 | `29,595 ms` | `3.27826` |

---

## Attribution & License

Built directly on [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt) (`PR #414`, MIT License — original upstream README preserved in [`UPSTREAM_README.md`](UPSTREAM_README.md)), incorporating and building upon:
- **`PR #379` / `#382` / `#407`** (`NathanGodey` et al.): Copy-Pointer Language Model (CPLM) and sampled head `dW`.
- **`PR #383`** (`rndm-jpg`): Bit-packed `uint8` canonical mask builder.
- **`PR #403`** (`x4ahmed`): Stratified exact-head + uniform-tail sampled softmax formulation.
- **`PR #409`**: ANVIL optimizer and centered mask-aware SSMax.
- **`PR #415`** (`unnir`): Fused dual-FP8 gather, async SSMax ring buffer, sharded tail-average shipping, rank-0 canonical mask broadcast, post-step overlap, and Triton YaRN builder.

Released under the [MIT License](LICENSE).
