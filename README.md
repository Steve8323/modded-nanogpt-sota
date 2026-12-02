# The Modded-NanoGPT Track-1 Short Record (Zero P-Inverse)

Certified improvement over live `KellerJordan/modded-nanogpt` Track-1 Short (`PR #414`) on strict **`8× NVIDIA H100 80GB HBM3`** (`driver 620.70.06`, `1980 MHz`, zero H200, zero P-inverse).

> **Full write-up:** [The NanoGPT Record](https://stevehou.com/work/nanogpt-speedrun)

| Metric | Result vs. Live `PR #414` |
|---|---|
| **Wall-clock speed gain** *(interleaved standalone pairs, identical 8×H100 node)* | **`-414.5 ms` faster** (`Pair 0: -429 ms`, `Pair 1: -400 ms`, `Welch t = -5.505, p = 0.0366`; `~-660 ms` vs `PR #407`) |
| **Fresh held-out val loss** *(`n = 12`, seeds `100..111`)* | **`3.27736 ± 0.00113`** (`12/12 < 3.28`, `t = -8.131, p = 2.80 × 10⁻⁶`) |
| **Combined fresh held-out val loss** *(`n = 14`, Phase 1 + standalone)* | **`3.27748 ± 0.00108`** (`14/14 < 3.28`, worst `3.27872`, `t = -8.733, p = 4.23 × 10⁻⁷`) |
| **All independent runs val loss** *(`n = 20`, 14 cert + 6 dev `0..5`)* | **`3.27755 ± 0.00137`** (**`-1.14 mnats`** below `PR #414`'s `3.27869 ± 0.00144`, `p = 8.97 × 10⁻⁸`) |
| **Compliance** | Strictly **zero P-inverse**, every default baked in (zero env vars required) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/nanogpt-cert-summary-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="img/nanogpt-cert-summary-light.png">
  <img alt="Certified 8xH100 interleaved standalone speed delta (-414.5 ms vs PR #414) and 14/14 fresh held-out seed validation loss below 3.28" src="img/nanogpt-cert-summary-dark.png">
</picture>

---

## Quick Reproduction

Every optimization is baked in as the bare default — no environment variables needed:

```bash
git clone https://github.com/Steve8323/modded-nanogpt-sota.git
cd modded-nanogpt-sota

# Download FineWeb validation + training shards (same layout as upstream modded-nanogpt)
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

## What Worked

### 1. Stratified 256-LUT CPLM (`2 × 24,576 @ P = 12,288`) & Exact Dense `dW`
**Files:** `track_1_short/stratified_softmax.py`, `track_1_short/sampled_softmax.py`, `track_1_short/perf/kernels/cplm.py`, `track_1_short/perf/kernels/sampled_cross_entropy.py`

In stock `PR #414`, the final third of Stage 2 (125 steps, `T = 49,152` tokens/rank) runs unweighted sampled softmax over `P = 24,576` candidates. That omits more than half the 50,304-token vocabulary from the partition function and crosses `MIN_ROWS = 32,768`, forcing `lm_head` backward into noisy 1-in-4 row-sampled `dW`.

Meanwhile, standard importance-weighted sampled softmax (`PR #403`, `x4ahmed`) attaches a per-column `col_logw[j]` array that breaks Modded-NanoGPT's 256-entry FP8 E4M3 shared-memory lookup-table (`LUT`) CUDA CE kernel.

We solve both by splitting each `49,152`-row Stage-2c microbatch into **2 chunks of `24,576` rows at width `P = 12,288`** with a contiguous, 8-aligned exact/tail partition:
- **Exact band `[0 .. num_exact - 1]` (`6,144`, rounded up to a multiple of 8):** All chunk targets, the CPLM `<copy>` gate (`50257`), and top-frequency tokens picked in `O(V)` host time via `np.argpartition`. Weight = `1.0`.
- **Tail band `[num_exact .. 12,287]` (`6,144` uniform without replacement):** One shared Horvitz–Thompson scalar weight `tail_w = (50304 - 6144) / 6144 = 7.1875`.
- **Dual-LUT 256-entry CUDA CE kernel (`stratified_cplm_ce_fwd_bwd_lut_kernel`):** Because `num_exact % 8 == 0` matches `VEC_WIDTH = 8` (`uint2`), every 8-byte logit load is either 100% exact or 100% tail. Pass 1 uses one branch per 8 logits (`idx < num_exact ? csum : csum * tail_w`) reading just 2 scalar floats (`num_exact`, `tail_w`). Pass 2 keeps two 256-entry FP8 E5M2 gradient tables in shared memory (`lut_g4` for exact columns, `lut_gt4` scaled by `tail_w` for tail columns) and picks the pointer once per 8-byte store — full 256-entry LUT throughput with zero per-column HBM reads.
- **Exact dense `dW` + fused `sampled_densify2`:** Because `24,576 < 32,768`, `lm_head` backward stays on exact dense FP8 GEMMs across all 49,152 tokens while halving logit GEMM width (`24,576 → 12,288`). Both chunks' `[D, 12288]` gradients scatter-add directly into `[D, 50304]` BF16 in a single Triton pass (`sampled_densify2`, `BLOCK_R=64, BLOCK_V=128, num_warps=8`).

Compared against narrower `3 × 16,384 @ P = 8,192` (`tail_w = 14.71`), doubling the tail sample halves `tail_w` (`7.1875`) and wins **6 / 6 paired seeds by `-1.29 mnats`** (`t = -5.38, p = 0.0014`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/nanogpt-chunking-win-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="img/nanogpt-chunking-win-light.png">
  <img alt="Paired 6-seed comparison showing 2x24,576 @ P=12,288 beating 3x16,384 @ P=8,192 on 6/6 seeds by -1.29 mnats" src="img/nanogpt-chunking-win-dark.png">
</picture>

### 2. Stage-4-Only Linear LR Cooldown (`0.30 → 0.18`)
**File:** `track_1_short/schedule.py`

Keeping `LR_FLOOR = 0.30` untouched through Stage 3 (while the model absorbs exact 50,304-class softmax gradients) and linearly decaying `0.30 → 0.18` strictly over the 20 untied batch-8 Stage-4 extension steps gives **`-0.48 mnats`** (`3.27785 → 3.27737` paired on seed 0) at **`0 ms`** cost.

### 3. Six `1×H100`-Verified Zero-Loss Kernel Speedups
1. **Fused transpose-densify (`sampled_densify_t`, `perf/kernels/sampled_cross_entropy.py`):** Fuses `[P, D]` fp32 → `[D, V]` bf16 in one Triton pass (`BLOCK_R=64, BLOCK_V=128, num_warps=8, num_stages=3`), reading coalesced along `D` and writing coalesced along `V`. Eliminates both the `[D, P]` buffer and `transpose_copy` on all 565 sampled-head steps (`sampled_head_wg_densify`).
2. **Fused negative + `<copy>` + counter advance (`_negative_copy_add` / `_copy_add_advance`, `perf/kernels/sampled_head.py`):** Reads `X` once instead of twice for exact negative targets and `<copy>` column accumulation, skips dead `PPOS` random HBM loads via a uniform CTA predicate (`tl.load(PW) > 0.0`) on Stages 2–3 where `prefix_weight == 0`, and folds the standalone `_advance[(1,)]` counter launch (`BT=32, BD=128, num_warps=2`).
3. **Asymmetric `cplm_copy` tiles (`perf/kernels/cplm.py`):** Widens the inner key tile to `(BM=64, BN=128, num_warps=4, num_stages=2)` for copy-pointer forward and `dQ` backward, while keeping `(BM=64, BN=64, num_warps=4, num_stages=3)` for `dK` backward to preserve grid parallelism.
4. **MoE Triton tuning (`perf/kernels/moe_mlp.py`):** Drops `DISPATCH_BLOCK` from `1024 → 256` (with a power-of-2 fallback guarding `num_blocks <= 512`) and increases `_grad_gather_quant_kernel` and `_dx_combine_kernel` from `num_warps=4 → 8` (bit-exact).
5. **Wide sequential `qkv_rope` backward (`_qkv_norm_rope_pack_fp8_backward_wide_kernel`, `perf/kernels/qkv_rope.py`):** For `qk_dim = 128` layers (layers 3 and 10), executing Q → K → V sequentially inside each `BLOCK_T = 32` tile cuts live registers in half so 4 warps run at higher occupancy without local-memory spills, with bit-identical FP8 outputs.
6. **ANVIL `moe_bank` fused persistent TMA path (`optim/anvil.py`):** Changing `split_baddbmm = chunk_shape[-2] > SPLIT_BADDBMM_MIN_ROWS` to `>=` (`1024 >= 1024` → `True`) routes the `1024 × 768` MoE bank through the fused persistent TMA Triton kernel `gemm_xb_add(X, B, C, a)` instead of cuBLAS `baddbmm` + defensive `X → C` copies across all four Newton–Schulz iterations (~20 ms saved per run).

### 4. Systems & Overlap Stack (`PR #415` & `PR #383`)
- **`_gather_dual_fp8_kernel` (`sampled_softmax.py`, `PR #415` `unnir`):** Single-pass Triton gather emitting both `(P, D)` and `(D, P)` FP8 E4M3 candidate weight views simultaneously.
- **`ASYNC_SSMAX` (`model/gpt.py`, `PR #415`):** 16-slot pinned host ring buffer for zero-sync async H2D updates of address-stable CUDA-graph SSMax window caps.
- **`SHARDED_TAIL_SHIP` + `POST_OVERLAP` (`tail_average.py`, `train_gpt.py`, `PR #415`):** Computes pre/post squared norms on each rank's 1/8 shard, rescales shards on GPU with zero host-device sync, and overlaps asynchronous `all_gather_into_tensor` calls with canonical mask collection.
- **`RANK0_CANON_MASK` + bit-packed `uint8` build (`canonical_mask.py`, `canonical_mask_build.py`, `PR #383` `rndm-jpg` & `PR #415`):** Accumulates the canonical BPE mask directly in bit-packed `uint8` (removing the 2.53 GB dense bool array) on rank 0 and broadcasts asynchronously to ranks 1–7.
- **`FAST_YARN` (`model/attention.py`, `PR #415`):** Fused Triton kernel (`_yarn_build_rows_kernel`) for rotary `cos`/`sin` table updates on attention-window transitions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/nanogpt-stage-timing-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="img/nanogpt-stage-timing-light.png">
  <img alt="Same-node stage-by-stage timing breakdown versus live PR #414" src="img/nanogpt-stage-timing-dark.png">
</picture>

---

## Certified Logs (`Modal App ap-2O6Z8TDPBSmifpyGnuVUnU`)

Full machine-readable logs: [`results/cert_final_certified.json`](results/cert_final_certified.json).

### Interleaved Standalone Pairs (Identical `8×H100` Node)

| Pair | Speed Delta vs. `PR #414` | `PR #414` Loss | This Record Loss | Loss Delta |
|---|---:|---:|---:|---:|
| Pair 0 | **`-429 ms`** | `3.2791` | **`3.2781`** | `-1.00 mnats` |
| Pair 1 | **`-400 ms`** | `3.2786` | **`3.2783`** | `-0.30 mnats` |
| **Mean (`Welch p = 0.0366`)** | **`-414.5 ms`** | **`3.27885`** | **`3.27820`** | **`-0.65 mnats`** |

### Phase 1 — `n = 12` Fresh Held-Out Seeds (`100..111`, 12/12 `< 3.28`)

| Seed | `val_loss` | Margin Below 3.28 | Seed | `val_loss` | Margin Below 3.28 |
|---:|---:|---:|---:|---:|---:|
| 100 | `3.27769` | `-2.31 mnats` | 106 | `3.27745` | `-2.55 mnats` |
| 101 | `3.27605` | `-3.95 mnats` | 107 | `3.27872` | `-1.28 mnats` |
| 102 | `3.27851` | `-1.49 mnats` | 108 | `3.27623` | `-3.77 mnats` |
| 103 | `3.27572` | `-4.28 mnats` | 109 | `3.27804` | `-1.96 mnats` |
| 104 | `3.27611` | `-3.89 mnats` | 110 | `3.27871` | `-1.29 mnats` |
| 105 | `3.27680` | `-3.20 mnats` | 111 | `3.27826` | `-1.74 mnats` |

---

## Attribution & License

Built directly on [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt) (`PR #414`, MIT License — original upstream README preserved in [`UPSTREAM_README.md`](UPSTREAM_README.md)), building upon:
- **`PR #379` / `#382` / `#407`** (`NathanGodey` et al.): Copy-Pointer Language Model (CPLM) and sampled head `dW`.
- **`PR #383`** (`rndm-jpg`): Bit-packed `uint8` canonical mask builder.
- **`PR #403`** (`x4ahmed`): Stratified exact-head + uniform-tail sampled softmax formulation.
- **`PR #409`**: ANVIL optimizer and centered mask-aware SSMax.
- **`PR #415`** (`unnir`): Fused dual-FP8 gather, async SSMax ring buffer, sharded tail-average shipping, rank-0 canonical mask broadcast, post-step overlap, and Triton YaRN builder.

Released under the [MIT License](LICENSE).
