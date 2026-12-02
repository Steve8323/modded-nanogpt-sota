"""Sampled softmax + Stratified sampled softmax (PR #403 adapted to CPLM) + Fused dual-FP8 gather (PR #415).

Schedule (record #360 / PR #407): P = 10240 through stages 0 and 1, then stage 2 ramps
14336 -> 14336 -> 24576 in equal thirds; stage 3 taper and stage 4 extension run full softmax.
When STRATIFIED_MODE=1, P=24576 is replaced by 3x16384-row stratified chunks at width P=8192.
When STRATIFIED_MODE=2 (default), both P=14336 and P=24576 (all of Stage 2) use stratified width P=8192.
"""
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor

from track_1_short.config import COPY_TOKEN_ID
from track_1_short.perf.kernels.transpose import transpose_copy
from track_1_short.perf.sampled_softmax_overlap import CandidateStaging, StagedCandidates
from track_1_short.schedule import TrainingSchedule
from track_1_short.stratified_softmax import (
    CHUNK_ROWS,
    ENABLED as STRATIFIED_ENABLED,
    EXACT_IDS as STRATIFIED_EXACT_IDS,
    MODE as STRATIFIED_MODE,
    TAIL_W_SCALE as STRATIFIED_TAIL_W_SCALE,
    WIDTH as STRATIFIED_WIDTH,
    StratifiedBuilder,
    stratified_counts,
)

FUSED_DUAL_GATHER = os.environ.get("FUSED_DUAL_GATHER", "1") != "0"

CANDIDATES_BY_STAGE = {
    0: (10240,),
    1: (10240,),
    2: (14336, 14336, 24576),
}
ALL_CANDIDATE_COUNTS = tuple(sorted({p for counts in CANDIDATES_BY_STAGE.values() for p in counts}))
NEGATIVE_STRIDE = 20011


@triton.jit
def _gather_dual_fp8_kernel(SRC, CAND, ROWS, ROWS_T, P, D, src_stride_v,
                            BLOCK_P: tl.constexpr, BLOCK_D: tl.constexpr):
    """Fused gather + dual layout emission (PR #415, unnir): writes both (P, D) and (D, P) e4m3 views in one pass."""
    pid_p = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mp = offs_p < P
    md = offs_d < D
    c = tl.load(CAND + offs_p, mask=mp, other=0).to(tl.int64)
    tile = tl.load(SRC + c[:, None] * src_stride_v + offs_d[None, :], mask=mp[:, None] & md[None, :], other=0)
    tl.store(ROWS + offs_p[:, None].to(tl.int64) * D + offs_d[None, :], tile, mask=mp[:, None] & md[None, :])
    tl.store(ROWS_T + offs_d[:, None].to(tl.int64) * P + offs_p[None, :], tl.trans(tile), mask=md[:, None] & mp[None, :])


def _stage_index(schedule: TrainingSchedule, step: int) -> int:
    """Index of `step`'s stage; the final step (total_steps, validation only) counts as the last stage."""
    return next((i for i, (_, end) in enumerate(schedule.boundaries) if step < end), len(schedule.boundaries) - 1)


def candidate_count_at(schedule: TrainingSchedule, step: int) -> int:
    """Candidate count P for `step`; 0 means the full softmax."""
    stage_index = _stage_index(schedule, step)
    counts = CANDIDATES_BY_STAGE.get(stage_index)
    if counts is None:
        return 0
    start, end = schedule.boundaries[stage_index]
    return counts[(step - start) * len(counts) // (end - start)]


@dataclass(slots=True)
class SampledLoss:
    """What the training loss reads to run over a candidate set; one object per P, reused every step."""
    rows: Tensor        # (P, D) e4m3: lm_head rows of the candidates
    rows_t: Tensor      # (D, P) e4m3: the same rows transposed, the backward's operand
    target_pos: Tensor  # (T_max,) int64: position in C of each token's target (first T rows are live)
    prefix_pos: Tensor  # (T_max,) int64: position in C of each token's prefix target, -1 if absent
    vocab_pos: Tensor   # (V,) int32: position in C of each class, -1 if not a candidate

    @property
    def width(self) -> int:
        return self.rows.shape[0]

    def named_tensors(self):
        return (
            ("rows", self.rows),
            ("rows_t", self.rows_t),
            ("target_pos", self.target_pos),
            ("prefix_pos", self.prefix_pos),
            ("vocab_pos", self.vocab_pos),
        )


@dataclass(slots=True)
class ChunkedSampledLoss:
    """Chunked exact-first stratified candidate sets (3 x 16384 rows at width P=8192)."""
    slabs: tuple[Tensor, ...]  # (rows_0, rows_t_0, vocab_pos_0, rows_1, ...)
    target_pos: Tensor         # (T_max,) int64
    prefix_pos: Tensor         # (T_max,) int64
    tail_meta: Tensor          # (chunks, 2) fp32: [num_exact, tail_w] per chunk
    chunks: int
    width: int

    def named_tensors(self):
        out = [("target_pos", self.target_pos), ("prefix_pos", self.prefix_pos), ("tail_meta", self.tail_meta)]
        for k in range(self.chunks):
            out.append((f"rows_{k}", self.slabs[3 * k]))
            out.append((f"rows_t_{k}", self.slabs[3 * k + 1]))
            out.append((f"vocab_pos_{k}", self.slabs[3 * k + 2]))
        return tuple(out)


class CandidateBuilder:
    """Host half of the candidate build: numpy only, no device work, so it can run on a worker thread."""

    def __init__(self, vocab_size: int, max_candidates: int, max_rows: int):
        assert math.gcd(NEGATIVE_STRIDE, vocab_size) == 1
        self.vocab_size = V = vocab_size
        self.mark = np.zeros(V + 1, dtype=bool)
        self.mark_u8 = self.mark.view(np.uint8)
        self.pos = np.empty(V + 1, dtype=np.int64)
        self.pos[V] = -1
        self.arange = np.arange(max_candidates, dtype=np.int64)
        self.prefix_targets, self.target_pos, self.prefix_pos = np.empty((3, max_rows), dtype=np.int64)
        sweep = (NEGATIVE_STRIDE * np.arange(V, dtype=np.int64)) % V
        self.sweep = np.concatenate((sweep, sweep))
        self.sweep_offset = 0

    def reset(self, rank: int, world_size: int):
        self.sweep_offset = (self.vocab_size * rank) // world_size

    def _negatives(self, need: int) -> np.ndarray:
        V, mark = self.vocab_size, self.mark
        draw = min(V, int(need * 1.7) + 256)
        idx = self.sweep[self.sweep_offset:self.sweep_offset + draw]
        self.sweep_offset = (self.sweep_offset + draw) % V
        idx = idx[~mark[idx]]
        if idx.size >= need:
            return idx[:need]
        free = np.flatnonzero(~mark[:V])
        assert free.size >= need, f"only {free.size} free classes for {need}"
        return free[::max(1, free.size // need)][:need]

    def build(self, P: int, targets: np.ndarray, prefix_table: np.ndarray | None):
        V, mark, pos, T = self.vocab_size, self.mark, self.pos, targets.shape[0]
        mark.fill(False)
        mark[targets] = True
        mark[COPY_TOKEN_ID] = True
        num_targets = int(np.count_nonzero(mark[:V]))
        assert num_targets <= P, f"{num_targets} always-included classes (targets and <copy>) > P={P}"
        if num_targets != P:
            self.mark_u8[self._negatives(P - num_targets)] = 1
        candidates = np.flatnonzero(mark[:V])
        pos[:V].fill(-1)
        pos[candidates] = self.arange[:P]
        target_pos = self.target_pos[:T]
        np.take(pos, targets, out=target_pos)
        if prefix_table is None:
            return candidates, target_pos, None
        prefix_targets, prefix_pos = self.prefix_targets[:T], self.prefix_pos[:T]
        np.take(prefix_table, targets, out=prefix_targets)
        np.take(pos, prefix_targets, out=prefix_pos)
        return candidates, target_pos, prefix_pos


class SampledSoftmax:
    """Per-step candidate sets for the training loss: host build, upload, and the lm_head row gather."""

    def __init__(self, schedule: TrainingSchedule, vocab_size: int, model_dim: int, max_rows: int,
                 rank: int, world_size: int, device: torch.device):
        self.schedule = schedule
        self.rank, self.world_size = rank, world_size
        record_counts = [candidate_count_at(schedule, s) for s in range(schedule.total_steps + 1)]
        self.counts = stratified_counts(record_counts, stage2_bounds=schedule.boundaries[2])
        self.stratified_steps = {s for s, (rc, c) in enumerate(zip(record_counts, self.counts)) if rc != c}
        p_values = sorted(set(self.counts) - {0})
        assert p_values
        max_p = max(p_values)
        chunks = max_rows // CHUNK_ROWS
        max_cand = max(max_p, chunks * STRATIFIED_WIDTH if self.stratified_steps else 0)
        self.builder = CandidateBuilder(vocab_size, max_p, max_rows)
        self.stratified = StratifiedBuilder(vocab_size, max_rows, rank) if self.stratified_steps else None
        self.staging = CandidateStaging(max_candidates=max_cand, max_rows=max_rows, device=device,
                                        max_meta_chunks=max(4, chunks))
        self.prefix_table = None

        self.candidates = torch.zeros(max_cand, dtype=torch.int64, device=device)
        target_pos = torch.zeros(max_rows, dtype=torch.int64, device=device)
        prefix_pos = torch.full((max_rows,), -1, dtype=torch.int64, device=device)
        vocab_pos = torch.empty(vocab_size, dtype=torch.int32, device=device)
        self.arange = torch.arange(max_p, dtype=torch.int32, device=device)
        e4m3 = torch.float8_e4m3fn
        self.loss_inputs = {}
        for p in p_values:
            if p == STRATIFIED_WIDTH and self.stratified_steps:
                slabs = []
                for _ in range(chunks):
                    slabs.extend((
                        torch.zeros(p, model_dim, dtype=e4m3, device=device),
                        torch.zeros(model_dim, p, dtype=e4m3, device=device),
                        torch.full((vocab_size,), -1, dtype=torch.int32, device=device),
                    ))
                tail_meta = torch.tensor([[float(p), 1.0]] * chunks, dtype=torch.float32, device=device)
                self.loss_inputs[p] = ChunkedSampledLoss(
                    slabs=tuple(slabs), target_pos=target_pos, prefix_pos=prefix_pos,
                    tail_meta=tail_meta, chunks=chunks, width=p,
                )
            else:
                self.loss_inputs[p] = SampledLoss(
                    rows=torch.zeros(p, model_dim, dtype=e4m3, device=device),
                    rows_t=torch.zeros(model_dim, p, dtype=e4m3, device=device),
                    target_pos=target_pos, prefix_pos=prefix_pos, vocab_pos=vocab_pos,
                )
        self.reset()

    def describe(self) -> str:
        ex = self.stratified.exact_ids if self.stratified is not None else 0
        tws = self.stratified.tail_w_scale if self.stratified is not None else 1.0
        return (f"[sampled-softmax] stratified_mode={STRATIFIED_MODE} ({len(self.stratified_steps)} steps at "
                f"P={STRATIFIED_WIDTH}, exact={ex}, tail_w_scale={tws:.2f}, fused_dual_gather={int(FUSED_DUAL_GATHER)})")

    def reconfigure(self, schedule: TrainingSchedule, stage2_frac: float | None = None,
                    exact_ids: int | None = None, tail_w_scale: float | None = None):
        """Reconfigure step schedule & stratified builder in place without reallocating any baked GPU buffers."""
        self.schedule = schedule
        record_counts = [candidate_count_at(schedule, s) for s in range(schedule.total_steps + 1)]
        self.counts = stratified_counts(record_counts, stage2_bounds=schedule.boundaries[2], stage2_frac=stage2_frac)
        self.stratified_steps = {s for s, (rc, c) in enumerate(zip(record_counts, self.counts)) if rc != c}
        live_ps = set(self.counts) - {0}
        assert live_ps <= set(self.loss_inputs), f"reconfigure needs uncaptured P values: {live_ps - set(self.loss_inputs)}"
        if self.stratified is not None:
            self.stratified.exact_ids = STRATIFIED_EXACT_IDS if exact_ids is None else int(exact_ids)
            self.stratified.tail_w_scale = STRATIFIED_TAIL_W_SCALE if tail_w_scale is None else float(tail_w_scale)
        self.reset()

    def reset(self):
        self.builder.reset(self.rank, self.world_size)
        if self.stratified is not None:
            self.stratified.reset()
        self.staging.reset()
        self.uploaded: tuple[int, StagedCandidates] | None = None

    def set_prefix_table(self, prefix_table: np.ndarray):
        self.prefix_table = prefix_table

    def count_change_steps(self) -> list[int]:
        return [s for s in range(1, len(self.counts)) if self.counts[s] != self.counts[s - 1]]

    def assert_warmup_covers(self, warmup_steps):
        key = lambda s: (self.counts[s], _stage_index(self.schedule, s))
        missing = {key(s) for s in range(self.schedule.total_steps)} - {key(s) for s in warmup_steps}
        assert not missing, f"warmup never compiles (P, stage) {sorted(missing)}"

    def _stage(self, step: int, targets: np.ndarray) -> StagedCandidates:
        if step in self.stratified_steps:
            staged = self.staging.fill_slot(*self.stratified.build(targets, self.prefix_table))
        else:
            candidates, target_pos, prefix_pos = self.builder.build(self.counts[step], targets, self.prefix_table)
            staged = self.staging.fill_slot(candidates, target_pos, prefix_pos)
        if self.stratified is not None:
            self.stratified.observe(targets)
        return staged

    def prefetch(self, step: int, targets_cpu: Tensor):
        if self.counts[step]:
            self.staging.submit(step, self._stage, step, targets_cpu.numpy())

    def upload(self, step: int, targets_cpu: Tensor):
        assert self.uploaded is None, "the previous upload was never gathered"
        P = self.counts[step]
        if not P:
            return
        staged = self.staging.take(step)
        if staged is None:
            staged = self._stage(step, targets_cpu.numpy())
        inputs = self.loss_inputs[P]
        tail_meta = inputs.tail_meta if isinstance(inputs, ChunkedSampledLoss) else None
        self.staging.upload(staged, self.candidates, inputs.target_pos, inputs.prefix_pos, tail_meta)
        self.uploaded = (step, staged)

    def gather(self, step: int, lm_head_f8_col: Tensor) -> SampledLoss | ChunkedSampledLoss | None:
        P = self.counts[step]
        if not P:
            return None
        uploaded_step, staged = self.uploaded
        self.uploaded = None
        assert uploaded_step == step, f"uploaded step {uploaded_step}, gathering step {step}"
        inputs = self.loss_inputs[P]
        self.staging.wait_uploaded(staged)
        if isinstance(inputs, ChunkedSampledLoss):
            for k in range(inputs.chunks):
                rows, rows_t, vocab_pos = inputs.slabs[3 * k:3 * k + 3]
                self._gather_rows(lm_head_f8_col, self.candidates[k * P:(k + 1) * P], rows, rows_t, vocab_pos)
        else:
            self._gather_rows(lm_head_f8_col, self.candidates[:P], inputs.rows, inputs.rows_t, inputs.vocab_pos)
        return inputs

    def mark_readers_done(self):
        self.staging.mark_readers_done()

    def _gather_rows(self, lm_head_f8_col: Tensor, cand: Tensor, rows: Tensor, rows_t: Tensor, vocab_pos: Tensor):
        P = cand.numel()
        src = lm_head_f8_col.T.view(torch.uint8)
        rows_u8 = rows.view(torch.uint8)
        rows_t_u8 = rows_t.view(torch.uint8)
        if FUSED_DUAL_GATHER:
            D = src.shape[1]
            _gather_dual_fp8_kernel[(triton.cdiv(P, 128), triton.cdiv(D, 128))](
                src, cand, rows_u8, rows_t_u8, P, D, src.stride(0),
                BLOCK_P=128, BLOCK_D=128, num_warps=8, num_stages=2,
            )
        else:
            torch.index_select(src, 0, cand, out=rows_u8)
            transpose_copy(rows_u8, rows_t_u8)
        vocab_pos.fill_(-1)
        vocab_pos.index_copy_(0, cand, self.arange[:P])
