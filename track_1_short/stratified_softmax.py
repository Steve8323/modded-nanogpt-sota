"""Stratified candidate sets for wide sampled-softmax steps, adapted to CPLM with 256-entry LUT layout.

Builds on PR #403 (x4ahmed) and PR #379/#407 (CPLM):
  - Each 49,152-row Stage-2 microbatch splits into 3 chunks of 16,384 rows at width P = 8,192.
  - Each chunk puts ALL exact classes first in [0 .. num_exact - 1] (num_exact % 8 == 0: every chunk target,
    COPY_TOKEN_ID = 50257, plus the highest-frequency tokens seen so far via O(V) argpartition) and ALL
    tail classes second in [num_exact .. 8191] drawn uniformly without replacement at weight
    tail_w = (V - num_exact) / num_tail.
  - Because exact and tail classes occupy contiguous 8-aligned column ranges, the CUDA 256-entry LUT CE
    kernel needs only 2 scalar floats per chunk (num_exact, tail_w) instead of an 8,192-float col_logw
    array, keeping full 256-entry LUT throughput with zero extra HBM reads.

Env toggles:
  STRATIFIED_MODE=0: disabled (stock PR #414 sets)
  STRATIFIED_MODE=1: replace P=24576 only (last third of Stage 2, ~126 steps)
  STRATIFIED_MODE=2: replace P=14336 and P=24576 (all of Stage 2, ~375 steps; default)
"""
import os

import numpy as np

from track_1_short.config import COPY_TOKEN_ID

MODE = int(os.environ.get("STRATIFIED_MODE", "1"))
STAGE2_FRAC = float(os.environ.get("STRATIFIED_STAGE2_FRAC", "0.0"))  # >0 overrides Stage-2 tail fraction (e.g. 0.50)
ENABLED = (MODE > 0) or (STAGE2_FRAC > 0.0)
REPLACED_COUNTS = frozenset({24576} if MODE == 1 else ({14336, 24576} if MODE >= 2 else ()))
EXACT_IDS = int(os.environ.get("STRATIFIED_EXACT_IDS", "6144"))
TAIL_W_SCALE = float(os.environ.get("STRATIFIED_TAIL_W_SCALE", "1.0"))
WIDTH = int(os.environ.get("STRATIFIED_WIDTH", "12288"))  # 2 x 24576 chunks @ P=12288 (exact=6144, tail=6144, tail_w=7.19)
TAIL_IDS = WIDTH - EXACT_IDS
CHUNK_ROWS = int(os.environ.get("STRATIFIED_CHUNK_ROWS", "24576"))
MIN_TAIL_IDS = 256
TAIL_SEED = 20011


def stratified_counts(record_counts: list[int], stage2_bounds: tuple[int, int] | None = None,
                      stage2_frac: float | None = None) -> list[int]:
    """The run's candidate count per step: WIDTH where replaced by MODE or STAGE2_FRAC."""
    frac = STAGE2_FRAC if stage2_frac is None else stage2_frac
    if not (ENABLED or frac > 0.0):
        return list(record_counts)
    assert WIDTH not in record_counts, f"{WIDTH} is already a record candidate count"
    if frac > 0.0 and stage2_bounds is not None:
        s2_start, s2_end = stage2_bounds
        cut = s2_end - int(round((s2_end - s2_start) * frac))
        return [WIDTH if (s2_start <= s < s2_end and s >= cut) else count
                for s, count in enumerate(record_counts)]
    return [WIDTH if count in REPLACED_COUNTS else count for count in record_counts]


class StratifiedBuilder:
    """Host build of a step's exact-first stratified sets. Scratch is reused, so one build runs at a time."""

    def __init__(self, vocab_size: int, max_rows: int, rank: int,
                 exact_ids: int = EXACT_IDS, tail_w_scale: float = TAIL_W_SCALE):
        assert max_rows % CHUNK_ROWS == 0
        self.vocab_size = V = vocab_size
        self.rank = rank
        self.exact_ids = exact_ids
        self.tail_w_scale = tail_w_scale
        max_chunks = max_rows // CHUNK_ROWS
        self.counts = np.zeros(V, dtype=np.int64)
        self.mark = np.zeros(V + 1, dtype=bool)
        self.pos = np.empty(V + 1, dtype=np.int64)
        self.pos[V] = -1
        self.arange = np.arange(WIDTH, dtype=np.int64)
        self.candidates = np.empty(max_chunks * WIDTH, dtype=np.int64)
        self.tail_meta = np.empty((max_chunks, 2), dtype=np.float32)  # [chunks, (num_exact, tail_w)]
        self.target_pos, self.prefix_pos = np.empty((2, max_rows), dtype=np.int64)
        self.reset()

    def reset(self):
        self.counts.fill(0)
        self.rng = np.random.Generator(np.random.PCG64([TAIL_SEED, self.rank]))
        self.grown_chunks = 0

    def observe(self, targets: np.ndarray):
        """Count a step's targets. Called for every sampled step, after its set is built."""
        self.counts += np.bincount(targets, minlength=self.vocab_size)

    def build(self, targets: np.ndarray, prefix_table: np.ndarray | None):
        """Return (candidates, target_pos, prefix_pos, tail_meta) for one microbatch; views into scratch."""
        V, mark, pos = self.vocab_size, self.mark, self.pos
        T = targets.shape[0]
        assert T % CHUNK_ROWS == 0, f"{T} rows is not a whole number of {CHUNK_ROWS}-row chunks"
        chunks = T // CHUNK_ROWS
        # Top WIDTH tokens by frequency contain at least (WIDTH - num_targets) >= (num_exact - num_targets)
        # unmarked tokens, so O(V) argpartition + O(WIDTH log WIDTH) sort matches full argsort exactly (~5x faster).
        neg_counts = -self.counts
        pool = np.argpartition(neg_counts, WIDTH)[:WIDTH]
        order = pool[np.argsort(neg_counts[pool], kind="stable")]
        for k in range(chunks):
            rows = slice(k * CHUNK_ROWS, (k + 1) * CHUNK_ROWS)
            chunk_targets = targets[rows]
            mark.fill(False)
            mark[chunk_targets] = True
            mark[COPY_TOKEN_ID] = True  # CPLM <copy> gate is ALWAYS exact (col < num_exact)
            num_targets = int(np.count_nonzero(mark[:V]))
            # Round num_exact up to a multiple of 8 so every 8-byte vectorized load in the LUT CE kernel
            # is 100% exact or 100% tail with zero per-lane branch.
            num_exact = ((max(self.exact_ids, num_targets) + 7) // 8) * 8
            num_tail = WIDTH - num_exact
            assert num_tail >= MIN_TAIL_IDS, f"{num_targets} distinct targets leave a tail of {num_tail}"
            self.grown_chunks += num_targets > self.exact_ids
            if num_exact != num_targets:
                need = num_exact - num_targets
                mark[order[~mark[order]][:need]] = True
            exact_ids = np.flatnonzero(mark[:V])
            rest = np.flatnonzero(~mark[:V])
            tail_ids = self.rng.choice(rest, size=num_tail, replace=False)
            self.candidates[k * WIDTH:k * WIDTH + num_exact] = exact_ids
            self.candidates[k * WIDTH + num_exact:(k + 1) * WIDTH] = tail_ids
            self.tail_meta[k, 0] = np.float32(num_exact)
            self.tail_meta[k, 1] = np.float32(max(1.0, (rest.size / num_tail) * self.tail_w_scale))
            # Only exact_ids are indexed in pos: every target is exact, and tail prefix targets stay -1 (no-op).
            pos[:V].fill(-1)
            pos[exact_ids] = self.arange[:num_exact]
            np.take(pos, chunk_targets, out=self.target_pos[rows])
            if prefix_table is not None:
                np.take(pos, np.take(prefix_table, chunk_targets), out=self.prefix_pos[rows])
        prefix_pos = None if prefix_table is None else self.prefix_pos[:T]
        return self.candidates[:chunks * WIDTH], self.target_pos[:T], prefix_pos, self.tail_meta[:chunks]
