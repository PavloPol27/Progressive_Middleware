#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shuffle-Quality Simulation for Middleware Algorithms (A1–A5)

Implements five shuffling strategies on a small-N synthetic dataset to
build empirical bias matrices M, compute quality metrics (TVD, Q, KS, KL,
coverage), and visualize results. Supports single-file and multi-file
(12-shard, round-robin) arrival models. Default parameters follow Pavlo's
spec (N=1000, chunk size c=5; with easy toggle to c=2).

Algorithms:
    A1: In-chunk Shuffle
    A2: Window Chunk-Order Shuffle (optional per-run in-chunk reshuffle)
    A3: Window Concatenation Shuffle (Time-Windowed)
    A4: Sliding Buffer Shuffle (chunk-wise)
    A5: Sliding Buffer Shuffle (row-wise)

"""
from __future__ import annotations

import math
import random
import heapq
from dataclasses import dataclass
from typing import Callable, Iterable, List, Tuple, Dict, Optional
import seaborn as sns

import numpy as np
import matplotlib.pyplot as plt

# ================================================================
# RNG Utilities (single numpy Generator + mirrored random module)
# ================================================================

class RNG:
    """Unified RNG that wraps NumPy's Generator and Python's random.
    Ensures reproducibility across NumPy ops and Python's random.
    """
    def __init__(self, seed: Optional[int] = None):
        self._g = np.random.default_rng(seed)
        if seed is not None:
            random.seed(seed)

    # NumPy-like
    def integers(self, low: int, high: Optional[int] = None) -> int:
        return int(self._g.integers(low, high))

    def choice(self, a, size=None, replace=True, p=None):
        return self._g.choice(a, size=size, replace=replace, p=p)

    def permutation(self, n_or_arr):
        return self._g.permutation(n_or_arr)

    def shuffle_list_inplace(self, L: List):
        idx = self._g.permutation(len(L))
        L[:] = [L[i] for i in idx]

    # Python-random-like
    def randrange(self, n: int) -> int:
        return int(self._g.integers(0, n))


def _sample_pct_gaussian(rng, lo: float, hi: float, *,
                        sigma_ratio: float = 1.0/6.0,
                        max_tries: int = 8) -> float:
    """
    Sample a percentage in [lo, hi] from a truncated normal.
    mean = (lo+hi)/2; sigma = (hi-lo)*sigma_ratio.
    With sigma_ratio=1/6, ~99.7% of mass lies inside [lo, hi].
    """
    assert 0.0 <= lo < hi <= 1.0
    mu = 0.5 * (lo + hi)
    sigma = max(1e-12, (hi - lo) * sigma_ratio)

    # derive a fresh seed from your RNG for reproducibility
    seed = int(rng.integers(2**32 - 1))
    g = np.random.default_rng(seed)

    x = float(g.normal(mu, sigma))
    for _ in range(max_tries):
        if lo <= x <= hi:
            return x
        x = float(g.normal(mu, sigma))
    return float(np.clip(x, lo, hi))


def _to_multiple_of_le(val: int, base: int, *,
                    min_val: int = 0, max_val: int | None = None) -> int:
    """Floor `val` to the nearest <= multiple of `base`, bounded to [min_val, max_val]."""
    if base <= 0:
        return int(np.clip(val, min_val, max_val if max_val is not None else val))
    floored = (val // base) * base
    if floored < min_val:
        floored = ((min_val + base - 1) // base) * base
    if max_val is not None and floored > max_val:
        floored = (max_val // base) * base
    return floored

# ================================================================
# Dataset / Arrival Generators
# ================================================================

def split_counts(total: int, parts: int) -> List[int]:
    """Split `total` into `parts` nearly equal integers that sum to total."""
    base = total // parts
    rem = total % parts
    return [base + (1 if i < rem else 0) for i in range(parts)]

# ---- Row-level arrivals ----

def rows_single_file(N: int) -> List[int]:
    """Rows 1..N in order (single-file)."""
    return list(range(1, N + 1))


def rows_multifile_rr(N: int, F: int = 12) -> List[int]:
    """Row-level round-robin across F shards (files)."""
    sizes = split_counts(N, F)
    per_file_rows: List[List[int]] = []
    start = 1
    for sz in sizes:
        per_file_rows.append(list(range(start, start + sz)))
        start += sz

    # Round-robin over per-file *rows*
    out: List[int] = []
    idx = [0] * F
    remain = sum(sizes)
    while remain > 0:
        for f in range(F):
            if idx[f] < len(per_file_rows[f]):
                out.append(per_file_rows[f][idx[f]])
                idx[f] += 1
                remain -= 1
    return out

# ---- Chunk-level arrivals ----

def chunkify(rows: List[int], c: int) -> List[List[int]]:
    return [rows[i:i + c] for i in range(0, len(rows), c)]


def chunks_single_file(N: int, c: int) -> List[List[int]]:
    return chunkify(rows_single_file(N), c)


def chunks_multifile_rr(N: int, c: int, F: int = 12) -> List[List[int]]:
    """Chunk-level round-robin across F files (each file internally ordered)."""
    sizes = split_counts(N, F)
    per_file_chunks: List[List[List[int]]] = []
    start = 1
    for sz in sizes:
        rows = list(range(start, start + sz))
        per_file_chunks.append(chunkify(rows, c))
        start += sz

    # Round-robin over per-file *chunks*
    out: List[List[int]] = []
    idx = [0] * F
    still = True
    while still:
        still = False
        for f in range(F):
            if idx[f] < len(per_file_chunks[f]):
                out.append(per_file_chunks[f][idx[f]])
                idx[f] += 1
                still = True
    return out

def _pick_uniform_in_range(L: int,
                        rng: RNG,
                        pick_range: tuple[int, int] | None = None,
                        pick_frac: tuple[float, float] | None = None) -> int:
    """
    Return a uniform index in [lo, hi] within a buffer of length L.
    pick_range = (lo, hi) absolute indices (inclusive).
    pick_frac  = (flo, fhi) fractions in [0,1] mapped to indices.
    If both None, defaults to [0, L-1].
    """
    if L <= 0:
        raise ValueError("Buffer length must be > 0")

    if pick_frac is not None:
        flo, fhi = pick_frac
        lo = int(np.floor(max(0.0, min(1.0, flo)) * L))
        hi = int(np.floor(max(0.0, min(1.0, fhi)) * L)) - 1
    elif pick_range is not None:
        lo, hi = pick_range
    else:
        lo, hi = 0, L - 1

    # normalize / clamp
    if lo > hi:
        lo, hi = hi, lo
    lo = max(0, lo)
    hi = min(L - 1, hi)

    return int(rng.integers(lo, hi + 1)) 

# ================================================================
# Metrics
# ================================================================

def build_M_from_runs(permutations: List[List[int]], N: int) -> np.ndarray:
    """Build empirical matrix M[i,j] from a list of permutations of 1..N."""
    T = len(permutations)
    counts = np.zeros((N, N), dtype=np.int64)
    for out in permutations:
        # out[j] = original row id at final position j (0-based later)
        for pos, rid in enumerate(out):
            counts[rid - 1, pos] += 1
    M = counts / float(T)
    return M


def compute_metrics(M: np.ndarray) -> Dict[str, float]:
    """Compute D_TVD, Q, D_KS, Q_KS, D_KL, coverage."""
    N = M.shape[0]
    U = np.full_like(M, 1.0 / N, dtype=float)

    # Total Variation Distance
    D_TVD = (0.5 / N) * np.abs(M - U).sum()
    Q = 1.0 - D_TVD

    # KS (row-wise, then mean)
    KS_vals = []
    uniform_cdf_row = np.cumsum(U[0])  # same for any row
    for i in range(N):
        empirical_cdf = np.cumsum(M[i])
        KS_vals.append(np.max(np.abs(empirical_cdf - uniform_cdf_row)))
    D_KS = float(np.mean(KS_vals))
    Q_KS = 1.0 - D_KS

    # KL (row-wise, then mean) — guard zeros
    KL_vals = []
    for i in range(N):
        row = M[i]
        mask = row > 0
        KL_vals.append(float((row[mask] * np.log(row[mask] / (1.0 / N))).sum()))
    D_KL = float(np.mean(KL_vals))

    # Coverage: average fraction of positions with M[i,j] > 0
    coverage = float((M > 0).sum(axis=1).mean() / N)

    return {
        "D_TVD": float(D_TVD),
        "Q": float(Q),
        "D_KS": float(D_KS),
        "Q_KS": float(Q_KS),
        "D_KL": float(D_KL),
        "coverage": float(coverage),
    }


class _Fenwick:
    def __init__(self, n: int):
        self.n = n
        self.ft = [0.0] * (n + 1)  # 1-based

    def build(self, arr: List[float]) -> None:
        # arr is 0-based length n
        for i, v in enumerate(arr, 1):
            j = i
            while j <= self.n:
                self.ft[j] += v
                j += j & -j

    def add(self, idx0: int, delta: float) -> None:
        # idx0 is 0-based
        i = idx0 + 1
        while i <= self.n:
            self.ft[i] += delta
            i += i & -i

    def total(self) -> float:
        s = 0.0
        i = self.n
        while i > 0:
            s += self.ft[i]
            i -= i & -i
        return s

    def find_prefix(self, x: float) -> int:
        """
        Return smallest 0-based index i such that prefix_sum(i) > x,
        assuming 0 <= x < total().
        """
        i = 0
        bit = 1 << (self.n.bit_length() - 1)
        while bit:
            t = i + bit
            if t <= self.n and self.ft[t] <= x:
                i = t
                x -= self.ft[t]
            bit >>= 1
        return i  # 0-based

# ================================================================
# Algorithms (single run → permutation of 1..N)
# ================================================================

# ---------- A1: In-chunk Shuffle ----------

def run_A1_in_chunk(N: int, c: int, *,
                    dataset: str = "single",
                    F: int = 12, rng: RNG | None = None) -> List[int]:
    """In-chunk shuffle; chunks emitted in arrival order."""
    rng = rng or RNG()
    if dataset == "single":
        chunks = chunks_single_file(N, c)
    elif dataset == "multifile":
        chunks = chunks_multifile_rr(N, c, F)
    else:
        raise ValueError("dataset must be 'single' or 'multifile'")

    out: List[int] = []
    for ch in chunks:
        # local shuffle
        if len(ch) > 1:
            idx = rng.permutation(len(ch))
            ch = [ch[i] for i in idx]
        out.extend(ch)
    return out

# ---------- A2: Window Chunk-Order Shuffle ----------

def run_A2_window_chunk_order(N: int, c: int, w: int, *,
                            dataset: str = "single",
                            F: int = 12,
                            reshuffle_in_chunk_per_run: bool = True,
                            rng: RNG | None = None) -> List[int]:
    """Windows of size w= m*c rows; shuffle *chunk order* within each window.
    If reshuffle_in_chunk_per_run=False, rows keep fixed in-chunk ranks.
    """
    assert w >= c and (w % c == 0), "w must be >= c and a multiple of c"
    rng = rng or RNG()

    if dataset == "single":
        chunks = chunks_single_file(N, c)
    elif dataset == "multifile":
        chunks = chunks_multifile_rr(N, c, F)
    else:
        raise ValueError("dataset must be 'single' or 'multifile'")

    out: List[int] = []
    m = w // c
    # process windows of m chunks (last window may be smaller)
    for start in range(0, len(chunks), m):
        window_chunks = chunks[start:start + m]
        # in-chunk reshuffle if enabled
        processed = []
        for ch in window_chunks:
            if reshuffle_in_chunk_per_run and len(ch) > 1:
                idx = rng.permutation(len(ch))
                processed.append([ch[i] for i in idx])
            else:
                processed.append(ch[:])  # fixed ranks
        # shuffle chunk order
        order = list(range(len(processed)))
        rng.shuffle_list_inplace(order)
        for k in order:
            out.extend(processed[k])
    return out

# ---------- A3: Window Concatenation Shuffle (Time-Windowed) ----------

def run_A3_window_concat(N: int, c: int, w: int, *,
                        dataset: str = "single",
                        F: int = 12,
                        rng: RNG | None = None) -> List[int]:
    """Windows of size w; concatenate rows within window and full-shuffle."""
    assert w >= c and (w % c == 0), "w must be >= c and a multiple of c"
    rng = rng or RNG()

    # Build the arrival at *chunk* granularity to honor c and dataset model
    if dataset == "single":
        chunks = chunks_single_file(N, c)
    elif dataset == "multifile":
        chunks = chunks_multifile_rr(N, c, F)
    else:
        raise ValueError("dataset must be 'single' or 'multifile'")

    out: List[int] = []
    rows_stream: List[int] = [r for ch in chunks for r in ch]

    # process rows in windows of size w
    for i in range(0, len(rows_stream), w):
        win = rows_stream[i:i + w]
        if len(win) > 1:
            idx = rng.permutation(len(win))
            win = [win[j] for j in idx]
        out.extend(win)
    return out

# ---------- A4: Sliding Buffer (chunk-wise) ----------

# def run_A4_chunk_buffer(N: int, c: int, B_ch: int, *,
#                         dataset: str = "single",
#                         F: int = 12,
#                         shuffle_within_chunk: bool = False,
#                         rng: RNG | None = None,
#                         pick_range: tuple[int, int] | None = None,
#                         pick_frac: tuple[float, float] | None = None) -> List[int]:
#     """Chunk-wise sliding buffer: fill B_ch chunks, then for each new chunk
#     emit a random chunk from buffer and replace it; finally drain buffer.
#     Optionally shuffle rows within each chunk once on first arrival.
#     """
#     assert B_ch >= 1, "B_ch must be >= 1"
#     rng = rng or RNG()

#     # arrival in chunks per dataset model
#     if dataset == "single":
#         chunks = chunks_single_file(N, c)
#     elif dataset == "multifile":
#         chunks = chunks_multifile_rr(N, c, F)
#     else:
#         raise ValueError("dataset must be 'single' or 'multifile'")

#     # optional one-time in-chunk shuffle at arrival
#     def maybe_shuffle(ch: List[int]) -> List[int]:
#         if shuffle_within_chunk and len(ch) > 1:
#             idx = rng.permutation(len(ch))
#             return [ch[i] for i in idx]
#         return ch

#     # fill phase
#     buf: List[List[int]] = []
#     out_chunks: List[List[int]] = []

#     it = iter(chunks)
#     try:
#         while len(buf) < B_ch:
#             ch = next(it)
#             buf.append(maybe_shuffle(ch))
#     except StopIteration:
#         # not enough chunks to fill; drain what we have
#         pass

#     # sliding phase
#     for ch in it:
#         # choose random existing buffer index to emit
#         idx = rng.randrange(len(buf))
#         out_chunks.append(buf[idx])
#         # replace with new chunk
#         buf[idx] = maybe_shuffle(ch)

#     # drain remaining buffer in random order
#     if buf:
#         order = list(range(len(buf)))
#         rng.shuffle_list_inplace(order)
#         for k in order:
#             out_chunks.append(buf[k])

#     # flatten rows
#     return [r for ch in out_chunks for r in ch]

# ---------- A5: Sliding Buffer (row-wise) ----------

def run_A5_row_buffer(N: int, B: int, *,
                      dataset: str = "single",
                      F: int = 12,
                      rng: RNG | None = None,
                      pick_range: tuple[int, int] | None = None,
                      pick_frac: tuple[float, float] | None = None) -> List[int]:
    """Row-wise sliding buffer: fill B rows, then for each new row, emit
    a random row from buffer and replace; finally drain buffer in random order.
    """
    assert 1 <= B <= N, "B must be in [1, N]"
    rng = rng or RNG()

    # arrival in rows per dataset model
    if dataset == "single":
        rows = rows_single_file(N)
    elif dataset == "multifile":
        rows = rows_multifile_rr(N, F)
    else:
        raise ValueError("dataset must be 'single' or 'multifile'")

    out: List[int] = []
    buf: List[int] = []

    it = iter(rows)
    try:
        while len(buf) < B:
            buf.append(next(it))
    except StopIteration:
        # smaller than buffer; just drain
        order = list(range(len(buf)))
        rng.shuffle_list_inplace(order)
        out.extend([buf[k] for k in order])
        return out

    for r in it:
        idx = rng.randrange(len(buf))
        out.append(buf[idx])
        buf[idx] = r

    # drain remaining buffer randomly
    if buf:
        order = list(range(len(buf)))
        rng.shuffle_list_inplace(order)
        out.extend([buf[k] for k in order])
    return out


def run_A4_chunk_buffer(N: int, c: int, B_ch: int, *,
                                dataset: str = "single",
                                F: int = 12,
                                shuffle_within_chunk: bool = False,
                                rng: RNG | None = None,
                                delta_chunks: int = 5) -> list[int]:
    """
    Chunk-wise sliding buffer with staged emission at Δt.
    
    - Fill buffer with B_ch chunks.
    - For each new chunk:
        1) Pick a random slot, stage that chunk.
        2) Replace slot with the new chunk.
    - After delta_chunks replacements (≈ Δt),
      merge all staged chunks, shuffle rows globally, and emit.
    - Drain at the end by merging + shuffling all remaining buffer.
    """
    rng = rng or RNG()

    # arrival in chunks
    if dataset == "single":
        chunks = chunks_single_file(N, c)
    elif dataset == "multifile":
        chunks = chunks_multifile_rr(N, c, F)
    else:
        raise ValueError("dataset must be 'single' or 'multifile'")

    def maybe_shuffle(ch: list[int]) -> list[int]:
        if shuffle_within_chunk and len(ch) > 1:
            idx = rng.permutation(len(ch))
            return [ch[i] for i in idx]
        return ch

    buf: list[list[int]] = []
    it = iter(chunks)

    # fill phase
    try:
        while len(buf) < B_ch:
            buf.append(maybe_shuffle(next(it)))
    except StopIteration:
        return [r for ch in buf for r in ch]

    out_rows: list[int] = []
    staged: list[list[int]] = []

    for ch in it:
        # pick victim from buffer
        idx = rng.randrange(len(buf))
        staged.append(buf[idx])
        buf[idx] = maybe_shuffle(ch)

        # check if "Δt" expired (after delta_chunks arrivals)
        if len(staged) >= delta_chunks:
            # merge & shuffle rows from all staged chunks
            flat = [r for chunk in staged for r in chunk]
            order = rng.permutation(len(flat))
            out_rows.extend([flat[i] for i in order])
            staged.clear()

    # flush any staged rows left
    if staged:
        flat = [r for chunk in staged for r in chunk]
        order = rng.permutation(len(flat))
        out_rows.extend([flat[i] for i in order])

    # drain buffer at EOS
    if buf:
        flat = [r for chunk in buf for r in chunk]
        order = rng.permutation(len(flat))
        out_rows.extend([flat[i] for i in order])

    return out_rows

def run_experiment_gaussian(algorithm: str,
                            cfg: ExperimentConfig,
                            *,
                            pct_range: tuple[float, float] = (0.02, 0.05),
                            sigma_ratio: float = 1.0/6.0,
                            reshuffle_in_chunk_per_run: bool = True,
                            shuffle_within_chunk: bool = True,
                            progress: bool = True
                            ) -> tuple[np.ndarray, dict, dict]:
    """
    On each of T runs, draw a size from a truncated Gaussian within pct_range
    and run the chosen algorithm with that size.

    Returns:
      M: empirical matrix
      metrics: {D_TVD, Q, D_KS, Q_KS, D_KL, coverage}
      info: {"sampled_sizes": [...], "pct_range": (lo,hi), "sigma_ratio": ...}
    """
    N, T, c, dataset, F, seed = (cfg.N, cfg.T, cfg.c, cfg.dataset, cfg.F, cfg.seed)
    rng = RNG(seed)
    if algorithm == "A1":
        raise ValueError("Gaussian size sampling is not applicable to A1")

    sampled_vals: list[int] = []
    perms: list[list[int]] = []

    for t in range(T):
        pct = _sample_pct_gaussian(rng, pct_range[0], pct_range[1], sigma_ratio=sigma_ratio)

        if algorithm in ("A2", "A3"):
            # rows per window, then snap to multiple of c
            rows = int(round(pct * N))
            rows = max(c, min(N, rows))
            w = _to_multiple_of_le(rows, c, min_val=c, max_val=N)
            if algorithm == "A2":
                out = run_A2_window_chunk_order(
                    N, c, w, dataset=dataset, F=F,
                    reshuffle_in_chunk_per_run=reshuffle_in_chunk_per_run, rng=rng
                )
            else:
                out = run_A3_window_concat(N, c, w, dataset=dataset, F=F, rng=rng)
            sampled_vals.append(w)

        elif algorithm == "A4":
            # convert rows budget to chunk-buffer size
            rows = int(round(pct * N))
            rows = max(c, min(N, rows))
            B_ch = max(1, math.ceil(rows / c))
            out = run_A4_chunk_buffer(
                N, c, B_ch, dataset=dataset, F=F,
                shuffle_within_chunk=shuffle_within_chunk, rng=rng
            )
            sampled_vals.append(B_ch)

        elif algorithm == "A5":
            B = int(round(pct * N))
            B = max(1, min(N, B))
            out = run_A5_row_buffer(N, B, dataset=dataset, F=F, rng=rng)
            sampled_vals.append(B)

        else:
            raise ValueError("algorithm must be one of 'A2','A3','A4','A5'")

        if len(out) != N:
            raise RuntimeError(f"Run {t}: produced {len(out)} rows (expected {N})")
        perms.append(out)

        if progress and (t + 1) % max(1, T // 10) == 0:
            print(f"[Progress] {algorithm}-gauss: {t + 1}/{T} runs")

    M = build_M_from_runs(perms, N)
    metrics = compute_metrics(M)
    info = {"sampled_sizes": sampled_vals, "pct_range": pct_range, "sigma_ratio": sigma_ratio}
    return M, metrics, info

def theoretical_Q(
    algorithm: str,
    N: int,
    *,
    c: int | None = None,
    w: int | None = None,
    windows: list[int] | None = None,
    B_ch: int | None = None,
    B: int | None = None,
    delta_chunks: int | None = None
) -> float:
    """
    Theoretical shuffle quality Q (lower bound for reservoir methods).
    Numbering follows the text:
      A1 = Chunk Shuffle
      A2 = Window Chunk-Order Shuffle
      A3 = Window Concatenation Shuffle
      A4 = Row Sliding Reservoir
      A5 = Chunk Sliding Reservoir
    """

    def clamp(x: float) -> float:
        return max(0.0, min(1.0, x))

    if algorithm == "A1":
        if c is None: raise ValueError("A1 needs chunk size c")
        return clamp(c / N)

    elif algorithm in ("A2", "A3"):
        # If per-emission sizes are known, use the exact window-uniform formula.
        if windows is not None:
            return clamp(sum((we / N) ** 2 for we in windows))
        if w is None: raise ValueError("A2/A3 need w or windows")
        return clamp(w / N)

    elif algorithm == "A4":  # Row reservoir (lower bound)
        if B is None: raise ValueError("A4 needs B (rows in the reservoir)")
        return clamp(B / N)

    elif algorithm == "A5":  # Chunk reservoir (lower bound)
        if B_ch is None or c is None:
            raise ValueError("A5 needs B_ch (chunks) and c (rows per chunk)")
        return clamp((delta_chunks * c) / N)

    else:
        raise ValueError("Unknown algorithm")

# ================================================================
# Experiment Runner
# ================================================================

@dataclass
class ExperimentConfig:
    N: int = 1000
    T: int = 10000  # independent runs
    c: int = 5     # chunk size; try c=2 as a stress-band scenario
    dataset: str = "single"  # or "multifile"
    F: int = 12
    seed: Optional[int] = 42


def run_experiment(algorithm: str,
                   cfg: ExperimentConfig,
                   *,
                   w: Optional[int] = None,
                   B_ch: Optional[int] = None,
                   B: Optional[int] = None,
                   alpha: float = 0.0,     # used by A5w and A5p_soft
                   beta: float = 1.0,      # used by A5p_soft
                   lam: float = 0.02,      # used by A5p_soft
                   reshuffle_in_chunk_per_run: bool = True,
                   shuffle_within_chunk: bool = True,
                   progress: bool = True) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run T simulations, build M, and compute metrics."""
    N, T, c, dataset, F, seed = 60, 100000, 3, "single", 12, 123
    # (
    #     cfg.N, cfg.T, cfg.c, cfg.dataset, cfg.F, cfg.seed
    # )
    rng_master = RNG(seed)

    generators: Dict[str, Callable[[], List[int]]] = {}

    def gen_A1() -> List[int]:
        return run_A1_in_chunk(N, c, dataset=dataset, F=F, rng=rng_master)

    def gen_A2() -> List[int]:
        assert w is not None and w % c == 0 and w > 0
        return run_A2_window_chunk_order(N, c, w, dataset=dataset, F=F,
                                         reshuffle_in_chunk_per_run=reshuffle_in_chunk_per_run,
                                         rng=rng_master)

    def gen_A3() -> List[int]:
        # assert w is not None and w % c == 0 and w > 0
        return run_A3_window_concat(N, c, 6, dataset=dataset, F=F, rng=rng_master)

    def gen_A4() -> List[int]:
        assert B_ch is not None and B_ch >= 1
        return run_A4_chunk_buffer(N, c, B_ch, dataset=dataset, F=F,
                                   shuffle_within_chunk=shuffle_within_chunk,
                                   rng=rng_master)

    def gen_A5() -> List[int]:
        assert B is not None and 1 <= B <= N
        return run_A5_row_buffer(N, B, dataset=dataset, F=F, rng=rng_master)



    generators.update({
        "A1": gen_A1,
        "A2": gen_A2,
        "A3": gen_A3,
        "A4": gen_A4,
        "A5": gen_A5,
    })

    if algorithm not in generators:
        raise ValueError("algorithm must be one of 'A1','A2','A3','A4','A5'")

    perms: List[List[int]] = []
    for t in range(T):
        out = generators[algorithm]()
        if len(out) != N:
            raise RuntimeError(f"Run {t}: produced {len(out)} rows (expected {N})")
        perms.append(out)
        if progress and (t + 1) % max(1, T // 10) == 0:
            print(f"[Progress] {algorithm}: {t + 1}/{T} runs")

    M = build_M_from_runs(perms, N)
    metrics = compute_metrics(M)
    return M, metrics

# ================================================================
# Visualization
# ================================================================




def sweep_and_plot_Q(algorithm: str,
                     cfg: ExperimentConfig,
                     sweep_vals: List[int],
                     *,
                     param_name: str,
                     is_ratio: bool = False,
                     **kwargs) -> List[Tuple[float, float]]:
    """Sweep a parameter (e.g., B or w) and plot Q vs parameter (or ratio).
    Returns list of (x, Q) points.
    """
    xs: List[float] = []
    qs: List[float] = []

    for val in sweep_vals:
        args = {}
        args.update(kwargs)
        if param_name == 'w':
            args['w'] = val
        elif param_name == 'B_ch':
            args['B_ch'] = val
        elif param_name == 'B':
            args['B'] = val
        else:
            raise ValueError("param_name must be 'w', 'B_ch', or 'B'")

        M, met = run_experiment(algorithm, cfg, progress=False, **args)
        Q = met['Q']
        x = (val / cfg.N) if is_ratio else float(val)
        xs.append(x)
        qs.append(Q)
        print(f"{algorithm} {param_name}={val}: Q={Q:.4f}")

    plt.figure(figsize=(6, 4))
    plt.plot(xs, qs, marker='o')
    plt.xlabel(f"{param_name}{' / N' if is_ratio else ''}")
    plt.ylabel("Q = 1 - D_TVD")
    plt.title(f"{algorithm}: Q vs {param_name}")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return list(zip(xs, qs))


def plot_heatmap_M(M: np.ndarray, title: str = "Shuffle Bias Matrix M", filename: Optional[str] = None) -> None:
    n = M.shape[0]
    plt.figure(figsize=(8, 8))
    sns.heatmap(
        M,
        cmap="Spectral",
        square=True,
        xticklabels=False,
        yticklabels=False,
        vmin=1 / n,
        vmax=1 / n,
        cbar=True,
        cbar_kws={
            "shrink": 0.8,
            "label": "p(i->j)",
        },
    )
    plt.title(title)
    plt.xlabel("Final Position (j)")
    plt.ylabel("Original Row (i)")
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close() 
    else:
        plt.show()


# ================================================================
# Example usage (uncomment to run as a script)
# ================================================================
if __name__ == "__main__":
    # Example: quick sanity runs (keep T small when trying interactively)
    cfg = ExperimentConfig(N=60, T=10000, c=4, dataset="single", seed=123)

    # M_soft_fast, met_soft_fast = run_experiment("A5p_soft_fast", cfg, B=250, beta=1.0, alpha=0.6, lam=0.02, progress=True)
    # print("A5p_soft_fast:", met_soft_fast)
    # plot_heatmap_M(M_soft_fast, title="A5p-Soft (FAST) — static priority weights")


    # M_of, met_of = run_experiment("A5p_soft_overdue_fast", cfg, B=250,
    #                           beta=1.0, alpha=0.8, lam=0.02, progress=True)
    # print("A5p_soft_overdue_fast:", met_of)
    # plot_heatmap_M(M_of, title="A5p-Soft Overdue (FAST) — two-Fenwick + heap")


    # M5h, met5h = run_experiment("A5h", cfg, B=250, progress=True)
    # print("A5h metrics:", met5h)
    # plot_heatmap_M(M5h, title="A5h Hazard-with-Skips — B=250, c=5")


    # A1 example
    # M1, met1 = run_experiment("A1", cfg)
    # print("A1 metrics:", met1)
    # plot_heatmap_M(M1, title="A1 In-chunk Shuffle — c=5, N=1000", filename="results/A1_fixed.png")

    # # A2 example (window chunk-order), w multiple of c
    # M2, met2 = run_experiment("A2", cfg, w=20, reshuffle_in_chunk_per_run=True)
    # print("A2 metrics:", met2)
    # plot_heatmap_M(M2, title="A2 Window Chunk-Order — w=20(2%-5%), c=5", filename="results/A2_uniform_2%.png")

    # # A3 example (window concat)
    # M3, met3 = run_experiment("A3", cfg, w=6)
    # print("A3 metrics:", met3)
    # plot_heatmap_M(M3, title="N=60, T=10000", filename="results/a3_w3%.png")

    # # # A4 example (chunk buffer)
    # M4, met4 = run_experiment("A4", cfg, B_ch=4)
    # print("A4 metrics:", met4)
    # plot_heatmap_M(M4, title="A4 Chunk Buffer — B_ch=4(2%-5%), c=5", filename="results/A4_uniform_2%.png")

    # # A5 example (row buffer)
    # M5, met5 = run_experiment("A5", cfg, B=20)
    # print("A5 metrics:", met5)
    # plot_heatmap_M(M5, title="A5 Row Buffer — B=20(2%-5%), c=5", filename="results/A5_uniform_2%_10000.png")


    # M5w, met5w = run_experiment("A5w", cfg, B=10, alpha=0.4, progress=True)
    # print("A5w metrics:", met5w)
    # plot_heatmap_M(M5w, title="A5w Row Buffer w/ Weights — B=10(1%-5%), c=5, alpha=0.12", filename="results/A5w_uniform_1%_10000.png")


    # M5d, met5d = run_experiment("A5d", cfg, B=250, progress=True)
    # print("A5d metrics:", met5d)
    # plot_heatmap_M(M5d, title="A5d Row Buffer w/ Deficit-Tracking — B=250(20%-25%), c=5", filename="results/A5d_uniform_20%.png")

    # # # A2 example (window chunk-order), w multiple of c
    # M2, met2 = run_experiment("A2", cfg, w=10, reshuffle_in_chunk_per_run=True)
    # print("A2 metrics:", met2)
    # plot_heatmap_M(M2, title="A2 Window Chunk-Order — w=10(1%-5%), c=5", filename="results/A2_uniform_1%.png")

    # # # A3 example (window concat)
    # M3, met3 = run_experiment("A3", cfg, w=250)
    # print("A3 metrics:", met3)
    # plot_heatmap_M(M3, title="A3 Window Concat — w=250(20%-25%), c=5", filename="results/A3_uniform_20%.png")

    # # A4 example (chunk buffer)
    # M4, met4 = run_experiment("A4", cfg, B_ch=4)
    # print("A4 metrics:", met4)
    # plot_heatmap_M(M4, title="A4 Chunk Buffer — B_ch=25(20%-25%), c=5", filename="results/A4_uniform_20%.png")

    # # # A5 example (row buffer)
    # M5, met5 = run_experiment("A5", cfg, B=250)
    # print("A5 metrics:", met5)
    # plot_heatmap_M(M5, title="A5 Row Buffer — B=250(20%-25%), c=5", filename="results/A5_uniform_20%.png")


    # EDF (deterministic by deadlines)
    # M_edf, met_edf = run_experiment("A5p_edf", cfg, B=20, progress=True)
    # print("A5p_edf:", met_edf)
    # plot_heatmap_M(M_edf, title="A5p-EDF — deadlines")

    # Soft (importance sampling by slack), with mild hazard mix
    # M_soft, met_soft = run_experiment("A5p_soft", cfg, B=250, beta=1.0, alpha=0.6, lam=0.02, progress=True)
    # print("A5p_soft:", met_soft)
    # plot_heatmap_M(M_soft, title="A5p-Soft — slack IS, beta=1.0, alpha=0.6, lam=0.02")


    # # # A2 example (window chunk-order), w multiple of c
    # M2, met2 = run_experiment("A2", cfg, w=250, reshuffle_in_chunk_per_run=True)
    # print("A2 metrics:", met2)
    # plot_heatmap_M(M2, title="A2 Window Chunk-Order — w=900(90%-95%), c=5", filename="results/A2_uniform_90%.png")

    # # # A3 example (window concat)
    # M3, met3 = run_experiment("A3", cfg, w=250)
    # print("A3 metrics:", met3)
    # plot_heatmap_M(M3, title="A3 Window Concat — w=900(90%-95%), c=5", filename="results/A3_uniform_90%.png")

    # #A4 example (chunk buffer)
    # M4, met4 = run_experiment("A4", cfg, B_ch=4)
    # print("A4 metrics:", met4)
    # plot_heatmap_M(M4, title="A4 Chunk Buffer — B_ch=180(90%-95%), c=5", filename="results/A4_uniform_90%.png")

    # # # A5 example (row buffer)
    # M5, met5 = run_experiment("A5", cfg, B=1000)
    # print("A5 metrics:", met5)
    # plot_heatmap_M(M5, title="A5 Row Buffer — B=900(90%-95%), c=5", filename="results/A5_uniform_90%.png")



    cfg = ExperimentConfig(N=200, T=1000, c=4, dataset="single", seed=123)

    #A2 (window chunk-order), sizes ~ N * N(μ in [2,5]%)
    # M2g, met2g, info2 = run_experiment_gaussian("A2", cfg, pct_range=(0.02, 0.05))
    # print(met2g, "mean w =", np.mean(info2["sampled_sizes"]))
    # plot_heatmap_M(M2g, title="A2 Window Chunk-Order — w=20(2%-5%), c=5", filename="results/A2_normal_2%.png")

    #A3 (window concat), sizes ~ 2–5%
    # pct_range = (0.10, 0.18)
    # M3g, met3g, info3 = run_experiment_gaussian("A3", cfg, pct_range=pct_range)
    # Q_theoretical = theoretical_Q("A3", N=cfg.N, c=cfg.c, w=int(np.mean(info3["sampled_sizes"])))
    # print(met3g, "mean w =", np.mean(info3["sampled_sizes"]))
    # plot_heatmap_M(
    #     M3g, 
    #     title=f"N=60, T=10000", 
    #     filename="results/A3_normal_2.png"
    # )

    # # A3 (window concat), sizes ~ 20–25%
    # pct_range = (0.20, 0.25)
    # M3g, met3g, info3 = run_experiment_gaussian("A3", cfg, pct_range=pct_range)
    # Q_theoretical = theoretical_Q("A3", N=cfg.N, c=cfg.c, w=int(np.mean(info3["sampled_sizes"])))
    # print(met3g, "mean w =", np.mean(info3["sampled_sizes"]))
    # plot_heatmap_M(
    #     M3g, 
    #     title=f"A3 (Window Concatenation): N=1000, T=10000\nw~(200-250)-({int(pct_range[0]*100)}%-{int(pct_range[1]*100)}%), c=5\nQ_theoretical={round(Q_theoretical, 4)}, Q_emp={round(met3g['Q'], 4)}, coverage={round(met3g['coverage'], 4)}", 
    #     filename="results/A3_normal_20%.png"
    # )

    # # A3 (window concat), sizes ~ 90–95%
    # pct_range = (0.90, 0.95)
    # M3g, met3g, info3 = run_experiment_gaussian("A3", cfg, pct_range=pct_range)
    # Q_theoretical = theoretical_Q("A3", N=cfg.N, c=cfg.c, w=int(np.mean(info3["sampled_sizes"])))
    # print(met3g, "mean w =", np.mean(info3["sampled_sizes"]))
    # plot_heatmap_M(
    #     M3g, 
    #     title=f"A3 (Window Concatenation): N=1000, T=10000\nw~(900-950)-({int(pct_range[0]*100)}%-{int(pct_range[1]*100)}%), c=5\nQ_theoretical={round(Q_theoretical, 4)}, Q_emp={round(met3g['Q'], 4)}, coverage={round(met3g['coverage'], 4)}", 
    #     filename="results/A3_normal_90%.png"
    # )

    # # A4 (chunk buffer), interpret rows→B_ch
    # pct_range = (0.02, 0.05)
    # M4g, met4g, info4 = run_experiment_gaussian("A4", cfg, pct_range=pct_range)
    # Q_theoretical = theoretical_Q("A4", N=cfg.N, c=cfg.c, B_ch=int(np.mean(info4["sampled_sizes"])))
    # print(met4g, "mean w =", np.mean(info4["sampled_sizes"]))
    # plot_heatmap_M(
    #     M4g, 
    #     title=f"A5 (Chunk Reservoir): N=1000, T=10000\nB_ch~(4-10)-({int(pct_range[0]*100)}%-{int(pct_range[1]*100)}%), c=5\nQ_theor={round(Q_theoretical, 4)}, Q_emp={round(met4g['Q'], 4)}, coverage={round(met4g['coverage'], 4)}", 
    #     filename="results/A5_normal_1_2%.png"
    # )

    # # A4 (chunk buffer), interpret rows→B_ch, sizes ~ 20–25%
    pct_range = (0.20, 0.25)
    M4g, met4g, info4 = run_experiment_gaussian("A5", cfg, pct_range=pct_range)
    plot_heatmap_M(
        M4g,
        filename="results/A5_normal_1_20%.png"
    )

    # # A4 (chunk buffer), interpret rows→B_ch, sizes ~ 90–95%
    # pct_range = (0.90, 0.95)
    # M4g, met4g, info4 = run_experiment_gaussian("A4", cfg, pct_range=pct_range)
    # Q_theoretical = theoretical_Q("A4", N=cfg.N, c=cfg.c, B_ch=int(np.mean(info4["sampled_sizes"])))
    # print(met4g, "mean B_ch =", np.mean(info4["sampled_sizes"]))
    # plot_heatmap_M(
    #     M4g, 
    #     title=f"A5 (Chunk Reservoir): N=1000, T=10000\nB_ch~(180-190)-({int(pct_range[0]*100)}%-{int(pct_range[1]*100)}%), c=5\nQ_theor={round(Q_theoretical, 4)}, Q_emp={round(met4g['Q'], 4)}, coverage={round(met4g['coverage'], 4)}", 
    #     filename="results/A5_normal_1_90%.png"
    # )

    # A5 (row buffer), sizes ~ 2–5%
    # pct_range = (0.02, 0.05)
    # M5g, met5g, info5 = run_experiment_gaussian("A5", cfg, pct_range=pct_range)
    # Q_theoretical = theoretical_Q("A5", N=cfg.N, B=int(np.mean(info5["sampled_sizes"])))
    # print(met5g, "mean B =", np.mean(info5["sampled_sizes"]))
    # plot_heatmap_M(
    #     M5g, 
    #     title=f"A4 (Row Reservoir): N=1000, T=10000\nB~(20-50)-({int(pct_range[0]*100)}%-{int(pct_range[1]*100)}%), c=5\nQ_theor={round(Q_theoretical, 4)}, Q_emp={round(met5g['Q'], 4)}, coverage={round(met5g['coverage'], 4)}", 
    #     filename="results/A4_normal_2%.png"
    # )

    # # A5 (row buffer), sizes ~ 20–25%
    # pct_range = (0.20, 0.25)
    # M5g, met5g, info5 = run_experiment_gaussian("A5", cfg, pct_range=pct_range)
    # Q_theoretical = theoretical_Q("A5", N=cfg.N, B=int(np.mean(info5["sampled_sizes"])))
    # print(met5g, "mean B =", np.mean(info5["sampled_sizes"]))
    # plot_heatmap_M(
    #     M5g,
    #     title=f"A4 (Row Reservoir): N=1000, T=10000\nB~(200-250)-({int(pct_range[0]*100)}%-{int(pct_range[1]*100)}%), c=5\nQ_theor={round(Q_theoretical, 4)}, Q_emp={round(met5g['Q'], 4)}, coverage={round(met5g['coverage'], 4)}",
    #     filename="results/A4_normal_20%.png"
    # )   

    # # A5 (row buffer), sizes ~ 90–95%
    # pct_range = (0.90, 0.95)
    # M5g, met5g, info5 = run_experiment_gaussian("A5", cfg, pct_range=pct_range)
    # Q_theoretical = theoretical_Q("A5", N=cfg.N, B=int(np.mean(info5["sampled_sizes"])))
    # print(met5g, "mean B =", np.mean(info5["sampled_sizes"]))
    # plot_heatmap_M(
    #     M5g,
    #     title=f"A4 (Row Reservoir): N=1000, T=10000\nB~(900-950)-({int(pct_range[0]*100)}%-{int(pct_range[1]*100)}%), c=5\nQ_theor={round(Q_theoretical, 4)}, Q_emp={round(met5g['Q'], 4)}, coverage={round(met5g['coverage'], 4)}",
    #     filename="results/A4_normal_90%.png"
    # )




    # M2g, met2g, info2 = run_experiment_gaussian("A2", cfg, pct_range=(0.20, 0.25))
    # print(met2g, "mean w =", np.mean(info2["sampled_sizes"]))
    # plot_heatmap_M(M2g, title="A2 Window Chunk-Order — w~250(20%-25%), c=5", filename="results/A2_normal_20%.png")

    # # # A3 (window concat), sizes ~ 20–25%
    # M3g, met3g, info3 = run_experiment_gaussian("A3", cfg, pct_range=(0.20, 0.25))
    # print(met3g, "mean w =", np.mean(info3["sampled_sizes"]))
    # plot_heatmap_M(M3g, title="A3 Window Concat — w~250(20%-25%), c=5", filename="results/A3_normal_20%.png")

    # # A4 (chunk buffer), interpret rows→B_ch
    # M4g, met4g, info4 = run_experiment_gaussian("A4", cfg, pct_range=(0.20, 0.25))
    # print(met4g, "mean B_ch =", np.mean(info4["sampled_sizes"]))
    # plot_heatmap_M(M4g, title="A4 Chunk Buffer — B_ch=(20%-25%), c=5", filename="results/A4_normal_20%.png")

    # # A5 (row buffer), sizes ~ 20–25%
    # M5g, met5g, info5 = run_experiment_gaussian("A5", cfg, pct_range=(0.20, 0.25))
    # print(met5g, "mean B =", np.mean(info5["sampled_sizes"]))
    # plot_heatmap_M(M5g, title="A5 Row Buffer — B~250(20%-25%), c=5", filename="results/A5_normal_20%.png")



    # M2g, met2g, info2 = run_experiment_gaussian("A2", cfg, pct_range=(0.90, 0.95))
    # print(met2g, "mean w =", np.mean(info2["sampled_sizes"]))
    # plot_heatmap_M(M2g, title="A2 Window Chunk-Order — w=900(90%-95%), c=5", filename="results/A2_normal_90%.png")

    # # # A3 (window concat), sizes ~ 20–25%
    # M3g, met3g, info3 = run_experiment_gaussian("A3", cfg, pct_range=(0.90, 0.95))
    # print(met3g, "mean w =", np.mean(info3["sampled_sizes"]))
    # plot_heatmap_M(M3g, title="A3 Window Concat — w=900(90%-95%), c=5", filename="results/A3_normal_90%.png")
    # # A4 (chunk buffer), interpret rows→B_ch
    # M4g, met4g, info4 = run_experiment_gaussian("A4", cfg, pct_range=(0.90, 0.95))
    # print(met4g, "mean B_ch =", np.mean(info4["sampled_sizes"]))
    # plot_heatmap_M(M4g, title="A4 Chunk Buffer — B_ch=(90%-95%), c=5", filename="results/A4_normal_90%.png")

    # # A5 (row buffer), sizes ~ 90–95%
    # M5g, met5g, info5 = run_experiment_gaussian("A5", cfg, pct_range=(0.90, 0.95))
    # print(met5g, "mean B =", np.mean(info5["sampled_sizes"]))
    # plot_heatmap_M(M5g, title="A5 Row Buffer — B=900(90%-95%), c=5", filename="results/A5_normal_90%.png")

    # sweep: Q vs B/N for A5
    # sweep_and_plot_Q("A5", cfg, sweep_vals=[20, 50, 100, 200, 400, 800, 950], param_name='B', is_ratio=True)

