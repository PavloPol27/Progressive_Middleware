import asyncio
import logging
import os
import random
import sys
import time
from collections import Counter, defaultdict

import pyarrow.ipc as ipc

# adjust this to point to your project src
root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(root, "src"))

from progressive_middleware.core.progressive_streamer import (
    ProgressiveStreamer,
)   

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# experiment parameters
DATA_URL = "https://storage.googleapis.com/pegasius27/green_tripdata_*.csv.bz2"
EXPERIMENT_LATENCY = 0.5
EXPERIMENT_CHUNK_SIZE = 100_000  # bytes per chunk

s, T = 10, 2  # samples, runs
N_ROWS = 18_029_057  # dataset size

# s random samples
random.seed(42)
samples = random.sample(range(N_ROWS), s)

# storage variables for all runs
all_positions  = defaultdict(list)
window_hits    = defaultdict(list)
all_window_sizes = []
all_window_ids   = []

# callback to capture windows
def window_callback(wid, buffer):
    # record window-id globally
    all_window_ids.append(wid)

    # record its total row-count
    k = sum(batch.num_rows for _, batch in buffer)
    all_window_sizes.append(k)

    # for each probe in this window, remember that window-id
    for _, batch in buffer:
        ids = batch.column(
            batch.schema.get_field_index("__id__")
        ).to_pylist()
        for rid in ids:
            if rid in samples:
                window_hits[rid].append(wid)

#  single run streamer
async def run_stream_and_collect():
    positions = {}

    streamer = ProgressiveStreamer(
        url=DATA_URL,
        files_mix_seed=42,
        latency=EXPERIMENT_LATENCY,
        chunk_size=EXPERIMENT_CHUNK_SIZE,
        window_callback=window_callback
    )

    offset = 0
    async for chunk in streamer.stream():
        reader = ipc.open_stream(chunk)
        for batch in reader:
            ids = batch.column(
                batch.schema.get_field_index("__id__")
            ).to_pylist()
            for idx, rid in enumerate(ids):
                if rid in samples:
                    positions.setdefault(rid, []).append(offset + idx)
            offset += batch.num_rows

    return positions

# Q_1: original quality estimator using Monte-Carlo
def estimate_Q_rows(N, samples, all_positions, T):
    D_sum = 0.0
    for i in samples:
        hist = Counter(all_positions[i])
        p_i = {j: cnt / T for j, cnt in hist.items()}

        # TVD per probe
        tvd = 0.5 * sum(abs(p - 1/N) for p in p_i.values())
        missing = N - len(p_i)
        tvd += 0.5 * missing * (1/N)
        D_sum += tvd

    D_hat = (1/N) * (D_sum / len(samples))
    return 1 - D_hat

#  Q_2: average size window coverage over N rows
def estimate_Q_closed_form(N, avg_k):
    return avg_k / N

# Q_3: TVD over W windows
def estimate_Q_over_windows(W, samples, window_hits, T):
    D_sum = 0.0
    for i in samples:
        hist = Counter(window_hits[i])
        p_i = {w: cnt / T for w, cnt in hist.items()}

        tvdi = 0.5 * sum(abs(p - 1/W) for p in p_i.values())
        missing = W - len(p_i)
        tvdi += 0.5 * missing * (1/W)
        D_sum += tvdi

    D_hat = D_sum / (W * len(samples))
    return 1 - D_hat

def main():
    # T independent experiments
    start = time.perf_counter()
    for t in range(T):
        start_experiment = time.perf_counter()
        positions = asyncio.run(run_stream_and_collect())
        end_experiment = time.perf_counter()
        logger.info(f"Run {t+1}/{T} took {end_experiment - start_experiment:.2f} seconds")
        # merging into global
        for i, js in positions.items():
            all_positions[i].extend(js)

    end = time.perf_counter()
    logger.info(f"Total experiment took {end - start:.2f} seconds")

    Q1 = estimate_Q_rows(N_ROWS, samples, all_positions, T)

    avg_k = sum(all_window_sizes) / len(all_window_sizes)
    Q2 = estimate_Q_closed_form(N_ROWS, avg_k)

    W = max(all_window_ids) + 1
    Q3 = estimate_Q_over_windows(W, samples, window_hits, T)

    # Report
    logger.info(f"samples: {samples}")
    logger.info(
        f"Average window-size k = {avg_k:.1f} rows "
        f"over {len(all_window_sizes)} windows"
    )
    logger.info(f"Number of windows W = {W}")
    logger.info(f"Q_1 (original quality N*N using Monte Carlo) = {Q1}")
    logger.info(f"Q_2 (window coverage using Monte Carlo) = {Q2}")
    logger.info(f"Q_3 (shuffle within windows W using Monte Carlo) = {Q3}")

if __name__ == "__main__":
    main()
