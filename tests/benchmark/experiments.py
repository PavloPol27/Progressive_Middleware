import asyncio
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(root, "src"))

from progressive_middleware.core.progressive_streamer import (
    ProgressiveStreamer,
    landing_counts,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# experiment parameters
# https://www.aviz.fr/nyc-taxi/green_tripdata_*.csv.bz2
DATA_URL = "https://storage.googleapis.com/pegasius27/green_tripdata_*.csv.bz2"
EXPERIMENT_T0 = 0.5
EXPERIMENT_DELTA_T = 0.2
EXPERIMENT_CHUNK_SIZE = 100_000  # bytes per chunk

T, s = 1, 10000  # runs 
# full dataset size = 18_029_057
N_ROWS = 1_835_574   # test dataset size

random.seed(42)
samples = random.sample(range(N_ROWS), s)

static_block = {
    "t0": EXPERIMENT_T0,
    "delta_t": EXPERIMENT_DELTA_T,
    "chunk_size": EXPERIMENT_CHUNK_SIZE,
    "total_rows": N_ROWS,
    "num_experiments": T,
}

# storage variables for all runs
all_experiments = []
all_window_sizes = []
all_window_ids   = []

# callback to capture windows
# def window_callback(wid, buffer):
#     # recording window total row-count
#     k = sum(batch.num_rows for _, batch in buffer)
#     all_window_sizes.append(k)

#     # recording to count windows
#     all_window_ids.append(wid)

#  single run streamer
async def run_stream_and_collect():
    streamer = ProgressiveStreamer(
        url=DATA_URL,
        files_mix_seed=42,
        t0=EXPERIMENT_T0,
        delta_t=EXPERIMENT_DELTA_T,
        chunk_size=EXPERIMENT_CHUNK_SIZE,
        strategy="chunk_sliding_buffer",
        write_mode = "merge_shuffle",
        window_callback=None,
        sample_ids=samples,
    )
    async for _ in streamer.stream():
        pass

# hotkey dump function
def dump_partial():
    """
    Dump current landing_counts and partial stats to JSON and Parquet.
    """
    # Partial landing_counts to Parquet
    rows = []
    for orig_id, dests in landing_counts.items():
        for final_pos, cnt in dests.items():
            rows.append((orig_id, final_pos, cnt))
    table = pa.Table.from_pydict({
        "original_id":    [r[0] for r in rows],
        "final_positions":[r[1] for r in rows],
        "count":          [r[2] for r in rows],
    })
    partial_parquet = Path("landing_counts_partial.parquet")
    pq.write_table(table, partial_parquet)
    logger.info(f"Partial landing_counts dumped to {partial_parquet}")

    # Partial experiment stats to JSON
    partial_stats = {
        "parameters": static_block,
        "experiments": all_experiments,
    }
    with open("experiments_stats_partial.json", "w") as f:
        json.dump(partial_stats, f, indent=2)
    logger.info(
        "Partial stats dumped to experiments_stats_partial.json"
    )

# # register hotkey (Ctrl+S)
# keyboard.add_hotkey('ctrl+s', dump_partial)
# logger.info("Hotkey registered: Ctrl+S will dump partial results.")


def main():
    # clearing any previous landing_counts
    landing_counts.clear()

    # T independent experiments
    for run_id in range(T):
        all_window_ids.clear()
        all_window_sizes.clear()
        logger.info(f"Running experiment {run_id + 1}/{T}...")

        start = time.perf_counter()
        asyncio.run(run_stream_and_collect())
        duration = time.perf_counter() - start
        logger.info(f"Run {run_id + 1}/{T} took {duration:.2f}s")

        W = max(all_window_ids) + 1 if all_window_ids else 0
        avg_k = (sum(all_window_sizes) / W) if W else 0
        logger.info(
            f"Run {run_id + 1}/{T} produced {W}"+
            f" windows with avg size {avg_k:.2f}"
        )

        exp_stats = {
            "run_id": run_id + 1,
            "duration_s": duration,
            "num_windows": W,
            "avg_window_size": avg_k,
        }
        all_experiments.append(exp_stats)

    total_time = sum(e["duration_s"] for e in all_experiments)
    Ws = [e["num_windows"] for e in all_experiments]
    logger.info(f"Total experiment took {total_time:.2f} seconds")

    # static_block = {
    #     "latency": EXPERIMENT_LATENCY,
    #     "chunk_size": EXPERIMENT_CHUNK_SIZE,
    #     "total_rows": N_ROWS,
    #     "num_experiments": T,
    # }
    # aggregate = {
    #     "total_time_s": total_time,
    #     "min_W": {"value": min(Ws), "run_id": Ws.index(min(Ws))},
    #     "max_W": {"value": max(Ws), "run_id": Ws.index(max(Ws))},
    #     "variance_W": statistics.pvariance(Ws),
    # }

    # output_experiments = {
    #     "parameters": static_block,
    #     "experiment_stats": aggregate,
    #     "experiments": all_experiments,
    # }

    # rows = []
    # start_time = time.perf_counter()
    # logger.info("Processing landing counts...")
    # for orig_id, dests in landing_counts.items():
    #     for final_pos, cnt in dests.items():
    #         rows.append((orig_id, final_pos, cnt))

    # table = pa.Table.from_pydict({
    #     "original_id": [r[0] for r in rows],
    #     "final_positions": [r[1] for r in rows],
    #     "count": [r[2] for r in rows],
    # })
    # logger.info(
    #     "Processing landing counts took " +
    #     f"{time.perf_counter() - start_time:.2f} seconds"
    # )

    # params_str = f"{EXPERIMENT_LATENCY}_{EXPERIMENT_CHUNK_SIZE}_{T}_{s}"
    # base_dir = Path("../../tests") / "experiment_results" / params_str
    # base_dir.mkdir(parents=True, exist_ok=True)

    # stats_fname = f"experiments_stats_{params_str}.json"
    # landing_fname = f"landing_counts_{params_str}.parquet"

    # with open(base_dir / stats_fname, "w") as f:
    #     json.dump(output_experiments, f, indent=2)

    # st_time = time.perf_counter()
    # logger.info(f"Saving results to {base_dir / stats_fname}")
    # pq.write_table(table, base_dir / landing_fname)
    # logger.info(
    #     "Saving landing counts took " +
    #     f"{time.perf_counter() - st_time:.2f} seconds"
    # )

if __name__ == "__main__":
    main()
