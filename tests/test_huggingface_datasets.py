import time

from datasets import interleave_datasets, load_dataset

N = 100_000                   # how many rows to consume
BATCH = 2048                  # try 1024–8192; larger = fewer Python calls
BUFFER = 2048                 # for .shuffle(); tune for latency vs mixing

files = [
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-07.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-08.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-09.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-10.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-11.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-12.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-01.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-02.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-03.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-04.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-05.csv.bz2",
    "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-06.csv.bz2",
]

# 1) build one streaming dataset per file, then interleave
streams = [load_dataset("csv", data_files=f, split="train", streaming=True) for f in files]
mixed = interleave_datasets(streams, seed=42)

# 2) optional sliding-buffer shuffle (keeps first-item latency reasonable)
ds = mixed.shuffle(buffer_size=BUFFER, seed=42)

# 3) iterate in batches
rows = 0
t0 = time.perf_counter()

it = ds.iter(batch_size=BATCH)   # <-- yields dict-of-lists batches
first_batch = next(it)           # triggers prefill of BUFFER, then returns a batch
t_first = time.perf_counter() - t0

# inspect once if you want
print({k: v[:2] for k, v in first_batch.items()})
rows += len(next(iter(first_batch.values())))

# continue until N rows
for batch in it:
    bsz = len(next(iter(batch.values())))
    rows += bsz
    if rows >= N:
        break

t_total = time.perf_counter() - t0
print(f"\nFirst-batch latency (buffer={BUFFER}, batch={BATCH}): {t_first:.2f}s")
print(f"Consumed {rows:,} rows in {t_total:.2f}s  ->  {rows/t_total:.1f} rows/s")
