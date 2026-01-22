import asyncio
from benchmark_pipeline import run_one   # import from the pipeline file

async def main():
    dataset_glob = "../progressive-middleware/tests/benchmark/BenchmarkDataset/*.csv.bz2"
    rows_per_sec = 200_000
    chunk_size = 1_000_000

    pairs = [(10,1), (10,2), (10,5), (10,10), (10,20), (2,1), (2,5), (5,2), (20,5), (20,20)]
    algorithms = ["TW", "CS", "RS"]

    results = []
    for t0, dt in pairs:
        for algo in algorithms:
            print(f"Running experiment {algo} t0={t0} dt={dt}...")
            res = await run_one(
                dataset_glob=dataset_glob,
                algo=algo,
                t0=t0,
                dt=dt,
                rows_per_sec=rows_per_sec,
                chunk_size=chunk_size,
                seed=42,
                write_mode="direct"
            )
            print(f"Experiment {algo} t0={t0} dt={dt} done.")
            print(res)
            results.append(res)


if __name__ == "__main__":
    asyncio.run(main())