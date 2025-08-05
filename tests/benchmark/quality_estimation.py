import argparse
import time

import polars as pl


def estimate_Q_all(
    df: pl.DataFrame,
    N: int,
    T: int,
    S: int
) -> float:
    """
    Computes quality Q = 1 - D_TVD over all N records,
    where D_TVD is the total variation distance that is:
    D_TVD = 0.5 * sum_i |M_i - 1/N| + 0.5 * (N - |final_positions|) * (1/S)
    given:
        - Matrix M;
        - S is the number of elements in the sample;
        - M_i is the empirical distribution of final positions
            after shuffling for each original_id;
        - final_positions is the number of distinct final positions
            observed for each original_id;
        - N is the total number of records in the dataset.

    Args:
        - parquet_path: path to 'matrix.parquet'
        - N: total number of records
        - T: number of experiments
        - S: number of samples

    Returns:
        - Q in [0,1].
    """

    print(df.head(15))

    uniform = 1.0 / N

    df = df.with_columns((pl.col("count") / T).alias("p"))

    # groups by original_id and computes tvd_i per group
    summary = df.group_by("original_id").agg([
        # sum of abs(p - 1/N)
        (pl.col("p") - uniform).abs().sum().alias("sum_abs_diff"),
        # number of distinct final_positions observed
        pl.col("final_positions").n_unique().alias("observed_positions")
    ])

    # 4) Add tvd_i computation
    summary = summary.with_columns([
        (0.5 * pl.col("sum_abs_diff")).alias("tvd_observed"),
        (0.5 * (N - pl.col("observed_positions")) * uniform).
            alias("tvd_missing")
    ]).with_columns(
        (pl.col("tvd_observed") + pl.col("tvd_missing")).alias("tvd_i")
    )

    D_TVD_sample = summary["tvd_i"].sum() / S
    Q_sample = 1.0 - D_TVD_sample
    return Q_sample


def main():
    parquet_path = "../../tests/experiment_results/0.5_100000_5000_10000/matrix_0.5(latency)_100000(block_size)_5000(experiments)_10000(samples).parquet"

    parser = argparse.ArgumentParser(
        description="Estimate quality Q from parquet file"
    )
    parser.add_argument(
        "--parquet_path",
        type=str,
        default=parquet_path,
        help="Path to the parquet file"
    )
    parser.add_argument(
        "--N", type=int, default=1_835_574, help="Total number of records"
    )
    parser.add_argument(
        "--T", type=int, default=5000, help="Number of experiments"
    )
    parser.add_argument(
        "--S", type=int, default=10_000, help="Number of samples"
    )

    args = parser.parse_args()

    df = pl.read_parquet(
        args.parquet_path,
        columns=[
            "original_id","final_positions","count"
        ]
    )

    start = time.perf_counter()
    print(f"Estimating quality Q for {args.S} samples of {args.N} "+
            f"records over {args.T} experiments...")
    print(f"DataFrame shape: {df.shape}")
    Q = estimate_Q_all(df, args.N, args.T, args.S)
    duration = time.perf_counter() - start
    print(f"Estimated Quality Q: {Q:.10f}")
    print(f"Max count: {df['count'].max()}")
    print(f"Quality estimation took {duration:.2f} seconds")


if __name__ == "__main__":
    main()
