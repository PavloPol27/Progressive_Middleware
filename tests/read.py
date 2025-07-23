import pyarrow as pa
import pyarrow.ipc as ipc
import pandas as pd

def arrow_to_csv_with_pandas(arrow_path: str, csv_path: str, n: int = None) -> None:
    """
    Reads an Arrow‐IPC file (file or stream) into a pandas DataFrame,
    then writes either the first n rows (if n is set) or the entire table to CSV.
    """
    # 1) Open and read the Arrow file
    with open(arrow_path, "rb") as f:
        try:
            reader = ipc.open_file(f)       # file-based IPC
            table = reader.read_all()
        except pa.ArrowInvalid:
            f.seek(0)
            stream = ipc.open_stream(f)     # stream-based IPC
            batches = []
            for batch in stream:
                batches.append(batch)
            table = pa.Table.from_batches(batches)

    # 2) Convert to pandas
    df = table.to_pandas()

    # 3) Optionally slice to the first n rows
    if n is not None:
        df = df.head(n)

    # 4) Write CSV
    df.to_csv(csv_path, index=False)
    print(f"Wrote {len(df)} rows to {csv_path}")

arrow_to_csv_with_pandas("./streamed.arrow", "output.csv")