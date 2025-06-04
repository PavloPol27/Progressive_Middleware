import pyarrow.ipc as ipc

def read_transferred_chunks(arrow_file_path: str):
    """
    Reads and prints the first few records from last batch of a streamed Arrow file.
    Args:
        arrow_file_path (str): Path to the saved Arrow stream file.

    Returns:
        None
    """
    with open(arrow_file_path, "rb") as f:
        reader = ipc.open_stream(f)
        for batch in reader:
            print(batch.to_pandas().columns.values.tolist())
            print(batch.to_pandas().head())

read_transferred_chunks("streamed.arrow")