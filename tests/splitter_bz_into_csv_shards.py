import bz2
import io
import tempfile
import time
from pathlib import Path

import requests

taxis_url = "https://www.aviz.fr/nyc-taxi/yellow_tripdata_2015-05.csv.bz2"
chunk_size = 300_000
req = requests.get(taxis_url, stream=True)
out_dir = Path("./split_files")
file_cnt = 0
td = tempfile.TemporaryDirectory()
taxis_file = Path(td.name) / "yellow_tripdata_2015-05.csv.bz2"
initial_time = prev_time = time.time()

sio = io.BytesIO()

max_time = 0
with bz2.open(req.raw) as fobj:
    for i, line in enumerate(fobj):
        sio.write(line)
        if i and i % chunk_size == 0:
            now = time.time()
            delta = now - prev_time
            if delta > max_time:
                max_time = delta
            prev_time = now
            fname = f"f{i}_{delta}.csv"
            with open(out_dir / fname, "wb") as fout:
                fout.write(sio.getvalue())
            #print("created:", fname)
            sio = io.BytesIO()
print("Max time:", max_time)
print("Total time:", time.time() - initial_time)
