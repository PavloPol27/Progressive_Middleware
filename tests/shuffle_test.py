import timeit

import numpy as np
import pyarrow as pa
from pyarrow import compute

# build a big table: 8 columns × 1 000 000 rows
N = 10_000_000
table = pa.table(
    {f"c{i}": pa.array(np.arange(N, dtype=np.int32)) for i in range(8)}
)
# random row order
indices = pa.array(np.random.permutation(N), type=pa.int64())

# Method A: Table.take
time_a = timeit.timeit(lambda: table.take(indices), number=10)
print(f"Table.take: {time_a / 10:.3f} s per call")

# Method B: compute.take
time_b = timeit.timeit(lambda: compute.take(table, indices), number=10)
print(f"compute.take: {time_b / 10:.3f} s per call")
