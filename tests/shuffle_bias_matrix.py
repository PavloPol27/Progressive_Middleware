import random as rd

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Ensure reproducibility
rd.seed(42)
np.random.seed(42)


def fisher_yates(array):
    n = len(array)
    result = array.copy()
    for i in range(n - 1, 0, -1):
        j = rd.randint(0, i)
        result[i], result[j] = result[j], result[i]
    return result


# Plot 1: Full Fisher-Yates shuffle on 100 elements
n1 = 60
iterations1 = 1
counts1 = np.zeros((n1, n1), dtype=int)
indices1 = list(range(1, n1 + 1))

for _ in range(iterations1):
    shuffled = fisher_yates(indices1)
    for position, value in enumerate(shuffled):
        counts1[value - 1][position] += 1

M = counts1 / iterations1

# Uniform reference U
U = np.full((n1, n1), 1 / n1)

# 1. Total Variation Distance (TVD)
D_TVD = 1.0 / n1 * 0.5 * np.sum(np.abs(M - U))
Q = 1 - D_TVD

# 2. Kolmogorov–Smirnov Distance (average over rows)
D_KS_rows = []
for i in range(n1):
    empirical_cdf = np.cumsum(M[i])
    uniform_cdf = np.cumsum(U[i])
    D_KS_rows.append(np.max(np.abs(empirical_cdf - uniform_cdf)))
D_KS = np.mean(D_KS_rows)

# 3. Kullback–Leibler Divergence (average over rows)
D_KL_rows = []
for i in range(n1):
    mask = M[i] > 0
    D_KL_rows.append(np.sum(M[i, mask] * np.log(M[i, mask] / U[i, mask])))
D_KL = np.mean(D_KL_rows)

# Print results
print(f"Total Variation Distance (D_TVD): {D_TVD:.6f}")
print(f"Shuffle Quality Score (Q = 1 - D_TVD): {Q:.6f}")
print(
    f"Average KS Distance (D_KS): {D_KS:.6f}, (Q = 1 - D_KS): {1 - D_KS:.6f}"
)
print(f"Average KL Divergence (D_KL): {D_KL:.6f}")

plt.figure(figsize=(8, 8))
sns.heatmap(
    M,
    cmap="RdYlGn",
    square=True,
    xticklabels=2,
    yticklabels=2,
    vmin=1 / n1,
    vmax=1 / n1,
    cbar=True,
    cbar_kws={
        "shrink": 0.8,  # make it a bit smaller
        "label": "Empirical Probability",
    },
)
plt.title(
    "Shuffle Bias Matrix \nFull Fisher-Yates Shuffle," +
    f" 60 Elements, {iterations1} Independent Run"
)
plt.xlabel("Final Position (j)")
plt.ylabel("Original Value (i)")
plt.tight_layout()
plt.show()

# Plot 2: First 10 elements shuffled out of 50 total
# n2 = 60
# chunk_size = 5
# trials2 = 1000
# counts2 = np.zeros((n2, n2))

# for _ in range(trials2):
#     data = list(range(n2))
#     for start in range(0, n2, chunk_size):
#         end = min(start + chunk_size, n2)
#         chunk = data[start:end]
#         # Perform Fisher-Yates shuffle within chunk
#         for i in range(len(chunk) - 1, 0, -1):
#             j = np.random.randint(0, i + 1)
#             chunk[i], chunk[j] = chunk[j], chunk[i]
#         data[start:end] = chunk

#     # Update counts matrix
#     for final_pos, original_val in enumerate(data):
#         counts2[original_val, final_pos] += 1

# # Normalize
# normalized2 = counts2 / trials2
# expected_uniform2 = np.full_like(normalized2, 1/n2)
# bias2 = normalized2 - expected_uniform2

# # Plot
# plt.figure(figsize=(10, 10))
# sns.heatmap(
#     bias2,
#     cmap="RdYlGn",
#     square=True,
#     vmin=-0.015,
#     vmax=0.015 + 0.2,
#     cbar=False
# )
# plt.title(
#     f"Shuffle Bias Matrix (Chunked Fisher-Yates," +
#     f" {n2} elements, chunk size {chunk_size})"
# )
# plt.xlabel("Final Position (j)")
# plt.ylabel("Original Value (i)")
# plt.tight_layout()
# plt.show()
