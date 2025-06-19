import random as rd
import numpy as np
import matplotlib.pyplot as plt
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
iterations1 = 1000
counts1 = np.zeros((n1, n1), dtype=int)
indices1 = list(range(1, n1 + 1))

for _ in range(iterations1):
    shuffled = fisher_yates(indices1)
    for position, value in enumerate(shuffled):
        counts1[value - 1][position] += 1

normalized1 = counts1 / iterations1

plt.figure(figsize=(12, 12))
sns.heatmap(normalized1, cmap="RdYlGn", square=True,
            xticklabels=2, yticklabels=2, vmin=1/n1 - 0.05, vmax=1/n1 + 0.05, cbar=False)
plt.title("Shuffle Bias Matrix (Full Fisher-Yates Shuffle, 60 Elements, 1000 Iterations)")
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
# sns.heatmap(bias2, cmap="RdYlGn", square=True, vmin=-0.015, vmax=0.015 + 0.2, cbar=False)
# plt.title(f"Shuffle Bias Matrix (Chunked Fisher-Yates, {n2} elements, chunk size {chunk_size})")
# plt.xlabel("Final Position (j)")
# plt.ylabel("Original Value (i)")
# plt.tight_layout()
# plt.show()