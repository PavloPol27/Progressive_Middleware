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
plt.title("Shuffle Bias Matrix (Full Fisher–Yates Shuffle, 100 Elements, 1000 Iterations)")
plt.xlabel("Final Position (j)")
plt.ylabel("Original Value (i)")
plt.tight_layout()
plt.show()

# Plot 2: First 10 elements shuffled out of 50 total
n2 = 50
k = 10
trials2 = 1000
counts2 = np.zeros((n2, n2))

for _ in range(trials2):
    arr = list(range(n2))
    for i in range(k - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        arr[i], arr[j] = arr[j], arr[i]
    for pos, val in enumerate(arr):
        counts2[val, pos] += 1

observed2 = counts2 / trials2
expected2 = np.full_like(observed2, 1 / n2)
diff2 = observed2 - expected2

plt.figure(figsize=(10, 10))
sns.heatmap(diff2, cmap="RdYlGn", vmin=1/n2 - 0.2, vmax=1/n2 + 0.2, cbar=False)
plt.title("Shuffle Bias Matrix (First chunk (10 Elements) Shuffled vs Global Uniform Expectation)")
plt.xlabel("Final Position (j)")
plt.ylabel("Original Index (i)")
plt.tight_layout()
plt.show()