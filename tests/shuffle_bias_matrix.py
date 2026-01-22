import random as rd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm   # NEW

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

# --- Data ---
n1 = 60
iterations1 = 100
counts1 = np.zeros((n1, n1), dtype=int)
indices1 = list(range(1, n1 + 1))

for _ in range(iterations1):
    shuffled = fisher_yates(indices1)
    for position, value in enumerate(shuffled):
        counts1[value - 1][position] += 1

M = counts1 / iterations1

# Uniform reference (for metrics if you need them)
U = np.full((n1, n1), 1 / n1)

# --- Figure ---
plt.figure(figsize=(8, 8))

# NEW: larger, print-friendly fonts
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
})

p = 1.0 / n1
norm = TwoSlopeNorm(vmin=0.0, vcenter=p, vmax=1.0)   # 0→red, 1/N→yellow, 1→blue

ax = sns.heatmap(
    M,
    cmap="RdYlGn",           # keep your palette
    norm=norm,
    square=True,
    xticklabels=False,       # NEW: we’ll add sparse ticks manually
    yticklabels=False,       # NEW
    cbar=True,
    cbar_kws={"shrink": 0.85, "label": "p(i→j)"}
)

# NEW: sparse ticks every 10 on both axes
# tick_pos = np.arange(0, n1, 10) + 0.5
# ax.set_xticks(tick_pos)
# ax.set_xticklabels([str(t) for t in range(0, n1, 10)])
# ax.set_yticks(tick_pos)
# ax.set_yticklabels([str(t) for t in range(0, n1, 10)])

value = 1/n1
# Hardcode the legend to 3 values: 0, 1/N, 1
cbar = ax.collections[0].colorbar
cbar.set_ticks([0.0, value, 1.0])
cbar.set_ticklabels(["0", f"{value:.4f}", "1"])
cbar.ax.tick_params(labelsize=12)                 # NEW: bigger cb ticks
cbar.set_label("p(i→j)", fontsize=16)  # NEW

plt.title(f"T={iterations1}, N=60")
plt.xlabel("Final Position (j)", fontsize=16)     # NEW: larger label
plt.ylabel("Original Value (i)", fontsize=16)     # NEW: larger label
plt.tight_layout()
plt.show()


# import random as rd

# import matplotlib.pyplot as plt
# import numpy as np
# import seaborn as sns

# # Ensure reproducibility
# rd.seed(42)
# np.random.seed(42)


# def fisher_yates(array):
#     n = len(array)
#     result = array.copy()
#     for i in range(n - 1, 0, -1):
#         j = rd.randint(0, i)
#         result[i], result[j] = result[j], result[i]
#     return result


# # Plot 1: Full Fisher-Yates shuffle on 100 elements
# n1 = 60
# iterations1 = 1000000
# counts1 = np.zeros((n1, n1), dtype=int)
# indices1 = list(range(1, n1 + 1))

# for _ in range(iterations1):
#     shuffled = fisher_yates(indices1)
#     for position, value in enumerate(shuffled):
#         counts1[value - 1][position] += 1

# M = counts1 / iterations1

# # Uniform reference U
# U = np.full((n1, n1), 1 / n1)

# # 1. Total Variation Distance (TVD)
# D_TVD = 1.0 / n1 * 0.5 * np.sum(np.abs(M - U))
# Q = 1 - D_TVD

# # 2. Kolmogorov–Smirnov Distance (average over rows)
# D_KS_rows = []
# for i in range(n1):
#     empirical_cdf = np.cumsum(M[i])
#     uniform_cdf = np.cumsum(U[i])
#     D_KS_rows.append(np.max(np.abs(empirical_cdf - uniform_cdf)))
# D_KS = np.mean(D_KS_rows)

# # 3. Kullback–Leibler Divergence (average over rows)
# D_KL_rows = []
# for i in range(n1):
#     mask = M[i] > 0
#     D_KL_rows.append(np.sum(M[i, mask] * np.log(M[i, mask] / U[i, mask])))
# D_KL = np.mean(D_KL_rows)

# # Print results
# print(f"Total Variation Distance (D_TVD): {D_TVD:.6f}")
# print(f"Shuffle Quality Score (Q = 1 - D_TVD): {Q:.6f}")
# print(
#     f"Average KS Distance (D_KS): {D_KS:.6f}, (Q = 1 - D_KS): {1 - D_KS:.6f}"
# )
# print(f"Average KL Divergence (D_KL): {D_KL:.6f}")

# plt.figure(figsize=(8, 8))
# ax = sns.heatmap(
#     M,
#     cmap="RdYlGn",  # Red to Yellow to Green
#     square=True,
#     xticklabels=10,
#     yticklabels=10,
#     vmin=1 / n1,
#     vmax=1 / n1,
#     cbar=True,
#     cbar_kws={
#         "shrink": 0.8,  # make it a bit smaller
#         "label": "p(i→j)",
#     },
# )

# cbar = ax.collections[0].colorbar

# # Change font properties of the label
# cbar.set_label("p(i→j)",
#             fontsize=16,   # font size
# )

# plt.title(
#     f"T={iterations1}, N={n1}",fontsize=18
# )
# plt.xlabel("Output Position (j)", fontsize=18)
# plt.ylabel("Original Position (i)", fontsize=18)
# plt.tight_layout()
# plt.show()