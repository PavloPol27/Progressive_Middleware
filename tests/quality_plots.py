import matplotlib.pyplot as plt
import numpy as np


def chunk_bounds_for_index(i, c):
    k = (i-1)//c  # 0-based chunk id
    start = k*c + 1
    end = (k+1)*c
    return start, end

def window_bounds_for_index(i, w):
    k = (i-1)//w
    start = k*w + 1
    end = (k+1)*w
    return start, end

def approach1_pmf(N, c, i):
    pmf = np.zeros(N, dtype=float)
    start, end = chunk_bounds_for_index(i, c)
    pmf[start-1:end] = 1.0/c
    return pmf

def approach2A_pmf(N, c, w, i):
    # Chunk-order only; within-chunk rank fixed across runs
    pmf = np.zeros(N, dtype=float)
    m = w // c
    r = ((i-1) % c) + 1  # fixed within-chunk rank 1..c
    w_start, w_end = window_bounds_for_index(i, w)
    for k in range(m):
        j = w_start + (k*c + (r-1))
        if 1 <= j <= N:
            pmf[j-1] = 1.0/m
    return pmf

def approach2B_pmf(N, c, w, i):
    # Re-randomize inside chunk every run + shuffle chunk order: uniform over window
    pmf = np.zeros(N, dtype=float)
    w_start, w_end = window_bounds_for_index(i, w)
    pmf[w_start-1:w_end] = 1.0/w
    return pmf

def approach3_pmf(N, w, i):
    # Concatenate then permute: uniform over window (same row-marginal as 2B)
    pmf = np.zeros(N, dtype=float)
    w_start, w_end = window_bounds_for_index(i, w)
    pmf[w_start-1:w_end] = 1.0/w
    return pmf

# Sliding buffer PMF u(i,j,B)
def u_pmf_for_record(N, B, i):
    u = np.zeros(N, dtype=float)
    j0 = max(1, i - B + 1)              # earliest emission index
    last_stream_j = max(0, N - B)       # last streaming index (0 => none)
    if j0 <= last_stream_j:
        jj = np.arange(j0, last_stream_j + 1)
        u[jj - 1] = (1.0 - 1.0/B) ** (jj - j0) * (1.0/B)
        S = (1.0 - 1.0/B) ** (last_stream_j - j0 + 1)
    else:
        S = 1.0
    if B > 0:
        flush_start = max(1, N - B + 1)
        u[flush_start - 1 : N] += S / B
    return u

def build_bias_matrix_sliding(N, B):
    M = np.zeros((N, N), dtype=float)
    for i in range(1, N+1):
        M[i-1, :] = u_pmf_for_record(N, B, i)
    return M

def Q4_from_sliding(N, B):
    M = build_bias_matrix_sliding(N, B)
    U = np.full_like(M, 1.0/N)
    D_tvd = (np.abs(M - U).sum()) / (2.0 * N)
    return 1.0 - D_tvd

# # ----------------- Parameters -----------------
# N_demo = 600
# c_demo = 20
# w_demo = 60  # window size; m = w/c = 3
# rng = np.random.default_rng(7)
# i_random = int(rng.integers(1, N_demo+1))

# # ----------------- Approach 1 -----------------
# pmf1 = approach1_pmf(N_demo, c_demo, i_random)
# x = np.arange(1, N_demo+1)

# plt.figure(figsize=(10, 3.5))
# plt.stem(x, pmf1, use_line_collection=True, basefmt=" ")
# plt.title(f"Approach 1 — PMF for a random record i={i_random} (N={N_demo}, c={c_demo})")
# plt.xlabel("Final position j")
# plt.ylabel("Probability")
# plt.tight_layout()
# out_a1 = "/mnt/data/approach1_pmf_random.png"
# plt.savefig(out_a1, dpi=160)
# plt.close()

# # ----------------- Approach 2 -----------------
# # 2A: single-file style (chunk-order only, fixed within-chunk rank)
# pmf2a = approach2A_pmf(N_demo, c_demo, w_demo, i_random)
# plt.figure(figsize=(10, 3.5))
# plt.stem(x, pmf2a, use_line_collection=True, basefmt=" ")
# plt.title(f"Approach 2A — Chunk-order only (single-file style) PMF for i={i_random} (N={N_demo}, w={w_demo}, c={c_demo})")
# plt.xlabel("Final position j")
# plt.ylabel("Probability")
# plt.tight_layout()
# out_a2a = "/mnt/data/approach2A_pmf_single_file.png"
# plt.savefig(out_a2a, dpi=160)
# plt.close()

# # 2B: multi-file style (re-shuffle inside chunk every run + chunk-order shuffle)
# pmf2b = approach2B_pmf(N_demo, c_demo, w_demo, i_random)
# plt.figure(figsize=(10, 3.5))
# plt.stem(x, pmf2b, use_line_collection=True, basefmt=" ")
# plt.title(f"Approach 2B — Re-shuffle inside chunks + chunk-order (multi-file) PMF for i={i_random} (N={N_demo}, w={w_demo}, c={c_demo})")
# plt.xlabel("Final position j")
# plt.ylabel("Probability")
# plt.tight_layout()
# out_a2b = "/mnt/data/approach2B_pmf_multi_file.png"
# plt.savefig(out_a2b, dpi=160)
# plt.close()

# # ----------------- Approach 3 vs 2B (why 3 is better) -----------------
# # Compare distance between two records from the same original chunk.
# def simulate_distances(w=60, c=20, T=8000, seed=0):
#     rng = np.random.default_rng(seed)
#     # choose two fixed indices from the same original chunk, e.g., positions 3 and 7 within the chunk
#     idx1, idx2 = 3, 7
#     m = w // c
#     d2b = []
#     d3 = []
#     for _ in range(T):
#         # 2B: choose block position in window, then random ranks within block
#         block_pos = rng.integers(0, m)  # which block in window
#         r1 = rng.integers(1, c+1)
#         r2 = rng.integers(1, c+1)
#         j1_2b = block_pos*c + r1
#         j2_2b = block_pos*c + r2
#         d2b.append(abs(j1_2b - j2_2b))
#         # 3: concatenate then uniform perm over all w
#         perm = rng.permutation(w) + 1  # 1..w
#         j1_3 = int(np.where(perm == idx1)[0][0] + 1)
#         j2_3 = int(np.where(perm == idx2)[0][0] + 1)
#         d3.append(abs(j1_3 - j2_3))
#     return np.array(d2b), np.array(d3)

# d2b, d3 = simulate_distances(w=w_demo, c=c_demo, T=12000, seed=2024)

# # Plot distances: 2B
# plt.figure(figsize=(8, 4))
# plt.hist(d2b, bins=np.arange(-0.5, c_demo+0.5, 1.0), density=True)
# plt.title(f"Approach 2B — Distance between two records from same original chunk (w={w_demo}, c={c_demo})")
# plt.xlabel("Absolute distance within window")
# plt.ylabel("Probability")
# plt.tight_layout()
# out_hist_2b = "/mnt/data/approach2B_distance_hist.png"
# plt.savefig(out_hist_2b, dpi=160)
# plt.close()

# # Plot distances: 3
# plt.figure(figsize=(8, 4))
# plt.hist(d3, bins=np.arange(-0.5, w_demo+0.5, 1.0), density=True)
# plt.title(f"Approach 3 — Distance between two records from same original chunk (w={w_demo}, c={c_demo})")
# plt.xlabel("Absolute distance within window")
# plt.ylabel("Probability")
# plt.tight_layout()
# out_hist_3 = "/mnt/data/approach3_distance_hist.png"
# plt.savefig(out_hist_3, dpi=160)
# plt.close()

# # ----------------- Approach 4: early/middle/late PMFs (3 separate plots) -----------------
# N4, B4 = 500, 50
# i_start, i_mid, i_end = 20, N4//2, N4-20

# for i_val, label in [(i_start, "early"), (i_mid, "middle"), (i_end, "late")]:
#     u = u_pmf_for_record(N4, B4, i_val)
#     plt.figure(figsize=(10, 3.5))
#     plt.plot(np.arange(1, N4+1), u, color='purple')
#     plt.title(f"Approach 4 — Output Position Probabilities for {label} record i={i_val} (N={N4}, B={B4})")
#     plt.xlabel("Output position j")
#     plt.ylabel("Probability")
#     plt.grid(True)
#     plt.tight_layout()
#     out = f"approach4_pmf_{label}.png"
#     plt.savefig(out, dpi=160)
#     plt.close()

out_a4_early = "approach4_pmf_early.png"
out_a4_middle = "approach4_pmf_middle.png"
out_a4_late = "approach4_pmf_late.png"

# ----------------- Bias matrix for sliding buffer (RdYlGn) -----------------
N_bm, B_bm = 200, 200
M = build_bias_matrix_sliding(N_bm, B_bm)
plt.figure(figsize=(7.5, 5))
plt.imshow(M, aspect='auto', origin='upper', cmap="RdYlGn")
plt.title(f"Sliding Reservoir Shuffle\nProbability Distribution Matrix M (N={N_bm}, B={B_bm})")
plt.xlabel("Final position j")
plt.ylabel("Original index i")
plt.colorbar(label="Probability")
plt.tight_layout()
plt.grid(False)
out_bmatrix = "sliding_bias_matrix_for_4_4.png"
plt.savefig(out_bmatrix, dpi=160)
plt.close()

# ----------------- Q4 vs B curves on 3 plots -----------------
def Q4_curve(N, B_values):
    qvals = []
    for B in B_values:
        qvals.append(Q4_from_sliding(N, int(B)))
    return np.array(B_values), np.array(qvals)

for Nq, tag in [(1000, "N1000")]:
    # choose B values increasing to N
    Bs = np.unique(np.array([1, 2, 5, 10, 20, 40, 60, 80, 100,
                            int(0.25*Nq), int(0.5*Nq), int(0.75*Nq), Nq]))
    Bs = Bs[Bs<=Nq]
    Bs.sort()
    B_grid, Q_grid = Q4_curve(Nq, Bs)
    plt.figure(figsize=(8, 4))
    plt.plot(B_grid, Q_grid, marker="o", linestyle='-', color='purple')
    plt.title(f"Approach 4 - Q4 vs Buffer Size B (N={Nq})")
    plt.xlabel("Buffer size B")
    plt.ylabel("Q4")
    plt.grid(True)
    plt.tight_layout()
    out_q = f"approach4_Q4_vs_B_{tag}.png"
    plt.savefig(out_q, dpi=160)
    plt.close()
