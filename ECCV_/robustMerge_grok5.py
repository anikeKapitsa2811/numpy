import numpy as np
from numpy.linalg import svd

np.random.seed(42)

# (Same user parameters block as in Concept 2 – copy-paste it here if needed)

# Data, forward, mse, train base, train lora (same as above – copy those sections)

# Multi-layer propagation
def robust_merge_layer(loras, prev_delta=None):
    pruned_As = []
    pruned_Bs = []
    S_list = []
    for A, B in loras:
        abs_A = np.abs(A)
        thresh_A = np.percentile(abs_A[abs_A > 0], prune_rate * 100) if np.any(abs_A > 0) else 0
        A_p = A * (abs_A >= thresh_A)
        abs_B = np.abs(B)
        thresh_B = np.percentile(abs_B[abs_B > 0], prune_rate * 100) if np.any(abs_B > 0) else 0
        B_p = B * (abs_B >= thresh_B)
        pruned_As.append(A_p)
        pruned_Bs.append(B_p)
        S = np.zeros(rank)
        for i in range(rank):
            num = np.sum(np.abs(A[i]))
            den = np.sum(np.abs(A_p[i])) + 1e-12
            S[i] = num / den
        S_list.append(S)
    # Propagate from previous layer
    if prev_delta is not None:
        _, s_prev, _ = svd(prev_delta)
        s_norm = s_prev / (np.max(s_prev) + 1e-12)
        for i in range(len(S_list)):
            S_list[i] *= np.mean(s_norm)  # scale current S by previous robustness
    S_mean = np.mean(np.stack(S_list), axis=0) + 1e-12
    norm_S = [S / S_mean for S in S_list]
    delta = np.zeros_like(pruned_Bs[0] @ pruned_As[0])
    for A_p, B_p, S_norm in zip(pruned_As, pruned_Bs, norm_S):
        delta += lambda_merge * (B_p @ np.diag(S_norm) @ A_p)
    return delta

print("Performing Multi-Layer Propagate RobustMerge...")
delta1 = robust_merge_layer([loraA_1, loraB_1])
delta2 = robust_merge_layer([loraA_2, loraB_2], prev_delta=delta1)
delta3 = robust_merge_layer([loraA_3, loraB_3], prev_delta=delta2)

W1_merged = W1 + delta1
W2_merged = W2 + delta2
W3_merged = W3 + delta3

print("\n" + "═"*70)
print("MULTI-LAYER PROPAGATE ROBUSTMERGE RESULTS")
print("═"*70)
print(f"Merged on Task A: {mse(forward(X, W1_merged, W2_merged, W3_merged)[0], y_A):.6f}")
print(f"Merged on Task B: {mse(forward(X, W1_merged, W2_merged, W3_merged)[0], y_B):.6f}")
print("═"*70)