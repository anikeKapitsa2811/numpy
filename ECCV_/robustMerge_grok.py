# adaptive_prune_robust_merge_with_overlap_control.py
# Fully working version with ONE variable to control overlap (0.0 = zero overlap, 1.0 = identical tasks)

import numpy as np
from numpy.linalg import svd

np.random.seed(42)

# ──────────────────────────────────────────────────────────────
# USER PARAMETERS – Change anything here
# ──────────────────────────────────────────────────────────────
# The ONLY line you need to change to control overlap!
overlap_coef = 0.2   # ← CHANGE THIS! 0.0 = pure conflict, 0.7 = moderate, 0.9 = high, 1.0 = identical

# Other params (feel free to tweak)
N_samples     = 3000
D_in          = 30
H1            = 128
H2            = 128
D_out         = 1
rank          = 8
lambda_m      = 1.0
epochs_base   = 1000
lr_base       = 0.02
epochs_lora   = 600
lr_lora       = 0.01
base_prune_rate = 0.6       # adapts ±0.2 based on similarity
similarity_boost = 0.2      # max adjustment range

# ──────────────────────────────────────────────────────────────
# DATA – Now controlled by overlap_coef (no hardcoding!)
# ──────────────────────────────────────────────────────────────
X = np.random.randn(N_samples, D_in)
w_base = np.zeros((D_in, 1))
w_base[0] = 2.0
w_base[1] = 2.0

# Apply overlap_coef to create task similarity
w_A = w_base.copy(); w_A[0] *= 1.0;          w_A[1] *= overlap_coef
w_B = w_base.copy(); w_B[0] *= overlap_coef; w_B[1] *= 1.0
w_C = w_base.copy(); w_C[0] *= overlap_coef * 0.9; w_C[1] *= overlap_coef * 0.9  # slight variation for C

y_A = X @ w_A + 0.08 * np.random.randn(N_samples, 1)
y_B = X @ w_B + 0.08 * np.random.randn(N_samples, 1)
y_C = X @ w_C + 0.08 * np.random.randn(N_samples, 1)

tasks = [y_A, y_B, y_C]

print(f"Tasks generated with overlap_coef = {overlap_coef} → estimated cosine similarity ~{overlap_coef:.2f}")

# ──────────────────────────────────────────────────────────────
# UTILS (unchanged)
# ──────────────────────────────────────────────────────────────
def relu(x): return np.maximum(0, x)

def forward(X, W1, W2, W3):
    h1 = relu(X @ W1.T)
    h2 = relu(h1 @ W2.T)
    y = h2 @ W3.T
    return y, h1, h2

def mse(y_pred, y_true): return np.mean((y_pred - y_true) ** 2)

# ──────────────────────────────────────────────────────────────
# TRAIN BASE (neutral average)
# ──────────────────────────────────────────────────────────────
W1 = np.random.randn(H1, D_in) * 0.08
W2 = np.random.randn(H2, H1) * 0.08
W3 = np.random.randn(D_out, H2) * 0.08

y_avg = np.mean(tasks, axis=0)

print("Training base model...")
for ep in range(epochs_base):
    pred, h1, h2 = forward(X, W1, W2, W3)
    grad = 2 * (pred - y_avg) / N_samples
    dW3 = grad.T @ h2
    dh2 = grad @ W3
    dh2_relu = dh2 * (h2 > 0)
    dW2 = dh2_relu.T @ h1
    dh1 = dh2_relu @ W2
    dh1_relu = dh1 * (h1 > 0)
    dW1 = dh1_relu.T @ X
    W1 -= lr_base * dW1
    W2 -= lr_base * dW2
    W3 -= lr_base * dW3

    if ep % 200 == 0:
        print(f"  epoch {ep:4d} | base MSE A/B/C: {mse(pred, y_A):.5f} / {mse(pred, y_B):.5f} / {mse(pred, y_C):.5f}")

# ──────────────────────────────────────────────────────────────
# TRAIN LoRAs
# ──────────────────────────────────────────────────────────────
def train_lora(X, y, W1b, W2b, W3b):
    A1 = np.random.randn(rank, D_in) * 0.02
    B1 = np.zeros((H1, rank))
    A2 = np.random.randn(rank, H1) * 0.02
    B2 = np.zeros((H2, rank))
    A3 = np.random.randn(rank, H2) * 0.02
    B3 = np.zeros((D_out, rank))
    for ep in range(epochs_lora):
        W1 = W1b + B1 @ A1
        W2 = W2b + B2 @ A2
        W3 = W3b + B3 @ A3
        pred, h1, h2 = forward(X, W1, W2, W3)
        grad = 2 * (pred - y) / N_samples
        dW3 = grad.T @ h2
        dB3 = dW3 @ A3.T
        dA3 = B3.T @ dW3
        dh2 = grad @ W3
        dh2_relu = dh2 * (h2 > 0)
        dW2 = dh2_relu.T @ h1
        dB2 = dW2 @ A2.T
        dA2 = B2.T @ dW2
        dh1 = dh2_relu @ W2
        dh1_relu = dh1 * (h1 > 0)
        dW1 = dh1_relu.T @ X
        dB1 = dW1 @ A1.T
        dA1 = B1.T @ dW1
        B1 -= lr_lora * dB1
        A1 -= lr_lora * dA1
        B2 -= lr_lora * dB2
        A2 -= lr_lora * dA2
        B3 -= lr_lora * dB3
        A3 -= lr_lora * dA3
    return (A1, B1), (A2, B2), (A3, B3)

print("\nTraining LoRAs...")
loras = [train_lora(X, y, W1, W2, W3) for y in tasks]

# ──────────────────────────────────────────────────────────────
# ADAPTIVE ROBUSTMERGE
# ──────────────────────────────────────────────────────────────
def robust_merge_layer(lora_layer_list):
    num_tasks = len(lora_layer_list)

    adaptive_prunes = []
    for i in range(num_tasks):
        for j in range(i+1, num_tasks):
            delta_i = lora_layer_list[i][1] @ lora_layer_list[i][0]
            delta_j = lora_layer_list[j][1] @ lora_layer_list[j][0]
            flat_i = delta_i.flatten()
            flat_j = delta_j.flatten()
            norm_i = np.linalg.norm(flat_i)
            norm_j = np.linalg.norm(flat_j)
            sim = np.dot(flat_i, flat_j) / (norm_i * norm_j + 1e-12) if norm_i > 0 and norm_j > 0 else 0.0
            adaptive_prune = base_prune_rate - similarity_boost * sim
            adaptive_prunes.append(adaptive_prune)

    avg_prune = np.mean(adaptive_prunes) if adaptive_prunes else base_prune_rate
    print(f"  Adaptive avg prune rate for this layer: {avg_prune:.3f}")

    pruned_As = []
    pruned_Bs = []
    S_list = []

    for A, B in lora_layer_list:
        abs_A = np.abs(A)
        thresh_A = np.percentile(abs_A[abs_A > 0], avg_prune * 100) if np.any(abs_A > 0) else 0
        A_p = A * (abs_A >= thresh_A)

        abs_B = np.abs(B)
        thresh_B = np.percentile(abs_B[abs_B > 0], avg_prune * 100) if np.any(abs_B > 0) else 0
        B_p = B * (abs_B >= thresh_B)

        pruned_As.append(A_p)
        pruned_Bs.append(B_p)

        S = np.zeros(rank)
        for k in range(rank):
            num = np.sum(np.abs(A[k]))
            den = np.sum(np.abs(A_p[k])) + 1e-12
            S[k] = num / den
        S_list.append(S)

    S_mean = np.mean(np.stack(S_list), axis=0) + 1e-12
    norm_S = [S / S_mean for S in S_list]

    delta = np.zeros_like(pruned_Bs[0] @ pruned_As[0])
    for A_p, B_p, S_norm in zip(pruned_As, pruned_Bs, norm_S):
        delta += lambda_m * (B_p @ np.diag(S_norm) @ A_p)

    return delta

print("\nPerforming Adaptive RobustMerge...")
delta1 = robust_merge_layer([l[0] for l in loras])
delta2 = robust_merge_layer([l[1] for l in loras])
delta3 = robust_merge_layer([l[2] for l in loras])

W1_merged = W1 + delta1
W2_merged = W2 + delta2
W3_merged = W3 + delta3

# ──────────────────────────────────────────────────────────────
# RESULTS
# ──────────────────────────────────────────────────────────────
print("\n" + "═"*70)
print(f"ADAPTIVE ROBUSTMERGE RESULTS (overlap_coef = {overlap_coef})")
print("═"*70)
print(f"Merged on Task A: {mse(forward(X, W1_merged, W2_merged, W3_merged)[0], y_A):.6f}")
print(f"Merged on Task B: {mse(forward(X, W1_merged, W2_merged, W3_merged)[0], y_B):.6f}")
print(f"Merged on Task C: {mse(forward(X, W1_merged, W2_merged, W3_merged)[0], y_C):.6f}")
print("═"*70)