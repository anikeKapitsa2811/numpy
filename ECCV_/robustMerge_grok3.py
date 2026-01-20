import numpy as np

np.random.seed(42)

# ──────────────────────────────────────────────────────────────
# USER PARAMETERS – Change anything here
# ──────────────────────────────────────────────────────────────
N_samples = 5000
D_in = 64
H1 = 256
H2 = 128
D_out = 1
rank = 32
prune_rate = 0.65
lambda_merge = 1.0
epochs_base = 1200
lr_base = 0.015
epochs_lora = 800
lr_lora = 0.008
superweight_keep_frac = 0.20  # Protect top 20% most important weights

overlap_coef = 0.75
feature_scale = 2.5
noise_std = 0.07
init_scale = 0.08

# ──────────────────────────────────────────────────────────────
# UTILS
# ──────────────────────────────────────────────────────────────
def relu(x): return np.maximum(0, x)
def forward(X, W1, W2, W3):
    h1 = relu(X @ W1.T)
    h2 = relu(h1 @ W2.T)
    y = h2 @ W3.T
    return y, h1, h2

def mse(y_pred, y_true): return np.mean((y_pred - y_true) ** 2)

# ──────────────────────────────────────────────────────────────
# DATA
# ──────────────────────────────────────────────────────────────
X = np.random.randn(N_samples, D_in)
w_base = np.zeros((D_in, 1))
w_base[0] = feature_scale
w_base[1] = feature_scale
w_A = w_base.copy(); w_A[0] *= 1.0; w_A[1] *= overlap_coef
w_B = w_base.copy(); w_B[0] *= overlap_coef; w_B[1] *= 1.0
y_A = X @ w_A + noise_std * np.random.randn(N_samples, 1)
y_B = X @ w_B + noise_std * np.random.randn(N_samples, 1)

# ──────────────────────────────────────────────────────────────
# TRAIN BASE
# ──────────────────────────────────────────────────────────────
W1 = np.random.randn(H1, D_in) * init_scale
W2 = np.random.randn(H2, H1) * init_scale
W3 = np.random.randn(D_out, H2) * init_scale
y_avg = (y_A + y_B) / 2

for _ in range(epochs_base):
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

# ──────────────────────────────────────────────────────────────
# TRAIN LoRA
# ──────────────────────────────────────────────────────────────
def train_lora(X, y, W1b, W2b, W3b):
    A1 = np.random.randn(rank, D_in) * 0.015
    B1 = np.zeros((H1, rank))
    A2 = np.random.randn(rank, H1) * 0.015
    B2 = np.zeros((H2, rank))
    A3 = np.random.randn(rank, H2) * 0.015
    B3 = np.zeros((D_out, rank))
    for _ in range(epochs_lora):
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

loraA_1, loraA_2, loraA_3 = train_lora(X, y_A, W1, W2, W3)
loraB_1, loraB_2, loraB_3 = train_lora(X, y_B, W1, W2, W3)

# Superweight detection (GACS-style)
def get_superweights(A, B, X, y):
    W = B @ A
    pred, h1, h2 = forward(X, W1, W2, W3)
    grad = 2 * (pred - y) / N_samples
    scores = np.abs(grad.T @ h2) * np.mean(np.abs(W), axis=0)
    flat_scores = scores.flatten()
    k = int(superweight_keep_frac * flat_scores.size)
    super_idx = np.argsort(flat_scores)[-k:]
    return super_idx  # flat indices

super_idx_A = get_superweights(*loraA_1, X, y_A)
super_idx_B = get_superweights(*loraB_1, X, y_B)

# Protect union of superweights
all_super = set(super_idx_A).union(super_idx_B)
protect_mask = np.zeros(rank * (D_in + H1 + H2 + D_out), dtype=bool)
protect_mask[list(all_super)] = True

# ──────────────────────────────────────────────────────────────
# ROBUSTMERGE WITH SUPERWEIGHT PROTECTION
# ──────────────────────────────────────────────────────────────
def robust_merge_layer(loras, protect_mask=None):
    pruned_As = []
    pruned_Bs = []
    S_list = []
    for A, B in loras:
        flat_AB = np.concatenate((A.flatten(), B.flatten()))
        flat_pruned = flat_AB.copy()
        # Protect superweights
        if protect_mask is not None:
            flat_pruned[protect_mask] = flat_AB[protect_mask]
        # Prune others
        non_prot = flat_pruned[~protect_mask]
        thresh = np.percentile(np.abs(non_prot[non_prot != 0]), prune_rate * 100) if np.any(non_prot != 0) else 0
        flat_pruned[~protect_mask] *= (np.abs(flat_pruned[~protect_mask]) >= thresh)
        A_p = flat_pruned[:A.size].reshape(A.shape)
        B_p = flat_pruned[A.size:].reshape(B.shape)
        pruned_As.append(A_p)
        pruned_Bs.append(B_p)
        S = np.zeros(rank)
        for i in range(rank):
            num = np.sum(np.abs(A[i]))
            den = np.sum(np.abs(A_p[i])) + 1e-12
            S[i] = num / den
        S_list.append(S)
    S_mean = np.mean(np.stack(S_list), axis=0) + 1e-12
    norm_S = [S / S_mean for S in S_list]
    delta = np.zeros_like(pruned_Bs[0] @ pruned_As[0])
    for A_p, B_p, S_norm in zip(pruned_As, pruned_Bs, norm_S):
        delta += lambda_merge * (B_p @ np.diag(S_norm) @ A_p)
    return delta

delta1 = robust_merge_layer([loraA_1, loraB_1], protect_mask)
delta2 = robust_merge_layer([loraA_2, loraB_2], protect_mask)
delta3 = robust_merge_layer([loraA_3, loraB_3], protect_mask)

W1_merged = W1 + delta1
W2_merged = W2 + delta2
W3_merged = W3 + delta3

print("\n" + "═"*70)
print("SUPERWEIGHT-PROTECTED ROBUSTMERGE RESULTS")
print("═"*70)
print(f"Merged on Task A: {mse(forward(X, W1_merged, W2_merged, W3_merged)[0], y_A):.6f}")
print(f"Merged on Task B: {mse(forward(X, W1_merged, W2_merged, W3_merged)[0], y_B):.6f}")
print("═"*70)