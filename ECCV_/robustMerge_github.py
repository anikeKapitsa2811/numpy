"""
End-to-end RobustMerge demo for the MLP in your repo.

- Trains two separate MLPs on different data distributions
- Matches neurons layer-wise using activations on a calibration set (Hungarian)
- Permutes and merges weights (simple mean)
- Evaluates merged model on both datasets, with optional short fine-tuning

Requires:
    numpy
    scipy
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

np.random.seed(0)

# ======================================================
# CONFIG / ARCHITECTURE
# ======================================================
N_train = 200
N_val = 200
D_in = 3
H1 = 8
H2 = 8
D_out = 1

lr = 0.03
epochs = 600

# ======================================================
# UTILITIES: forward, loss, training
# ======================================================
def relu(x):
    return np.maximum(0, x)

def forward(X, W1, W2, W3):
    Z1 = X @ W1.T        # (N, H1)
    A1 = relu(Z1)
    Z2 = A1 @ W2.T       # (N, H2)
    A2 = relu(Z2)
    Y = A2 @ W3.T        # (N, D_out)
    return Z1, A1, Z2, A2, Y

def mse(y_hat, y):
    return float(np.mean((y_hat - y) ** 2))

def train_mlp(X, y, seed=0, epochs=epochs, lr=lr, verbose=False):
    rng = np.random.RandomState(seed)
    W1 = rng.randn(H1, D_in) * 0.1
    W2 = rng.randn(H2, H1) * 0.1
    W3 = rng.randn(D_out, H2) * 0.1

    N = X.shape[0]
    for e in range(epochs):
        Z1, A1, Z2, A2, Y = forward(X, W1, W2, W3)
        dY = 2 * (Y - y) / N

        dW3 = dY.T @ A2
        dA2 = dY @ W3
        dZ2 = dA2 * (Z2 > 0)

        dW2 = dZ2.T @ A1
        dA1 = dZ2 @ W2
        dZ1 = dA1 * (Z1 > 0)

        dW1 = dZ1.T @ X

        W1 -= lr * dW1
        W2 -= lr * dW2
        W3 -= lr * dW3

        if verbose and (e % 200 == 0):
            loss = mse(Y, y)
            print(f"Epoch {e} loss {loss:.6f}")

    return W1, W2, W3

# ======================================================
# DATA GENERATION: two different underlying tasks
# ======================================================
def generate_dataset(seed, true_w, N=N_train):
    rng = np.random.RandomState(seed)
    X = rng.randn(N, D_in)
    y = X @ true_w + 0.1 * rng.randn(N, D_out)
    return X, y

# Two different true weight vectors -> different functions
true_w_A = np.array([[2.0], [0.0], [0.0]])   # model A focuses on input 0
true_w_B = np.array([[0.0], [2.0], [0.0]])   # model B focuses on input 1

# train + val sets for each distribution
X_A_tr, y_A_tr = generate_dataset(seed=1, true_w=true_w_A, N=N_train)
X_A_val, y_A_val = generate_dataset(seed=11, true_w=true_w_A, N=N_val)

X_B_tr, y_B_tr = generate_dataset(seed=2, true_w=true_w_B, N=N_train)
X_B_val, y_B_val = generate_dataset(seed=22, true_w=true_w_B, N=N_val)

# Small calibration set drawn from both distributions (used for matching)
X_cal = np.vstack([
    generate_dataset(seed=101, true_w=true_w_A, N=50)[0],
    generate_dataset(seed=202, true_w=true_w_B, N=50)[0],
])
y_cal = np.vstack([
    generate_dataset(seed=101, true_w=true_w_A, N=50)[1],
    generate_dataset(seed=202, true_w=true_w_B, N=50)[1],
])

# ======================================================
# Train two separate models
# ======================================================
print("Training model A on distribution A...")
W1_A, W2_A, W3_A = train_mlp(X_A_tr, y_A_tr, seed=10, epochs=epochs, lr=lr, verbose=False)
print("Training model B on distribution B...")
W1_B, W2_B, W3_B = train_mlp(X_B_tr, y_B_tr, seed=20, epochs=epochs, lr=lr, verbose=False)

# Baseline evaluation
def eval_model_on_sets(W1, W2, W3):
    _, _, _, _, Y_A_val = forward(X_A_val, W1, W2, W3)
    _, _, _, _, Y_B_val = forward(X_B_val, W1, W2, W3)
    return mse(Y_A_val, y_A_val), mse(Y_B_val, y_B_val)

lossA_onA, lossA_onB = eval_model_on_sets(W1_A, W2_A, W3_A)
lossB_onA, lossB_onB = eval_model_on_sets(W1_B, W2_B, W3_B)

print("\n===== BASELINES =====")
print(f"Model A loss on A-val: {lossA_onA:.6f}")
print(f"Model A loss on B-val: {lossA_onB:.6f}")
print(f"Model B loss on A-val: {lossB_onA:.6f}")
print(f"Model B loss on B-val: {lossB_onB:.6f}")

# ======================================================
# Neuron matching using activations on calibration set
# ======================================================
def match_neurons_by_activation(X_cal, WA, WB, layer='W1'):
    # WA, WB are dicts with keys 'W1','W2','W3'
    # return permutation perm where perm[i] is the index in WB that matches neuron i in WA
    if layer == 'W1':
        _, A1A, _, _, _ = forward(X_cal, WA['W1'], WA['W2'], WA['W3'])
        _, A1B, _, _, _ = forward(X_cal, WB['W1'], WB['W2'], WB['W3'])
        A = A1A  # (N_cal, H1)
        B = A1B
    elif layer == 'W2':
        _, _, _, A2A, _ = forward(X_cal, WA['W1'], WA['W2'], WA['W3'])
        _, _, _, A2B, _ = forward(X_cal, WB['W1'], WB['W2'], WB['W3'])
        A = A2A  # (N_cal, H2)
        B = A2B
    else:
        raise ValueError("layer must be 'W1' or 'W2'")

    H = A.shape[1]
    cost = np.zeros((H, H))
    # cost = negative absolute correlation (we want to maximize abs correlation)
    for i in range(H):
        ai = A[:, i]
        ai_mean = ai.mean()
        ai_std = ai.std()
        if ai_std == 0:
            ai_std = 1.0
        ai_n = (ai - ai_mean) / ai_std
        for j in range(H):
            bj = B[:, j]
            bj_mean = bj.mean()
            bj_std = bj.std()
            if bj_std == 0:
                bj_std = 1.0
            bj_n = (bj - bj_mean) / bj_std
            # correlation approx:
            corr = float(np.dot(ai_n, bj_n) / len(ai_n))
            cost[i, j] = -abs(corr)
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = np.zeros(H, dtype=int)
    perm[row_ind] = col_ind
    return perm

def permute_layer_weights(WB, perm, layer='W1'):
    # permute WB in-place (returns new dict for clarity)
    W = {k: WB[k].copy() for k in WB}
    if layer == 'W1':
        # W1: rows are H1 neurons -> permute rows to align to A
        W['W1'] = W['W1'][perm, :]
        # W2 columns correspond to previous layer outputs -> permute columns of W2
        W['W2'] = W['W2'][:, perm]
    elif layer == 'W2':
        W['W2'] = W['W2'][perm, :]
        W['W3'] = W['W3'][:, perm]
    else:
        raise ValueError("layer must be 'W1' or 'W2'")
    return W

# Put weights into dicts
WA = {'W1': W1_A.copy(), 'W2': W2_A.copy(), 'W3': W3_A.copy()}
WB = {'W1': W1_B.copy(), 'W2': W2_B.copy(), 'W3': W3_B.copy()}

print("\nMatching & permuting neurons for layer W1...")
perm1 = match_neurons_by_activation(X_cal, WA, WB, layer='W1')
WB = permute_layer_weights(WB, perm1, layer='W1')

print("Matching & permuting neurons for layer W2...")
perm2 = match_neurons_by_activation(X_cal, WA, WB, layer='W2')
WB = permute_layer_weights(WB, perm2, layer='W2')

# ======================================================
# Merge weights (simple average)
# ======================================================
def merge_weights_mean(WA, WB):
    M = {}
    for k in ['W1', 'W2', 'W3']:
        M[k] = 0.5 * (WA[k] + WB[k])
    return M

M = merge_weights_mean(WA, WB)

# Evaluate merged model (no retraining)
lossM_onA, lossM_onB = eval_model_on_sets(M['W1'], M['W2'], M['W3'])
print("\n===== MERGED (NO FINE-TUNING) =====")
print(f"Merged loss on A-val: {lossM_onA:.6f}")
print(f"Merged loss on B-val: {lossM_onB:.6f}")

# ======================================================
# Optional: Small fine-tuning on combined calibration set
# ======================================================
def fine_tune(W1, W2, W3, X_ft, y_ft, ft_epochs=200, ft_lr=0.01):
    W1 = W1.copy()
    W2 = W2.copy()
    W3 = W3.copy()
    N = X_ft.shape[0]
    for e in range(ft_epochs):
        Z1, A1, Z2, A2, Y = forward(X_ft, W1, W2, W3)
        dY = 2 * (Y - y_ft) / N

        dW3 = dY.T @ A2
        dA2 = dY @ W3
        dZ2 = dA2 * (Z2 > 0)

        dW2 = dZ2.T @ A1
        dA1 = dZ2 @ W2
        dZ1 = dA1 * (Z1 > 0)

        dW1 = dZ1.T @ X_ft

        W1 -= ft_lr * dW1
        W2 -= ft_lr * dW2
        W3 -= ft_lr * dW3
    return W1, W2, W3

# Create a small combined fine-tune set (balanced)
X_ft = np.vstack([X_A_tr[:50], X_B_tr[:50]])
y_ft = np.vstack([y_A_tr[:50], y_B_tr[:50]])

W1_ft, W2_ft, W3_ft = fine_tune(M['W1'], M['W2'], M['W3'], X_ft, y_ft, ft_epochs=300, ft_lr=0.02)
lossM_ft_onA, lossM_ft_onB = eval_model_on_sets(W1_ft, W2_ft, W3_ft)

print("\n===== MERGED + FINE-TUNED =====")
print(f"Merged+FT loss on A-val: {lossM_ft_onA:.6f}")
print(f"Merged+FT loss on B-val: {lossM_ft_onB:.6f}")

# ======================================================
# Summary
# ======================================================
print("\n===== SUMMARY =====")
print(f"Model A on A-val:     {lossA_onA:.6f}")
print(f"Model B on B-val:     {lossB_onB:.6f}")
print(f"Merged no-FT on A:    {lossM_onA:.6f}")
print(f"Merged no-FT on B:    {lossM_onB:.6f}")
print(f"Merged FT on A:       {lossM_ft_onA:.6f}")
print(f"Merged FT on B:       {lossM_ft_onB:.6f}")