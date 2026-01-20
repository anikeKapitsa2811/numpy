#!/usr/bin/env python3
"""
robustMerge_experiments.py

Runs controlled experiments to evaluate neuron alignment + averaging for merging
two independently-trained MLPs. Produces baselines and aggregated statistics.

Requires:
    numpy
    scipy

Usage:
    python robustMerge_experiments.py
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
import time

np.set_printoptions(precision=6, suppress=True)

# -------------------------
# CONFIG
# -------------------------
TRIALS = 10              # number of independent experiment trials
N_train = 200
N_val = 200
D_in = 3
H1 = 8
H2 = 8
D_out = 1

LR = 0.03
EPOCHS = 600

CAL_SIZE = 100          # calibration examples used for matching (can vary in further runs)
FT_EPOCHS = 300         # fine-tune epochs (small, used as ablation)
FT_LR = 0.02

RANDOM_PERMUTATIONS = 5  # how many random permutations to average for that baseline

# -------------------------
# UTILS: network, training
# -------------------------
def relu(x): return np.maximum(0, x)

def forward(X, W1, W2, W3):
    Z1 = X @ W1.T
    A1 = relu(Z1)
    Z2 = A1 @ W2.T
    A2 = relu(Z2)
    Y = A2 @ W3.T
    return Z1, A1, Z2, A2, Y

def mse(y_hat, y):
    return float(np.mean((y_hat - y) ** 2))

def train_mlp(X, y, seed=0, epochs=EPOCHS, lr=LR):
    rng = np.random.RandomState(seed)
    W1 = rng.randn(H1, D_in) * 0.1
    W2 = rng.randn(H2, H1) * 0.1
    W3 = rng.randn(D_out, H2) * 0.1

    N = X.shape[0]
    for _ in range(epochs):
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
    return W1, W2, W3

# -------------------------
# DATA: Two distributions
# -------------------------
def generate_dataset(seed, true_w, N):
    rng = np.random.RandomState(seed)
    X = rng.randn(N, D_in)
    y = X @ true_w + 0.1 * rng.randn(N, D_out)
    return X, y

true_w_A = np.array([[2.0], [0.0], [0.0]])
true_w_B = np.array([[0.0], [2.0], [0.0]])

# -------------------------
# Matching and permutation
# -------------------------
def match_neurons_by_activation(X_cal, WA, WB, layer='W1'):
    if layer == 'W1':
        _, A1A, _, _, _ = forward(X_cal, WA['W1'], WA['W2'], WA['W3'])
        _, A1B, _, _, _ = forward(X_cal, WB['W1'], WB['W2'], WB['W3'])
        A = A1A; B = A1B
    elif layer == 'W2':
        _, _, _, A2A, _ = forward(X_cal, WA['W1'], WA['W2'], WA['W3'])
        _, _, _, A2B, _ = forward(X_cal, WB['W1'], WB['W2'], WB['W3'])
        A = A2A; B = A2B
    else:
        raise ValueError("layer must be 'W1' or 'W2'")

    H = A.shape[1]
    cost = np.zeros((H, H))
    for i in range(H):
        ai = A[:, i]
        ai_std = ai.std() if ai.std() != 0 else 1.0
        ai_n = (ai - ai.mean()) / ai_std
        for j in range(H):
            bj = B[:, j]
            bj_std = bj.std() if bj.std() != 0 else 1.0
            bj_n = (bj - bj.mean()) / bj_std
            corr = float(np.dot(ai_n, bj_n) / len(ai_n))
            cost[i, j] = -abs(corr)
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = np.zeros(H, dtype=int)
    perm[row_ind] = col_ind
    # matching quality: average absolute correlation of matched pairs
    matched_corrs = []
    for i in range(H):
        matched_corrs.append(-cost[i, perm[i]])
    match_quality = float(np.mean(matched_corrs))
    return perm, match_quality

def permute_layer_weights(WB, perm, layer='W1'):
    W = {k: WB[k].copy() for k in WB}
    if layer == 'W1':
        W['W1'] = W['W1'][perm, :]
        W['W2'] = W['W2'][:, perm]
    elif layer == 'W2':
        W['W2'] = W['W2'][perm, :]
        W['W3'] = W['W3'][:, perm]
    return W

# -------------------------
# Merge strategies
# -------------------------
def merge_mean(WA, WB):
    return {k: 0.5 * (WA[k] + WB[k]) for k in WA}

def random_permute_and_merge(WA, WB, rng):
    perm1 = rng.permutation(H1)
    WBr = permute_layer_weights(WB, perm1, layer='W1')
    perm2 = rng.permutation(H2)
    WBr = permute_layer_weights(WBr, perm2, layer='W2')
    return merge_mean(WA, WBr)

# -------------------------
# Fine-tune small set
# -------------------------
def fine_tune(W1, W2, W3, X_ft, y_ft, ft_epochs=FT_EPOCHS, ft_lr=FT_LR):
    W1 = W1.copy(); W2 = W2.copy(); W3 = W3.copy()
    N = X_ft.shape[0]
    for _ in range(ft_epochs):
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

# -------------------------
# Single trial run
# -------------------------
def run_trial(trial_idx, rng):
    # generate train/val
    X_A_tr, y_A_tr = generate_dataset(seed=1000 + trial_idx, true_w=true_w_A, N=N_train)
    X_A_val, y_A_val = generate_dataset(seed=2000 + trial_idx, true_w=true_w_A, N=N_val)
    X_B_tr, y_B_tr = generate_dataset(seed=3000 + trial_idx, true_w=true_w_B, N=N_train)
    X_B_val, y_B_val = generate_dataset(seed=4000 + trial_idx, true_w=true_w_B, N=N_val)

    # calibration
    X_cal = np.vstack([
        generate_dataset(seed=5000 + trial_idx, true_w=true_w_A, N=CAL_SIZE//2)[0],
        generate_dataset(seed=6000 + trial_idx, true_w=true_w_B, N=CAL_SIZE//2)[0],
    ])
    y_cal = np.vstack([
        generate_dataset(seed=5000 + trial_idx, true_w=true_w_A, N=CAL_SIZE//2)[1],
        generate_dataset(seed=6000 + trial_idx, true_w=true_w_B, N=CAL_SIZE//2)[1],
    ])

    # train models A and B
    W1_A, W2_A, W3_A = train_mlp(X_A_tr, y_A_tr, seed=10 + trial_idx)
    W1_B, W2_B, W3_B = train_mlp(X_B_tr, y_B_tr, seed=20 + trial_idx)

    WA = {'W1': W1_A, 'W2': W2_A, 'W3': W3_A}
    WB = {'W1': W1_B, 'W2': W2_B, 'W3': W3_B}

    # Baselines
    def eval_on_both(W1, W2, W3):
        _, _, _, _, YA = forward(X_A_val, W1, W2, W3)
        _, _, _, _, YB = forward(X_B_val, W1, W2, W3)
        return mse(YA, y_A_val), mse(YB, y_B_val)

    lossA_onA, lossA_onB = eval_on_both(W1_A, W2_A, W3_A)
    lossB_onA, lossB_onB = eval_on_both(W1_B, W2_B, W3_B)

    # Naive average (no permutation)
    naive = merge_mean(WA, WB)
    loss_naive_A, loss_naive_B = eval_on_both(naive['W1'], naive['W2'], naive['W3'])

    # Random-permutation baseline
    rand_losses_A = []
    rand_losses_B = []
    for _ in range(RANDOM_PERMUTATIONS):
        Wrand = random_permute_and_merge(WA, WB, rng)
        la, lb = eval_on_both(Wrand['W1'], Wrand['W2'], Wrand['W3'])
        rand_losses_A.append(la); rand_losses_B.append(lb)
    rand_mean_A = float(np.mean(rand_losses_A))
    rand_mean_B = float(np.mean(rand_losses_B))

    # Aligned merging
    perm1, q1 = match_neurons_by_activation(X_cal, WA, WB, layer='W1')
    WBp = permute_layer_weights(WB, perm1, layer='W1')
    perm2, q2 = match_neurons_by_activation(X_cal, WA, WBp, layer='W2')
    WBp = permute_layer_weights(WBp, perm2, layer='W2')
    match_quality = 0.5 * (q1 + q2)

    M_aligned = merge_mean(WA, WBp)
    loss_aligned_A, loss_aligned_B = eval_on_both(M_aligned['W1'], M_aligned['W2'], M_aligned['W3'])

    # Optional fine-tune merged model on small combined set
    X_ft = np.vstack([X_A_tr[:50], X_B_tr[:50]])
    y_ft = np.vstack([y_A_tr[:50], y_B_tr[:50]])
    W1_ft, W2_ft, W3_ft = fine_tune(M_aligned['W1'], M_aligned['W2'], M_aligned['W3'], X_ft, y_ft, ft_epochs=FT_EPOCHS, ft_lr=FT_LR)
    loss_aligned_ft_A, loss_aligned_ft_B = eval_on_both(W1_ft, W2_ft, W3_ft)

    # Output correlations on calibration set (A and B outputs)
    _, _, _, _, YA_cal = forward(X_cal, W1_A, W2_A, W3_A)
    _, _, _, _, YB_cal = forward(X_cal, W1_B, W2_B, W3_B)
    _, _, _, _, YM_cal = forward(X_cal, M_aligned['W1'], M_aligned['W2'], M_aligned['W3'])
    corr_A_B = np.corrcoef(YA_cal.ravel(), YB_cal.ravel())[0,1]
    corr_A_M = np.corrcoef(YA_cal.ravel(), YM_cal.ravel())[0,1]
    corr_B_M = np.corrcoef(YB_cal.ravel(), YM_cal.ravel())[0,1]

    return {
        'lossA_onA': lossA_onA, 'lossA_onB': lossA_onB,
        'lossB_onA': lossB_onA, 'lossB_onB': lossB_onB,
        'loss_naive_A': loss_naive_A, 'loss_naive_B': loss_naive_B,
        'rand_mean_A': rand_mean_A, 'rand_mean_B': rand_mean_B,
        'loss_aligned_A': loss_aligned_A, 'loss_aligned_B': loss_aligned_B,
        'loss_aligned_ft_A': loss_aligned_ft_A, 'loss_aligned_ft_B': loss_aligned_ft_B,
        'match_quality': match_quality,
        'corr_A_B': float(corr_A_B), 'corr_A_M': float(corr_A_M), 'corr_B_M': float(corr_B_M)
    }

# -------------------------
# Run multiple trials & aggregate
# -------------------------
def main():
    rng_global = np.random.default_rng(0)
    results = []
    t0 = time.time()
    for t in range(TRIALS):
        rng = np.random.RandomState(100 + t)
        print(f"\n=== Trial {t+1}/{TRIALS} ===")
        r = run_trial(t, rng)
        results.append(r)
        # per-trial print
        print(f"A_onA {r['lossA_onA']:.6f}  B_onB {r['lossB_onB']:.6f}")
        print(f"Naive merged: A {r['loss_naive_A']:.6f}  B {r['loss_naive_B']:.6f}")
        print(f"Random-avg merged (mean): A {r['rand_mean_A']:.6f}  B {r['rand_mean_B']:.6f}")
        print(f"Aligned merged no-FT: A {r['loss_aligned_A']:.6f}  B {r['loss_aligned_B']:.6f}")
        print(f"Aligned merged +FT: A {r['loss_aligned_ft_A']:.6f}  B {r['loss_aligned_ft_B']:.6f}")
        print(f"Match quality (avg corr) {r['match_quality']:.4f}  corr(A,B) {r['corr_A_B']:.4f}")

    dt = time.time() - t0
    print(f"\nAll trials done in {dt:.1f}s\n")

    # aggregate metrics
    keys = list(results[0].keys())
    agg = {}
    for k in keys:
        vals = np.array([res[k] for res in results])
        agg[k + '_mean'] = float(vals.mean())
        agg[k + '_std'] = float(vals.std())

    # print summary table of key comparisons
    print("===== AGGREGATED RESULTS (mean ± std) =====")
    def p(k): return f"{agg[k+'_mean']:.4f} ± {agg[k+'_std']:.4f}"
    print("Model A on A:        ", p('lossA_onA'))
    print("Model B on B:        ", p('lossB_onB'))
    print("Naive merged A / B:  ", p('loss_naive_A'), "/", p('loss_naive_B'))
    print("Random merged A / B: ", p('rand_mean_A'), "/", p('rand_mean_B'))
    print("Aligned merged A / B:", p('loss_aligned_A'), "/", p('loss_aligned_B'))
    print("Aligned+FT A / B:    ", p('loss_aligned_ft_A'), "/", p('loss_aligned_ft_B'))
    print("Avg match quality:   ", p('match_quality'))
    print("Avg corr(A,B):       ", p('corr_A_B'))

if __name__ == "__main__":
    main()