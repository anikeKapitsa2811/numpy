import numpy as np
import time

start_time = time.time()

# ======================================================
# 1. DATASET
# ======================================================
np.random.seed(0)

N = 10000
D_in = 1024
H1 = 256
H2 = 128
D_out = 1

X = np.random.randn(N, D_in)
true_w = np.random.randn(D_in, 1)
y = X @ true_w + 0.1 * np.random.randn(N, 1)

# ======================================================
# 2. MODEL PARAMETERS
# ======================================================
W1 = np.random.randn(H1, D_in) * 0.1
W2 = np.random.randn(H2, H1) * 0.1
W3 = np.random.randn(D_out, H2) * 0.1

# ======================================================
# 3. FORWARD + LOSS
# ======================================================
def forward(X, W1, W2, W3):
    Z1 = X @ W1.T
    A1 = np.maximum(0, Z1)
    Z2 = A1 @ W2.T
    A2 = np.maximum(0, Z2)
    Y = A2 @ W3.T
    return Z1, A1, Z2, A2, Y

def mse(y_hat, y):
    return np.mean((y_hat - y) ** 2)

def eval_model(W1m, W2m, W3m):
    _, _, _, _, Y = forward(X, W1m, W2m, W3m)
    return mse(Y, y)

# ======================================================
# 4. TRAIN NETWORK
# ======================================================
lr = 0.01
epochs = 1000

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

# ======================================================
# 5. BASELINE + QUANTIZATION
# ======================================================
base_loss = eval_model(W1, W2, W3)

def quantize(W, bits=2):
    qmax = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(W)) / qmax if np.max(np.abs(W)) > 0 else 1.0
    return np.round(W / scale) * scale

loss_quant_all = eval_model(
    quantize(W1), quantize(W2), quantize(W3)
)

# ======================================================
# 6. HELPERS
# ======================================================
def top_k_percent(score, percent=0.1):
    flat = score.flatten()
    k = max(1, int(len(flat) * percent))
    idx = np.argsort(flat)[-k:]
    return [(0, i) for i in idx]

def remove_indices(W, indices):
    Wn = W.copy()
    for idx in indices:
        Wn[idx] = 0.0
    return Wn

rng = np.random.default_rng(0)

def random_indices(k, exclude):
    candidates = [i for i in range(H2) if (0, i) not in exclude]
    chosen = rng.choice(candidates, size=k, replace=False)
    return [(0, i) for i in chosen]

def run_experiments(name, score, results_dict):
    sw_single = (0, np.argmax(score))
    sw_top10 = top_k_percent(score, 0.1)

    # single
    loss_sw = eval_model(W1, W2, remove_indices(W3, [sw_single]))
    loss_rand = eval_model(W1, W2, remove_indices(W3, random_indices(1, [sw_single])))

    W3_only = np.zeros_like(W3)
    W3_only[sw_single] = W3[sw_single]
    loss_only = eval_model(W1, W2, W3_only)

    W3_q = quantize(W3)
    W3_q[sw_single] = W3[sw_single]
    loss_q_keep = eval_model(W1, W2, W3_q)

    # top-10%
    loss_top10 = eval_model(W1, W2, remove_indices(W3, sw_top10))
    loss_top10_rand = eval_model(
        W1, W2, remove_indices(W3, random_indices(len(sw_top10), sw_top10))
    )

    W3_top10_only = np.zeros_like(W3)
    for idx in sw_top10:
        W3_top10_only[idx] = W3[idx]
    loss_top10_only = eval_model(W1, W2, W3_top10_only)

    W3_q_top10 = quantize(W3)
    for idx in sw_top10:
        W3_q_top10[idx] = W3[idx]
    loss_q_top10 = eval_model(W1, W2, W3_q_top10)

    print(f"\n===== METHOD: {name} =====")
    print("Single superweight index     :", sw_single)
    print("Remove single SW loss        :", loss_sw)
    print("Remove random loss           :", loss_rand)
    print("Only single SW kept loss     :", loss_only)
    print("Quantize except single SW    :", loss_q_keep)

    print("Top-10% count                :", len(sw_top10))
    print("Remove top-10% loss          :", loss_top10)
    print("Remove random top-10% loss   :", loss_top10_rand)
    print("Only top-10% kept loss       :", loss_top10_only)
    print("Quantize except top-10% loss :", loss_q_top10)

    # Save for table
    results_dict[name] = {
        "quant_except_top10": loss_q_top10,
        "top10_count": len(sw_top10)
    }

# ======================================================
# 7. METHOD SCORES + EXPERIMENTS
# ======================================================
_, _, _, A2, Y = forward(X, W1, W2, W3)
dY = 2 * (Y - y) / N

results = {}

# GACS
gacs_score = np.mean(np.abs(dY[:, None, :] * A2[:, :, None]), axis=0).T
run_experiments("GACS", gacs_score, results)

# NSS
eps = 1e-3
nss_score = np.zeros_like(W3)
for j in range(H2):
    Wp = W3.copy()
    Wp[0, j] += eps
    nss_score[0, j] = abs(eval_model(W1, W2, Wp) - base_loss) / eps
run_experiments("NSS", nss_score, results)

# RCS
rcs_score = np.zeros_like(W3)
for j in range(H2):
    Wc = W3.copy()
    Wc[0, j] = 0.0
    rcs_score[0, j] = eval_model(W1, W2, Wc)
run_experiments("RCS", rcs_score, results)

# ITS-C
def conditional_entropy(Y, y):
    return np.log(np.var(Y - y) + 1e-8)

_, _, _, _, Yb = forward(X, W1, W2, W3)
base_H = conditional_entropy(Yb, y)
its_score = np.zeros_like(W3)
for j in range(H2):
    Wc = W3.copy()
    Wc[0, j] = 0.0
    _, _, _, _, Yr = forward(X, W1, W2, Wc)
    its_score[0, j] = conditional_entropy(Yr, y) - base_H
run_experiments("ITS-C", its_score, results)

# ======================================================
# 8. PRINT BASELINE
# ======================================================
print("\n===== BASELINE =====")
print("Baseline loss:", f"{base_loss:.4f}")
print("Quantize ALL loss:", f"{loss_quant_all:.3f}")

# ======================================================
# 9. SUMMARY TABLE
# ======================================================
print("\n" + "="*60)
print("Table: Effect of Top-10% Superweights Under 2-Bit Quantization")
print("Method\tBaseline\tQuantize ALL \tQuantize Except Top-10% Loss")

methods = ["GACS", "NSS", "RCS", "ITS-C"]
for method in methods:
    q_except = results[method]["quant_except_top10"]
    reduction = (loss_quant_all - q_except) / loss_quant_all * 100 if loss_quant_all > 0 else 0
    
    if reduction > 80:
        imp = f"✅ Very Strong Yes (↓ ~{reduction:.1f}%)"
        concl = "Extremely strong recovery - best method"
    elif reduction > 70:
        imp = f"✅ Strong Yes (↓ ~{reduction:.1f}%)"
        concl = "Very good protection of performance"
    elif reduction > 40:
        imp = f"✅ Yes (↓ ~{reduction:.1f}%)"
        concl = "Good preservation with top-10%"
    else:
        imp = f"⚠️ Moderate (↓ ~{reduction:.1f}%)"
        concl = "Partial preservation only"

    if method == "NSS":
        concl = "NSS best identifies crucial weights at group level"

    print(f"{method}\t{base_loss:.4f}\t\t{loss_quant_all:.3f}\t\t{q_except:.3f}\t\t{imp}")

# ======================================================
# 10. EXECUTION TIME
# ======================================================
print("\n===== EXECUTION TIME =====")
print(f"Total execution time (minutes): {(time.time() - start_time)/60:.2f}")