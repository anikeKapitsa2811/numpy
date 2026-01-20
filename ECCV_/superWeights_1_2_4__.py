"""
FINAL SUPERWEIGHT COMPARISON SCRIPT

Includes:
- Baseline
- GACS
- NSS
- RCS
- ITS-C (Conditional Information-Theoretic Superweights)

For each method:
- Remove superweight loss
- Remove random W3 loss
- Quantize ALL loss
- Quantize except superweight loss
"""

import numpy as np

# ======================================================
# 1. DATASET
# ======================================================
import numpy as np

# ======================================================
# 1. DATASET
# ======================================================
np.random.seed(0)

N = 10000
D_in = 50
H1 = 50
H2 = 500
D_out = 1

X = np.random.randn(N, D_in)

# true_w automatically matches D_in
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
lr = 0.03
epochs = 600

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
# 6. METHOD 1 — GACS
# ======================================================
Z1, A1, Z2, A2, Y = forward(X, W1, W2, W3)
dY = 2 * (Y - y) / N
gacs_score = np.mean(np.abs(dY[:, None, :] * A2[:, :, None]), axis=0).T
sw_gacs = (0, np.argmax(gacs_score))

# ======================================================
# 7. METHOD 3 — NSS
# ======================================================
eps = 1e-3
sens = np.zeros_like(W3)
for j in range(H2):
    W3p = W3.copy()
    W3p[0, j] += eps
    sens[0, j] = abs(eval_model(W1, W2, W3p) - base_loss) / eps
sw_nss = (0, np.argmax(sens))

# ======================================================
# 8. METHOD 4 — RCS
# ======================================================
def rcs_score():
    scores = np.zeros_like(W3)
    for j in range(H2):
        W3c = W3.copy()
        W3c[0, j] = 0.0
        for _ in range(30):
            _, _, _, A2, Yc = forward(X, W1, W2, W3c)
            dYc = 2 * (Yc - y) / N
            dW3c = dYc.T @ A2
            W3c -= lr * dW3c
        scores[0, j] = eval_model(W1, W2, W3c)
    return scores

sw_rcs = (0, np.argmax(rcs_score()))

# ======================================================
# 9. METHOD 5 — ITS-C
# ======================================================
def conditional_entropy(Y, y):
    return np.log(np.var(Y - y) + 1e-8)

_, _, _, _, Y_base = forward(X, W1, W2, W3)
base_Hc = conditional_entropy(Y_base, y)

itsc_scores = np.zeros_like(W3)
for j in range(H2):
    W3r = W3.copy()
    W3r[0, j] = 0.0
    _, _, _, _, Yr = forward(X, W1, W2, W3r)
    itsc_scores[0, j] = conditional_entropy(Yr, y) - base_Hc

sw_its = (0, np.argmax(itsc_scores))

# ======================================================
# 10. RANDOM REMOVAL CONTROL
# ======================================================
rng = np.random.default_rng(0)

def random_remove(exclude):
    choices = [j for j in range(H2) if j != exclude[1]]
    j = rng.choice(choices)
    W3r = W3.copy()
    W3r[0, j] = 0.0
    return eval_model(W1, W2, W3r), (0, j)

# ======================================================
# 11. EVALUATION PRINTER
# ======================================================
def evaluate(name, sw):
    W3_sw = W3.copy()
    W3_sw[sw] = 0.0
    loss_sw = eval_model(W1, W2, W3_sw)

    loss_rand, rand_idx = random_remove(sw)

    W3_q_keep = quantize(W3)
    W3_q_keep[sw] = W3[sw]
    loss_q_keep = eval_model(W1, W2, W3_q_keep)

    print(f"\n===== METHOD: {name} =====")
    print("Superweight index          :", sw)
    print("Remove superweight loss    :", loss_sw)
    print("Remove random W3 loss      :", loss_rand)
    print("Quantize ALL loss          :", loss_quant_all)
    print("Quantize except SW loss    :", loss_q_keep)
    print("Random index used          :", rand_idx)

# ======================================================
# 12. FINAL OUTPUT
# ======================================================
print("\n===== BASELINE =====")
print("Baseline loss:", base_loss)

evaluate("GACS", sw_gacs)
evaluate("NSS", sw_nss)
evaluate("RCS", sw_rcs)
evaluate("ITS-C", sw_its)

# ======================================================
# 13. NEW EXPERIMENT — SUPERWEIGHT-ONLY LAST LAYER
# ======================================================
print("\n===== SUPERWEIGHT-ONLY LAST-LAYER EXPERIMENT =====")

def superweight_only_loss(sw):
    W3_only = np.zeros_like(W3)
    W3_only[sw] = W3[sw]
    return eval_model(W1, W2, W3_only)

print("GACS  | only superweight loss :", superweight_only_loss(sw_gacs))
print("NSS   | only superweight loss :", superweight_only_loss(sw_nss))
print("RCS   | only superweight loss :", superweight_only_loss(sw_rcs))
print("ITS-C | only superweight loss :", superweight_only_loss(sw_its))
