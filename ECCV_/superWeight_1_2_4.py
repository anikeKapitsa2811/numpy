"""
SUPERWEIGHT COMPARISON WITH LOSSES
Methods:
1) GACS  - Gradient–Activation Coupled Superweights
3) NSS   - Noise Sensitivity Superweights
4) RCS   - Redundancy Collapse Superweights
"""

import numpy as np

# ======================================================
# 1. DATASET
# ======================================================
np.random.seed(0)

N = 100
D_in = 3
H1 = 8
H2 = 8
D_out = 1

X = np.random.randn(N, D_in)
true_w = np.array([[2.0], [0.0], [0.0]])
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
# 5. BASELINE LOSS
# ======================================================
base_loss = eval_model(W1, W2, W3)

# ======================================================
# 6. QUANTIZATION
# ======================================================
def quantize(W, bits=2):
    qmax = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(W)) / qmax if np.max(np.abs(W)) > 0 else 1.0
    return np.round(W / scale) * scale

loss_quant_all = eval_model(
    quantize(W1), quantize(W2), quantize(W3)
)

# ======================================================
# 7. METHOD 1 — GACS
# ======================================================
Z1, A1, Z2, A2, Y = forward(X, W1, W2, W3)
dY = 2 * (Y - y) / N

gacs_W3 = np.mean(np.abs(dY[:, None, :] * A2[:, :, None]), axis=0).T
sw_gacs_W3 = (0, np.argmax(gacs_W3))

dA2 = dY @ W3
dZ2 = dA2 * (Z2 > 0)
gacs_W2 = np.mean(np.abs(dZ2[:, :, None] * A1[:, None, :]), axis=0)
sw_gacs_W2 = np.unravel_index(np.argmax(gacs_W2), gacs_W2.shape)

dA1 = dZ2 @ W2
dZ1 = dA1 * (Z1 > 0)
gacs_W1 = np.mean(np.abs(dZ1[:, :, None] * X[:, None, :]), axis=0)
sw_gacs_W1 = np.unravel_index(np.argmax(gacs_W1), gacs_W1.shape)

W3_rm = W3.copy(); W3_rm[sw_gacs_W3] = 0
loss_gacs_remove = eval_model(W1, W2, W3_rm)

W3_q = quantize(W3); W3_q[sw_gacs_W3] = W3[sw_gacs_W3]
loss_gacs_quant_keep = eval_model(W1, W2, W3_q)

# ======================================================
# 8. METHOD 3 — NSS
# ======================================================
eps = 1e-3

def nss(W, layer):
    S = np.zeros_like(W)
    for idx in np.ndindex(W.shape):
        Wp = W.copy()
        Wp[idx] += eps
        if layer == 1:
            loss = eval_model(Wp, W2, W3)
        elif layer == 2:
            loss = eval_model(W1, Wp, W3)
        else:
            loss = eval_model(W1, W2, Wp)
        S[idx] = abs(loss - base_loss) / eps
    return S

sw_nss_W1 = np.unravel_index(np.argmax(nss(W1, 1)), W1.shape)
sw_nss_W2 = np.unravel_index(np.argmax(nss(W2, 2)), W2.shape)
sw_nss_W3 = np.unravel_index(np.argmax(nss(W3, 3)), W3.shape)

W3_rm = W3.copy(); W3_rm[sw_nss_W3] = 0
loss_nss_remove = eval_model(W1, W2, W3_rm)

W3_q = quantize(W3); W3_q[sw_nss_W3] = W3[sw_nss_W3]
loss_nss_quant_keep = eval_model(W1, W2, W3_q)

# ======================================================
# 9. METHOD 4 — RCS
# ======================================================
def rcs_score(W, layer, steps=30):
    scores = np.zeros_like(W)
    for idx in np.ndindex(W.shape):
        W1c, W2c, W3c = W1.copy(), W2.copy(), W3.copy()
        if layer == 1: W1c[idx] = 0
        if layer == 2: W2c[idx] = 0
        if layer == 3: W3c[idx] = 0

        for _ in range(steps):
            Z1, A1, Z2, A2, Y = forward(X, W1c, W2c, W3c)
            dY = 2 * (Y - y) / N
            dW3 = dY.T @ A2
            dA2 = dY @ W3c
            dZ2 = dA2 * (Z2 > 0)
            dW2 = dZ2.T @ A1
            dA1 = dZ2 @ W2c
            dZ1 = dA1 * (Z1 > 0)
            dW1 = dZ1.T @ X
            W1c -= lr * dW1
            W2c -= lr * dW2
            W3c -= lr * dW3

        scores[idx] = eval_model(W1c, W2c, W3c)
    return scores

sw_rcs_W1 = np.unravel_index(np.argmax(rcs_score(W1, 1)), W1.shape)
sw_rcs_W2 = np.unravel_index(np.argmax(rcs_score(W2, 2)), W2.shape)
sw_rcs_W3 = np.unravel_index(np.argmax(rcs_score(W3, 3)), W3.shape)

W3_rm = W3.copy(); W3_rm[sw_rcs_W3] = 0
loss_rcs_remove = eval_model(W1, W2, W3_rm)

W3_q = quantize(W3); W3_q[sw_rcs_W3] = W3[sw_rcs_W3]
loss_rcs_quant_keep = eval_model(W1, W2, W3_q)

# ======================================================
# 10. FINAL OUTPUT
# ======================================================
print("\n===== BASELINE =====")
print("Baseline loss:", base_loss)
print("Quantize ALL loss:", loss_quant_all)

print("\n===== METHOD 1: GACS =====")
print("Remove SW loss:", loss_gacs_remove)
print("Quantize except SW loss:", loss_gacs_quant_keep)
print("Superweights:", sw_gacs_W1, sw_gacs_W2, sw_gacs_W3)

print("\n===== METHOD 3: NSS =====")
print("Remove SW loss:", loss_nss_remove)
print("Quantize except SW loss:", loss_nss_quant_keep)
print("Superweights:", sw_nss_W1, sw_nss_W2, sw_nss_W3)

print("\n===== METHOD 4: RCS =====")
print("Remove SW loss:", loss_rcs_remove)
print("Quantize except SW loss:", loss_rcs_quant_keep)
print("Superweights:", sw_rcs_W1, sw_rcs_W2, sw_rcs_W3)
