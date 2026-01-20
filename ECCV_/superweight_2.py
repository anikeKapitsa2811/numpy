
"""
METHOD: Noise Sensitivity Superweights (NSS)
EXPERIMENTS:
1. Superweight removal
2. Full-model quantization
3. Selective quantization (skip superweights)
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
b1 = np.zeros(H1)

W2 = np.random.randn(H2, H1) * 0.1
b2 = np.zeros(H2)

W3 = np.random.randn(D_out, H2) * 0.1
b3 = np.zeros(D_out)

# ======================================================
# 3. FORWARD + LOSS
# ======================================================
def forward(X, W1, b1, W2, b2, W3, b3):
    Z1 = X @ W1.T + b1
    A1 = np.maximum(0, Z1)

    Z2 = A1 @ W2.T + b2
    A2 = np.maximum(0, Z2)

    Y = A2 @ W3.T + b3
    return Y

def mse(y_hat, y):
    return np.mean((y_hat - y) ** 2)

# ======================================================
# 4. TRAIN NETWORK
# ======================================================
lr = 0.03
epochs = 600

for _ in range(epochs):
    # forward
    Z1 = X @ W1.T
    A1 = np.maximum(0, Z1)

    Z2 = A1 @ W2.T
    A2 = np.maximum(0, Z2)

    Y = A2 @ W3.T

    # backward
    dY = 2 * (Y - y) / N

    dW3 = dY.T @ A2
    dA2 = dY @ W3
    dZ2 = dA2 * (Z2 > 0)

    dW2 = dZ2.T @ A1
    dA1 = dZ2 @ W2
    dZ1 = dA1 * (Z1 > 0)

    dW1 = dZ1.T @ X

    # update
    W1 -= lr * dW1
    W2 -= lr * dW2
    W3 -= lr * dW3

# ======================================================
# 5. BASELINE LOSS
# ======================================================
base_loss = mse(forward(X, W1, b1, W2, b2, W3, b3), y)

# ======================================================
# 6. NOISE SENSITIVITY SUPERWEIGHTS (NSS)
# ======================================================
eps = 1e-3

def sensitivity(W, layer_id):
    S = np.zeros_like(W)
    for idx in np.ndindex(W.shape):
        Wp = W.copy()
        Wp[idx] += eps

        if layer_id == 1:
            Yp = forward(X, Wp, b1, W2, b2, W3, b3)
        elif layer_id == 2:
            Yp = forward(X, W1, b1, Wp, b2, W3, b3)
        else:
            Yp = forward(X, W1, b1, W2, b2, Wp, b3)

        S[idx] = abs(mse(Yp, y) - base_loss) / eps
    return S

sw_W1 = np.unravel_index(np.argmax(sensitivity(W1, 1)), W1.shape)
sw_W2 = np.unravel_index(np.argmax(sensitivity(W2, 2)), W2.shape)
sw_W3 = np.unravel_index(np.argmax(sensitivity(W3, 3)), W3.shape)

# ======================================================
# 7. SUPERWEIGHT REMOVAL (CAUSALITY)
# ======================================================
W3_removed = W3.copy()
W3_removed[sw_W3] = 0.0
loss_remove_sw = mse(forward(X, W1, b1, W2, b2, W3_removed, b3), y)

# ======================================================
# 8. QUANTIZATION UTILITIES
# ======================================================
def quantize(W, bits=2):
    qmax = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(W)) / qmax if np.max(np.abs(W)) > 0 else 1.0
    return np.round(W / scale) * scale

# ======================================================
# 9. FULL MODEL QUANTIZATION
# ======================================================
W1_q_all = quantize(W1)
W2_q_all = quantize(W2)
W3_q_all = quantize(W3)

loss_quant_all = mse(
    forward(X, W1_q_all, b1, W2_q_all, b2, W3_q_all, b3), y
)

# ======================================================
# 10. SELECTIVE QUANTIZATION (OMIT SUPERWEIGHTS)
# ======================================================
W1_q_sel = quantize(W1)
W2_q_sel = quantize(W2)
W3_q_sel = quantize(W3)

# restore superweights to full precision
W1_q_sel[sw_W1] = W1[sw_W1]
W2_q_sel[sw_W2] = W2[sw_W2]
W3_q_sel[sw_W3] = W3[sw_W3]

loss_quant_selective = mse(
    forward(X, W1_q_sel, b1, W2_q_sel, b2, W3_q_sel, b3), y
)

# ======================================================
# 11. RESULTS
# ======================================================
print("\n===== NSS + QUANTIZATION ANALYSIS =====")
print(f"Baseline loss                     : {base_loss:.6f}")
print(f"Remove W3 superweight             : {loss_remove_sw:.6f}")
print(f"Quantize ENTIRE model             : {loss_quant_all:.6f}")
print(f"Quantize EXCEPT superweights      : {loss_quant_selective:.6f}")
print("\nSuperweights:")
print("W1:", sw_W1, "W2:", sw_W2, "W3:", sw_W3)
