# Method 1: Gradient–Activation Coupled Superweights


import numpy as np

# ======================================================
# 1. Dataset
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
# 2. Model parameters
# ======================================================
W1 = np.random.randn(H1, D_in) * 0.1
b1 = np.zeros(H1)

W2 = np.random.randn(H2, H1) * 0.1
b2 = np.zeros(H2)

W3 = np.random.randn(D_out, H2) * 0.1
b3 = np.zeros(D_out)

# ======================================================
# 3. Forward
# ======================================================
def forward(X, W1, b1, W2, b2, W3, b3):
    Z1 = X @ W1.T + b1
    A1 = np.maximum(0, Z1)

    Z2 = A1 @ W2.T + b2
    A2 = np.maximum(0, Z2)

    Y = A2 @ W3.T + b3
    return Z1, A1, Z2, A2, Y

def mse(y_hat, y):
    return np.mean((y_hat - y) ** 2)

# ======================================================
# 4. Train network
# ======================================================
lr = 0.03
epochs = 600

for _ in range(epochs):

    # =======================
    # FORWARD PASS
    # =======================

    Z1, A1, Z2, A2, Y = forward(X, W1, b1, W2, b2, W3, b3)
    # Z1 = X · W1ᵀ + b1           (pre-activation, layer 1)
    # A1 = ReLU(Z1)              (hidden activations, layer 1)
    # Z2 = A1 · W2ᵀ + b2          (pre-activation, layer 2)
    # A2 = ReLU(Z2)              (hidden activations, layer 2)
    # Y  = A2 · W3ᵀ + b3          (model output)

    # =======================
    # LOSS GRADIENT
    # =======================

    dY = 2 * (Y - y) / N
    # Mean Squared Error:
    # L = (1/N) Σ (Y - y)²
    # ∂L/∂Y = 2(Y - y)/N
    # Shape: (N, 1)

    # OUTPUT LAYER GRADIENT DERIVATION (FULL, STEP-BY-STEP)
    #
    # Forward computation (for one data point):
    #   The output Y is a weighted sum of the last hidden layer values.
    #   Y = A2(1)*W3(1) + A2(2)*W3(2) + ... + A2(H2)*W3(H2)
    #
    # Loss function (mean squared error):
    #   loss = (Y - y)^2
    #   averaged over N samples
    #
    # Step 1: How loss changes when output changes
    #   dY = 2 * (Y - y) / N
    #   This tells us, for each data point, how wrong the prediction is.
    #
    # Step 2: How output changes when a weight changes
    #   Each weight in W3 multiplies exactly one value from A2.
    #   If a weight changes slightly, the output changes in proportion
    #   to the corresponding A2 value.
    #
    #   So:
    #     change in Y due to W3(k) = A2(k)
    #
    # Step 3: Chain rule (combine both effects)
    #   change in loss due to W3(k) =
    #       (how wrong the output was) * (how much this weight affects output)
    #
    #   For one data point:
    #       contribution = dY * A2(k)
    #
    # Step 4: Sum over all data points
    #   The same weight is used for every training example, so we add
    #   contributions from all samples:
    #
    #   dW3(k) =
    #       dY(1)*A2(1,k) + dY(2)*A2(2,k) + ... + dY(N)*A2(N,k)
    #
    # Step 5: Matrix form
    #   dY has shape (N, 1)
    #   A2 has shape (N, H2)
    #
    #   dY.T @ A2 produces shape (1, H2)
    #   Each element is exactly:
    #       sum over samples of (dY * A2)
    #
    # Final meaning:
    #   Each weight update equals:
    #       sum of (prediction error × activation)
    #
    # This is why weights connected to large activations during large errors
    # get very large gradients and become superweights.




    # =======================
    # BACKPROP: LAYER 3
    # =======================

    dW3 = dY.T @ A2
    # Y = A2 · W3ᵀ
    # ∂L/∂W3 = Σ_i (∂L/∂Y_i · A2_i)
    # Shape: (1, H2)

    dA2 = dY @ W3
    # ∂L/∂A2 = ∂L/∂Y · W3
    # Push gradient back into hidden layer 2
    # Shape: (N, H2)

    dZ2 = dA2 * (Z2 > 0)
    # ReLU derivative:
    # ∂A2/∂Z2 = 1 if Z2 > 0 else 0
    # Blocks gradient where neuron was inactive
    # Shape: (N, H2)

    # =======================
    # BACKPROP: LAYER 2
    # =======================

    dW2 = dZ2.T @ A1
    # Z2 = A1 · W2ᵀ
    # ∂L/∂W2 = Σ_i (∂L/∂Z2_i · A1_i)
    # Shape: (H2, H1)

    dA1 = dZ2 @ W2
    # ∂L/∂A1 = ∂L/∂Z2 · W2
    # Push gradient back into hidden layer 1
    # Shape: (N, H1)

    dZ1 = dA1 * (Z1 > 0)
    # ReLU derivative at layer 1
    # Shape: (N, H1)

    # =======================
    # BACKPROP: LAYER 1
    # =======================

    dW1 = dZ1.T @ X
    # Z1 = X · W1ᵀ
    # ∂L/∂W1 = Σ_i (∂L/∂Z1_i · X_i)
    # Shape: (H1, D_in)

    # =======================
    # PARAMETER UPDATE
    # =======================

    W1 -= lr * dW1
    # Gradient descent:
    # W1 ← W1 − η · ∂L/∂W1

    W2 -= lr * dW2
    # W2 ← W2 − η · ∂L/∂W2

    W3 -= lr * dW3
    # W3 ← W3 − η · ∂L/∂W3

# ======================================================
# 5. Baseline loss
# ======================================================
_, _, _, _, Y_base = forward(X, W1, b1, W2, b2, W3, b3)
loss_base = mse(Y_base, y)

# ======================================================
# 6. TRUE Gradient–Activation Coupled Superweights
# ======================================================
Z1, A1, Z2, A2, Y = forward(X, W1, b1, W2, b2, W3, b3)
dY = 2 * (Y - y) / N

# ----- Layer 3 -----
dW3_i = dY[:, :, None] * A2[:, None, :]     # (N,1,H2)
score_W3 = np.mean(np.abs(dW3_i), axis=0)
sw_W3 = (0, np.argmax(score_W3))

# ----- Layer 2 -----
dA2 = dY @ W3
dZ2 = dA2 * (Z2 > 0)
dW2_i = dZ2[:, :, None] * A1[:, None, :]    # (N,H2,H1)
score_W2 = np.mean(np.abs(dW2_i), axis=0)
sw_W2 = np.unravel_index(np.argmax(score_W2), score_W2.shape)

# ----- Layer 1 -----
dA1 = dZ2 @ W2
dZ1 = dA1 * (Z1 > 0)
dW1_i = dZ1[:, :, None] * X[:, None, :]     # (N,H1,D_in)
score_W1 = np.mean(np.abs(dW1_i), axis=0)
sw_W1 = np.unravel_index(np.argmax(score_W1), score_W1.shape)

print("Gradient–Activation Superweights")
print("W1:", sw_W1)
print("W2:", sw_W2)
print("W3:", sw_W3)

# ======================================================
# 7. Evaluation helper
# ======================================================
def eval_model(W1m, W2m, W3m):
    _, _, _, _, Y = forward(X, W1m, b1, W2m, b2, W3m, b3)
    return mse(Y, y)

# ======================================================
# 8. Ablation: superweight vs random
# ======================================================
# Superweight removal
W1_sw = W1.copy(); W1_sw[sw_W1] = 0.0
W2_sw = W2.copy(); W2_sw[sw_W2] = 0.0
W3_sw = W3.copy(); W3_sw[sw_W3] = 0.0

loss_W1_sw = eval_model(W1_sw, W2, W3)
loss_W2_sw = eval_model(W1, W2_sw, W3)
loss_W3_sw = eval_model(W1, W2, W3_sw)

# Random removal
rng = np.random.default_rng(0)

rW1 = (rng.integers(H1), rng.integers(D_in))
rW2 = (rng.integers(H2), rng.integers(H1))
rW3 = (0, rng.integers(H2))

W1_r = W1.copy(); W1_r[rW1] = 0.0
W2_r = W2.copy(); W2_r[rW2] = 0.0
W3_r = W3.copy(); W3_r[rW3] = 0.0

loss_W1_r = eval_model(W1_r, W2, W3)
loss_W2_r = eval_model(W1, W2_r, W3)
loss_W3_r = eval_model(W1, W2, W3_r)

# ======================================================
# 9. Results
# ======================================================
print("\n===== TRUE GRADIENT–ACTIVATION SUPERWEIGHT ABLATION =====")
print(f"Baseline loss         : {loss_base:.6f}")
print(f"Remove W1 superweight : {loss_W1_sw:.6f}")
print(f"Remove W1 random      : {loss_W1_r:.6f}")
print(f"Remove W2 superweight : {loss_W2_sw:.6f}")
print(f"Remove W2 random      : {loss_W2_r:.6f}")
print(f"Remove W3 superweight : {loss_W3_sw:.6f}")
print(f"Remove W3 random      : {loss_W3_r:.6f}")
