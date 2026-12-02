"""Chapter 1 — Linear regression from scratch.

Fits y = w*x + b three ways on the same ten points:
  1. by guessing,
  2. with the closed-form least-squares formula,
  3. with gradient descent (the way every neural network in this book learns).
Needs only NumPy. Run: python linear_regression.py
"""
import numpy as np

# The ten points from hands_on_linear_regression.ipynb
x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
y = np.array([1, 3, 2, 5, 7, 8, 8, 9, 10, 12], dtype=float)


def predict(x, w, b):
    return w * x + b


def mse(y_true, y_pred):
    """Mean squared error: the average of the squared mistakes."""
    return np.mean((y_true - y_pred) ** 2)


# --- 1. Guessing -------------------------------------------------------------
for w, b in [(0.5, 0.9), (1.0, 0.0), (1.0, 1.0), (1.5, 0.0)]:   # (0.5, 0.9) is the notebook's guess
    print(f"guess w={w:.1f}, b={b:.1f}  ->  loss = {mse(y, predict(x, w, b)):.3f}")

# --- 2. Closed form ----------------------------------------------------------
# Setting both derivatives of the loss to zero gives:
#   w = sum((x - x_mean)(y - y_mean)) / sum((x - x_mean)^2),  b = y_mean - w * x_mean
x_mean, y_mean = x.mean(), y.mean()
w_best = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
b_best = y_mean - w_best * x_mean
# The notebook's estimate_coef() writes the same formula another way:
n = len(x)
SS_xy = np.sum(y * x) - n * y_mean * x_mean     # 96.5
SS_xx = np.sum(x * x) - n * x_mean * x_mean     # 82.5
assert np.isclose(SS_xy / SS_xx, w_best)
print(f"\nclosed form: w = {w_best:.4f}, b = {b_best:.4f}, loss = {mse(y, predict(x, w_best, b_best)):.4f}")

# --- 3. Gradient descent -----------------------------------------------------
# dL/dw = -2/n * sum(x * (y - y_pred)),  dL/db = -2/n * sum(y - y_pred)
def gradient_descent(lr, steps, log_every=None):
    w, b = 0.0, 0.0
    n = len(x)
    for step in range(steps + 1):
        y_pred = predict(x, w, b)
        error = y - y_pred
        if log_every and step % log_every == 0:
            print(f"step {step:5d}: w = {w:.4f}, b = {b:.4f}, loss = {mse(y, y_pred):.4f}")
        dw = -2 / n * np.sum(x * error)
        db = -2 / n * np.sum(error)
        w -= lr * dw
        b -= lr * db
    return w, b

print("\ngradient descent, learning rate 0.01:")
w_gd, b_gd = gradient_descent(lr=0.01, steps=2000, log_every=500)

# What happens when the learning rate is too big? The loss explodes.
print("\nlearning rate 0.05 (too big):")
gradient_descent(lr=0.05, steps=10, log_every=2)

# A prediction for a new x
print(f"\nprediction at x = 12: {predict(12, w_best, b_best):.2f}")

# --- 4. A second dataset: butterflies and hunting success ---------------------
butterflies = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
hunts = np.array([30, 45, 51, 57, 60, 65, 70, 71], dtype=float)
wb = np.sum((butterflies - butterflies.mean()) * (hunts - hunts.mean())) / np.sum((butterflies - butterflies.mean()) ** 2)
bb = hunts.mean() - wb * butterflies.mean()
r2 = 1 - mse(hunts, predict(butterflies, wb, bb)) / np.var(hunts)
print(f"\nbutterflies: w = {wb:.4f}, b = {bb:.4f}, R^2 = {r2:.4f}, prediction for 10 butterflies = {predict(10, wb, bb):.1f}%")

# --- 5. Figures (saved next to this file if matplotlib is installed) ---------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("(install matplotlib to save the figures)")

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(x, y, color="tab:red", s=40, label="data", zorder=3)
ax.plot(x, predict(x, 0.5, 0.9), color="tab:gray", label="guess: w = 0.5, b = 0.9 (loss 15.49)")
ax.plot(x, predict(x, w_best, b_best), color="tab:blue", label=f"best fit: w = {w_best:.3f}, b = {b_best:.3f} (loss {mse(y, predict(x, w_best, b_best)):.2f})")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="upper left", fontsize=8); ax.set_title("A guessed line and the best line")
fig.tight_layout(); fig.savefig("fig_guess_vs_best.png", dpi=120)

losses, w, b = [], 0.0, 0.0
for step in range(301):
    err = y - predict(x, w, b)
    losses.append(np.mean(err ** 2))
    w += 0.01 * 2 / n * np.sum(x * err)
    b += 0.01 * 2 / n * np.sum(err)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(losses, color="tab:blue")
ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("loss (MSE, log scale)")
ax.axhline(mse(y, predict(x, w_best, b_best)), color="tab:gray", ls="--", lw=1)
ax.text(300, mse(y, predict(x, w_best, b_best)) * 1.15, "closed-form minimum 0.562", ha="right", fontsize=8, color="tab:gray")
ax.set_title("Gradient descent, learning rate 0.01")
fig.tight_layout(); fig.savefig("fig_gradient_descent.png", dpi=120)
print("saved fig_guess_vs_best.png and fig_gradient_descent.png")
