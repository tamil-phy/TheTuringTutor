"""Chapter 1 — Linear regression from scratch.

Fits y = w*x + b three ways on the same ten points:
  1. by guessing,
  2. with the closed-form least-squares formula,
  3. with gradient descent (the way every neural network in this book learns).
Needs only NumPy. Run: python ch01_linear_regression.py
"""
import numpy as np

# The ten points from machine_learning/Hands_on_linear_regression.ipynb
x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
y = np.array([1, 3, 2, 5, 7, 8, 8, 9, 10, 12], dtype=float)


def predict(x, w, b):
    return w * x + b


def mse(y_true, y_pred):
    """Mean squared error: the average of the squared mistakes."""
    return np.mean((y_true - y_pred) ** 2)


# --- 1. Guessing -------------------------------------------------------------
for w, b in [(1.0, 0.0), (1.0, 1.0), (1.5, 0.0)]:
    print(f"guess w={w:.1f}, b={b:.1f}  ->  loss = {mse(y, predict(x, w, b)):.3f}")

# --- 2. Closed form ----------------------------------------------------------
# Setting both derivatives of the loss to zero gives:
#   w = sum((x - x_mean)(y - y_mean)) / sum((x - x_mean)^2),  b = y_mean - w * x_mean
x_mean, y_mean = x.mean(), y.mean()
w_best = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
b_best = y_mean - w_best * x_mean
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
