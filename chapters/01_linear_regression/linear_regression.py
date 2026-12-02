"""Chapter 1 — Learning from data: linear regression from scratch.

Everything in the chapter, in order:
  1. a small dataset: hours studied -> exam score
  2. the model (a line) and the loss (mean squared error)
  3. the exact answer by setting the derivatives to zero
  4. the same answer by gradient descent, and what the learning rate does
  5. two inputs at once, in matrix form, and why we scale features
  6. judging the fit: R^2 and predictions
Needs NumPy; matplotlib (optional) to save the figures.
Run: python linear_regression.py
"""
import numpy as np

np.seterr(over="ignore", invalid="ignore")   # the diverging run in step 4 overflows on purpose

rng = np.random.default_rng(1)

# ----------------------------------------------------------------------------
# 1. Data: 20 students, hours studied and exam score (out of 100)
# ----------------------------------------------------------------------------
hours = np.round(rng.uniform(0.5, 10, 20), 1)
score = np.round(35 + 5.5 * hours + rng.normal(0, 5, 20))
n = len(hours)
print("hours:", hours.tolist())
print("score:", score.astype(int).tolist())

# ----------------------------------------------------------------------------
# 2. Model and loss
# ----------------------------------------------------------------------------
def predict(x, w, b):
    return w * x + b


def mse(w, b, x=hours, y=score):
    return np.mean((y - predict(x, w, b)) ** 2)


print("\nloss of a few guesses")
for w, b in [(0, 60), (10, 10), (5, 40)]:
    print(f"  w = {w:>2}, b = {b:>2}: loss = {mse(w, b):8.1f}")

# ----------------------------------------------------------------------------
# 3. Exact answer: dL/dw = 0 and dL/db = 0
# ----------------------------------------------------------------------------
xm, ym = hours.mean(), score.mean()
w_star = np.sum((hours - xm) * (score - ym)) / np.sum((hours - xm) ** 2)
b_star = ym - w_star * xm
print(f"\nexact: w = {w_star:.4f}, b = {b_star:.4f}, loss = {mse(w_star, b_star):.4f}")
print(f"  the line passes through the means ({xm:.2f}, {ym:.2f}): w*x_mean + b = {w_star * xm + b_star:.2f}")

# ----------------------------------------------------------------------------
# 4. Gradient descent
# ----------------------------------------------------------------------------
def gradients(w, b):
    err = predict(hours, w, b) - score             # prediction minus truth
    return 2 * np.mean(err * hours), 2 * np.mean(err)


def descend(lr, steps, w=0.0, b=0.0):
    path = [(w, b, mse(w, b))]
    for _ in range(steps):
        dw, db = gradients(w, b)
        w, b = w - lr * dw, b - lr * db
        path.append((w, b, mse(w, b)))
    return np.array(path)


print("\ngradient descent from w = 0, b = 0, learning rate 0.02")
path = descend(0.02, 5000)
for step in [0, 1, 2, 10, 100, 1000, 5000]:
    w, b, L = path[step]
    print(f"  step {step:>4}: w = {w:7.4f}, b = {b:8.4f}, loss = {L:9.4f}")

A1 = np.column_stack([hours, np.ones(n)])
lr_limit = 2 / np.linalg.eigvalsh(2 * A1.T @ A1 / n).max()     # beyond this, steps overshoot and grow
print(f"\nthe learning rate (steps above {lr_limit:.4f} overshoot more each time)")
for lr in [0.001, 0.01, 0.03, 0.04]:
    p = descend(lr, 5000)
    close = p[:, 2] < mse(w_star, b_star) * 1.01
    if not np.isfinite(p[-1, 2]) or p[-1, 2] > 1e6:
        print(f"  lr = {lr:<5}: diverges (loss above a million by step {int(np.argmax(p[:, 2] > 1e6))})")
    elif close.any():
        print(f"  lr = {lr:<5}: loss within 1% of the minimum after {int(np.argmax(close))} steps")
    else:
        print(f"  lr = {lr:<5}: still {p[-1, 2]:.1f} after 5000 steps (minimum {mse(w_star, b_star):.1f})")

# ----------------------------------------------------------------------------
# 5. Two inputs: hours studied and attendance (%)
# ----------------------------------------------------------------------------
attendance = np.round(np.clip(rng.normal(80, 12, n), 40, 100))
score2 = np.round(10 + 5.0 * hours + 0.35 * attendance + rng.normal(0, 4, n))
X = np.column_stack([hours, attendance])          # one row per student, one column per feature


def fit_gd(X, y, lr, steps):
    w, b = np.zeros(X.shape[1]), 0.0
    losses = []
    for _ in range(steps):
        err = X @ w + b - y
        losses.append(np.mean(err ** 2))
        w -= lr * 2 * X.T @ err / len(y)           # the gradient for every weight at once
        b -= lr * 2 * err.mean()
    return w, b, np.array(losses)


A = np.column_stack([X, np.ones(n)])               # exact answer for comparison
exact = np.linalg.lstsq(A, score2, rcond=None)[0]
best = np.mean((A @ exact - score2) ** 2)
print(f"\ntwo inputs, exact: w_hours = {exact[0]:.3f}, w_attendance = {exact[1]:.3f}, b = {exact[2]:.3f}, loss = {best:.3f}")

for name, Xin, lr in [("raw features", X, 1e-4), ("standardized features", (X - X.mean(0)) / X.std(0), 0.1)]:
    _, _, losses = fit_gd(Xin, score2, lr, 20000)
    hit = np.argmax(losses < best * 1.01) if np.any(losses < best * 1.01) else None
    print(f"  {name:<22} lr = {lr:<6}: loss after 1,000 steps = {losses[999]:8.3f}; "
          + (f"within 1% of the minimum after {hit} steps" if hit is not None else "not within 1% after 20,000 steps"))
print(f"  largest stable learning rate on raw features is about {2 / np.linalg.eigvalsh(2 * A[:, :2].T @ A[:, :2] / n).max():.1e}")

# ----------------------------------------------------------------------------
# 6. Judging the fit
# ----------------------------------------------------------------------------
pred = predict(hours, w_star, b_star)
r2 = 1 - np.sum((score - pred) ** 2) / np.sum((score - ym) ** 2)
print(f"\nR^2 of the one-input line = {r2:.3f}")
for h in [6, 12, 20]:
    print(f"  predicted score for {h:>2} hours: {predict(h, w_star, b_star):.1f}")

# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("(install matplotlib to save the figures)")

xs = np.linspace(0, 10.5, 50)
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(hours, score, color="tab:red", zorder=3, label="students")
for xi, yi in zip(hours, score):
    ax.plot([xi, xi], [yi, predict(xi, w_star, b_star)], color="tab:gray", lw=0.8)
ax.plot(xs, predict(xs, w_star, b_star), color="tab:blue", label=f"best line: score = {w_star:.2f} x hours + {b_star:.1f}")
ax.set_xlabel("hours studied"); ax.set_ylabel("exam score")
ax.legend(loc="upper left", fontsize=8); ax.set_title("The best line, and each point's error (grey)")
fig.tight_layout(); fig.savefig("fig1_best_line.png", dpi=120)

W, B = np.meshgrid(np.linspace(-1, 15, 220), np.linspace(-10, 80, 200))
Lgrid = np.mean((score[None, None, :] - (W[..., None] * hours + B[..., None])) ** 2, axis=-1)
fig, ax = plt.subplots(figsize=(6, 4.5))
cs = ax.contour(W, B, Lgrid, levels=np.geomspace(Lgrid.min() * 1.05, Lgrid.max(), 14), cmap="Blues_r", linewidths=1)
p = descend(0.02, 5000)
ax.plot(p[:400, 0], p[:400, 1], color="tab:orange", lw=1.5, label="gradient descent, first 400 steps")
ax.plot(p[0, 0], p[0, 1], "o", color="tab:orange")
ax.plot(w_star, b_star, "*", color="tab:red", ms=14, label="exact minimum")
ax.set_xlabel("w (slope)"); ax.set_ylabel("b (intercept)")
ax.legend(loc="upper right", fontsize=8); ax.set_title("The loss over every (w, b): a long, narrow valley")
fig.tight_layout(); fig.savefig("fig2_loss_landscape.png", dpi=120)

fig, ax = plt.subplots(figsize=(6, 3.6))
for lr, c in [(0.001, "tab:gray"), (0.01, "tab:blue"), (0.03, "tab:green")]:
    ax.plot(descend(lr, 3000)[:, 2], color=c, label=f"learning rate {lr}")
ax.axhline(mse(w_star, b_star), color="black", ls="--", lw=0.8)
ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("loss (log scale)")
ax.legend(fontsize=8); ax.set_title("Bigger steps reach the bottom sooner, until they overshoot")
fig.tight_layout(); fig.savefig("fig3_learning_rates.png", dpi=120)
print("\nsaved fig1_best_line.png, fig2_loss_landscape.png, fig3_learning_rates.png")
