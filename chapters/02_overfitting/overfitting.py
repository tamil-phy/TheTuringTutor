"""Chapter 2 — Beyond the straight line: polynomials, overfitting and generalization.

  1. data that follow a curve: exam score against hours, levelling off near 100
  2. polynomial regression as linear regression on new features
  3. training error vs validation error as the degree grows
  4. three remedies: more data, L2 regularization, choosing by validation
  5. k-fold cross-validation when data are scarce
Needs NumPy; matplotlib (optional) to save the figures.
Run: python overfitting.py
"""
import numpy as np

rng = np.random.default_rng(3)


def true_score(h):
    """The rule we pretend not to know: scores rise quickly, then level off below 100."""
    return 100 * (1 - np.exp(-0.3 * h))


def make_data(n):
    h = rng.uniform(0, 10, n)
    return h, true_score(h) + rng.normal(0, 6, n)


h_train, y_train = make_data(12)
h_val, y_val = make_data(200)
SCALE = 10.0                                    # use h/10 so that powers of h stay near 1


def features(h, degree):
    """Columns 1, x, x^2, ..., x^degree with x = h / 10."""
    return np.vander(h / SCALE, degree + 1, increasing=True)


def fit(h, y, degree, lam=0.0):
    """Least squares, optionally with an L2 penalty lam * sum(w^2) (the constant is not penalized)."""
    X = features(h, degree)
    P = lam * np.eye(degree + 1)
    P[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + P, X.T @ y)


def mse(h, y, w):
    return np.mean((features(h, len(w) - 1) @ w - y) ** 2)


print(f"noise variance (the best any model can do on new data) = {6 ** 2}")
print("\ndegree   train MSE   validation MSE   largest |w|")
rows = []
for d in range(10):
    w = fit(h_train, y_train, d)
    rows.append((d, mse(h_train, y_train, w), mse(h_val, y_val, w), np.abs(w).max()))
    print(f"{d:>6} {rows[-1][1]:>11.1f} {rows[-1][2]:>16.1f} {rows[-1][3]:>13.0f}")
best_d = min(rows, key=lambda r: r[2])[0]
print(f"lowest validation error at degree {best_d}")

print("\nprediction for 12 hours (true value", round(true_score(12), 1), ")")
for d in [1, 2, 9]:
    print(f"  degree {d}: {features(np.array([12.0]), d) @ fit(h_train, y_train, d)}")

print("\nremedy 1: more data (degree 9)")
for n in [12, 30, 100, 1000]:
    h, y = (h_train, y_train) if n == 12 else make_data(n)
    w = fit(h, y, 9)
    print(f"  {n:>5} training points: train {mse(h, y, w):7.1f}  validation {mse(h_val, y_val, w):9.1f}")

print("\nremedy 2: L2 regularization (degree 9, 12 points)")
for lam in [0, 1e-4, 1e-2, 1, 100]:
    w = fit(h_train, y_train, 9, lam)
    print(f"  lambda = {lam:<7g} train {mse(h_train, y_train, w):7.1f}  validation {mse(h_val, y_val, w):7.1f}  largest |w| {np.abs(w).max():9.0f}")

print("\nremedy 3: 4-fold cross-validation on the 12 training points only")
folds = np.array_split(rng.permutation(12), 4)
for d in range(7):
    errs = []
    for k in range(4):
        test = folds[k]
        train = np.concatenate([folds[j] for j in range(4) if j != k])
        w = fit(h_train[train], y_train[train], d)
        errs.append(mse(h_train[test], y_train[test], w))
    print(f"  degree {d}: cross-validated MSE {np.mean(errs):10.1f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("(install matplotlib to save the figures)")

hs = np.linspace(0, 10, 300)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, d, title in zip(axes, [1, 2, 9], ["degree 1: underfits", "degree 2: about right", "degree 9: overfits"]):
    ax.plot(hs, true_score(hs), color="tab:gray", ls="--", lw=1, label="true rule")
    ax.scatter(h_train, y_train, color="tab:red", s=18, zorder=3, label="12 training points")
    ax.plot(hs, features(hs, d) @ fit(h_train, y_train, d), color="tab:blue", label="fitted polynomial")
    ax.set_title(title, fontsize=10); ax.set_xlabel("hours studied"); ax.set_ylim(-10, 130)
axes[0].set_ylabel("exam score"); axes[0].legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig("fig1_three_fits.png", dpi=120)

fig, ax = plt.subplots(figsize=(6, 3.6))
ds = [r[0] for r in rows]
ax.plot(ds, [r[1] for r in rows], "o-", color="tab:gray", label="training error")
ax.plot(ds, [r[2] for r in rows], "o-", color="tab:blue", label="validation error")
ax.axhline(36, color="black", ls=":", lw=1); ax.text(9, 40, "noise level (36)", ha="right", fontsize=8)
ax.set_yscale("log"); ax.set_xlabel("polynomial degree"); ax.set_ylabel("mean squared error (log scale)")
ax.legend(fontsize=8); ax.set_title("Training error keeps falling; validation error does not")
fig.tight_layout(); fig.savefig("fig2_train_vs_validation.png", dpi=120)
print("\nsaved fig1_three_fits.png and fig2_train_vs_validation.png")
