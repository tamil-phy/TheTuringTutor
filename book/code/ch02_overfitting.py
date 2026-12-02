"""Chapter 2 — Polynomials, overfitting and generalization.

Part A: fit polynomials of degree 0..9 to 12 noisy training points and
        measure error on 100 held-out validation points.
Part B: a fair rematch of the house-price comparison from
        machine_learning/Linear_vs_Polynomial.ipynb.
Needs NumPy (Part B also needs scikit-learn).
"""
import numpy as np

rng = np.random.default_rng(0)


def true_fn(x):
    # The hidden rule that generates the data. The model never sees this.
    return np.sin(2 * np.pi * x)


def make_data(n):
    x = rng.uniform(0, 1, n)
    y = true_fn(x) + rng.normal(0, 0.2, n)   # noise: real data is never clean
    return x, y


def design_matrix(x, degree):
    """Columns 1, x, x^2, ..., x^degree. A polynomial is linear in these columns."""
    return np.vander(x, degree + 1, increasing=True)


def fit(x, y, degree, l2=0.0):
    """Least squares, optionally with an L2 penalty (ridge) on the weights."""
    X = design_matrix(x, degree)
    A = X.T @ X + l2 * np.eye(degree + 1)
    return np.linalg.solve(A, X.T @ y)


def mse(x, y, w):
    return np.mean((design_matrix(x, len(w) - 1) @ w - y) ** 2)


x_train, y_train = make_data(12)
x_val, y_val = make_data(100)

print("Part A: degree vs error (12 training points)")
print(f"{'degree':>6} {'train MSE':>10} {'val MSE':>10} {'largest |w|':>12}")
for d in range(10):
    w = fit(x_train, y_train, d)
    print(f"{d:>6} {mse(x_train, y_train, w):>10.4f} {mse(x_val, y_val, w):>10.4f} {np.abs(w).max():>12.1f}")

print("\nDegree 9 with an L2 penalty (regularization):")
for l2 in [0.0, 1e-6, 1e-3, 1e-1]:
    w = fit(x_train, y_train, 9, l2)
    print(f"  lambda={l2:<6g} train {mse(x_train, y_train, w):.4f}  val {mse(x_val, y_val, w):.4f}  largest |w| {np.abs(w).max():.1f}")

print("\nMore data fixes it too: degree 9 trained on 200 points")
xb, yb = make_data(200)
w = fit(xb, yb, 9)
print(f"  train {mse(xb, yb, w):.4f}  val {mse(x_val, y_val, w):.4f}")

# ---------------------------------------------------------------------------
try:
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score
except ImportError:
    raise SystemExit("\n(Part B needs pandas and scikit-learn.)")

print("\nPart B: the house-price rematch")
np.random.seed(42)
n = 200
size = np.random.randint(500, 4000, n)
rooms = np.random.randint(1, 7, n)
age = np.random.randint(1, 50, n)
noise = np.random.randn(n) * 10000
price = 30000 + size * 50 + rooms * 10000 - age * 300 + noise   # note: a LINEAR rule
df = pd.DataFrame({"Size": size, "Rooms": rooms, "Age": age, "Price": price})
X_tr, X_te, y_tr, y_te = train_test_split(df[["Size", "Rooms", "Age"]], df["Price"], test_size=0.2, random_state=42)

models = {
    "linear, size only": (LinearRegression(), ["Size"]),
    "linear, all three features": (LinearRegression(), ["Size", "Rooms", "Age"]),
    "degree-2 polynomial, all three": (make_pipeline(StandardScaler(), PolynomialFeatures(2), LinearRegression()), ["Size", "Rooms", "Age"]),
}
for name, (m, cols) in models.items():
    m.fit(X_tr[cols], y_tr)
    print(f"  {name:<32} test R^2 = {r2_score(y_te, m.predict(X_te[cols])):.4f}")
