"""Chapter 3 — Classification: logistic regression, softmax and cross-entropy.

  1. why linear regression is the wrong tool for categories
  2. logistic regression trained by gradient descent on cross-entropy
  3. softmax regression for three classes
  4. evaluating a classifier: confusion matrix, precision, recall, thresholds
  5. the loss of a uniform guess, ln(number of classes)
Needs NumPy; matplotlib (optional) to save the figures.
Run: python classification.py
"""
import numpy as np

rng = np.random.default_rng(42)


def blobs(centers, n_each, spread):
    X = np.vstack([rng.normal(c, spread, size=(n, 2)) for c, n in zip(centers, n_each)])
    y = np.concatenate([np.full(n, k) for k, n in enumerate(n_each)])
    order = rng.permutation(len(y))
    return X[order], y[order]


def split(X, y, share=0.8):
    k = int(share * len(y))
    return X[:k], y[:k], X[k:], y[k:]


def standardize(A, B):
    m, s = A.mean(0), A.std(0)
    return (A - m) / s, (B - m) / s


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def bce(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def train_logistic(X, y, lr=0.1, steps=2000, log=()):
    w, b = np.zeros(X.shape[1]), 0.0
    for step in range(steps + 1):
        p = sigmoid(X @ w + b)
        if step in log:
            print(f"  step {step:4d}: loss {bce(y, p):.4f}, accuracy {np.mean((p > 0.5) == y):.1%}")
        g = p - y                                     # dL/dz for every example
        w -= lr * X.T @ g / len(y)
        b -= lr * g.mean()
    return w, b


# Students: (hours studied, practice tests taken) -> passed (1) or failed (0)
X, y = blobs([(3.0, 2.0), (6.5, 5.0)], [150, 150], [1.6, 1.6])
X_tr, y_tr, X_te, y_te = split(X, y)
Xs_tr, Xs_te = standardize(X_tr, X_te)

# --- 1. linear regression on 0/1 labels ---------------------------------------
A = np.column_stack([Xs_tr, np.ones(len(y_tr))])
coef = np.linalg.lstsq(A, y_tr, rcond=None)[0]
pred = A @ coef
print("1. linear regression on 0/1 labels")
print(f"  predictions range from {pred.min():.2f} to {pred.max():.2f}; "
      f"{np.mean((pred < 0) | (pred > 1)):.0%} of them fall outside [0, 1]")

# --- 2. logistic regression ---------------------------------------------------
print("\n2. logistic regression (240 training students, standardized inputs)")
w, b = train_logistic(Xs_tr, y_tr, log=(0, 10, 100, 2000))
p_te = sigmoid(Xs_te @ w + b)
print(f"  test accuracy {np.mean((p_te > 0.5) == y_te):.1%}, test loss {bce(y_te, p_te):.4f}")
print(f"  weights (standardized units): hours {w[0]:.3f}, practice tests {w[1]:.3f}, bias {b:.3f}")

print("\n  cost of one prediction when the true class is 1")
for p in [0.9, 0.5, 0.1, 0.01, 0.001]:
    print(f"    p = {p:<6} squared error {(1 - p) ** 2:.3f}   cross-entropy {-np.log(p):.3f}")

# --- 3. softmax regression ----------------------------------------------------
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


print("\n3. softmax regression, three grades: C, B, A")
X3, y3 = blobs([(2.5, 1.5), (5.0, 4.0), (8.0, 4.5)], [100, 100, 100], [1.2, 1.2])
X3_tr, y3_tr, X3_te, y3_te = split(X3, y3)
X3s_tr, X3s_te = standardize(X3_tr, X3_te)
K = 3
W3, b3 = np.zeros((2, K)), np.zeros(K)
Y = np.eye(K)[y3_tr]
for step in range(2001):
    P = softmax(X3s_tr @ W3 + b3)
    if step in (0, 100, 2000):
        loss = -np.mean(np.log(P[np.arange(len(y3_tr)), y3_tr]))
        print(f"  step {step:4d}: loss {loss:.4f}, accuracy {np.mean(P.argmax(1) == y3_tr):.1%}")
    G = (P - Y) / len(y3_tr)
    W3 -= 0.5 * X3s_tr.T @ G
    b3 -= 0.5 * G.sum(0)
pred3 = softmax(X3s_te @ W3 + b3).argmax(1)
print(f"  test accuracy {np.mean(pred3 == y3_te):.1%}")
print("  confusion matrix (rows: true C, B, A; columns: predicted C, B, A)")
for i in range(K):
    print("   ", [int(np.sum((y3_te == i) & (pred3 == j))) for j in range(K)])

# --- 4. evaluation on an imbalanced problem -----------------------------------
print("\n4. rare class: 5% of 2,000 students need extra support")
Xi, yi = blobs([(6.0, 4.5), (3.0, 2.0)], [1900, 100], [1.5, 1.5])   # class 1 = needs support
Xi_tr, yi_tr, Xi_te, yi_te = split(Xi, yi)
Xis_tr, Xis_te = standardize(Xi_tr, Xi_te)
wi, bi = train_logistic(Xis_tr, yi_tr, lr=0.5, steps=3000)
pi = sigmoid(Xis_te @ wi + bi)
print(f"  test set: {len(yi_te)} students, {int(yi_te.sum())} need support")
print(f"  always predicting 'no support needed' scores accuracy {np.mean(yi_te == 0):.1%}")
print(f"  {'threshold':>9} {'accuracy':>9} {'precision':>10} {'recall':>7} {'F1':>6}  TP FP FN")
for t in [0.5, 0.3, 0.1]:
    pr = (pi > t).astype(int)
    tp = int(np.sum((pr == 1) & (yi_te == 1))); fp = int(np.sum((pr == 1) & (yi_te == 0)))
    fn = int(np.sum((pr == 0) & (yi_te == 1)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(f"  {t:>9} {np.mean(pr == yi_te):>9.1%} {prec:>10.2f} {rec:>7.2f} {f1:>6.2f}  {tp:>2} {fp:>2} {fn:>2}")

# --- 5. uniform guess -----------------------------------------------------------
print("\n5. loss of a uniform guess = ln(number of classes)")
for V in [2, 3, 65, 50_257]:
    print(f"  {V:>6} classes: {np.log(V):.3f}")

# --- figures ------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("(install matplotlib to save the figures)")

m, s = X_tr.mean(0), X_tr.std(0)
g1, g2 = np.meshgrid(np.linspace(-1, 11, 300), np.linspace(-3, 10, 300))
grid = (np.column_stack([g1.ravel(), g2.ravel()]) - m) / s
pg = sigmoid(grid @ w + b).reshape(g1.shape)
fig, ax = plt.subplots(figsize=(6, 4.4))
cf = ax.contourf(g1, g2, pg, levels=np.linspace(0, 1, 11), cmap="RdBu", alpha=0.35)
ax.contour(g1, g2, pg, levels=[0.5], colors="black", linewidths=1.5)
ax.scatter(*X_tr[y_tr == 0].T, s=12, color="tab:red", label="failed")
ax.scatter(*X_tr[y_tr == 1].T, s=12, color="tab:blue", label="passed")
fig.colorbar(cf, ax=ax, label="predicted probability of passing")
ax.set_xlabel("hours studied"); ax.set_ylabel("practice tests taken"); ax.legend(fontsize=8, loc="upper left")
ax.set_title("Logistic regression: the black line is where p = 0.5")
fig.tight_layout(); fig.savefig("fig1_decision_boundary.png", dpi=120)

zs = np.linspace(-7, 7, 200)
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(zs, sigmoid(zs), color="tab:blue")
ax.axhline(0.5, color="gray", lw=0.8, ls=":"); ax.axvline(0, color="gray", lw=0.8, ls=":")
ax.set_xlabel("z = w·x + b"); ax.set_ylabel("σ(z)"); ax.set_title("The sigmoid squeezes any number into (0, 1)")
fig.tight_layout(); fig.savefig("fig0_sigmoid.png", dpi=120)

m3, s3 = X3_tr.mean(0), X3_tr.std(0)
h1, h2 = np.meshgrid(np.linspace(-1, 11, 300), np.linspace(-3.5, 8, 300))
grid3 = (np.column_stack([h1.ravel(), h2.ravel()]) - m3) / s3
region = softmax(grid3 @ W3 + b3).argmax(1).reshape(h1.shape)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.contourf(h1, h2, region, levels=[-0.5, 0.5, 1.5, 2.5], colors=["#f6d5d5", "#dfe8f5", "#dcefdc"])
for k, (name, c) in enumerate(zip("CBA", ["tab:red", "tab:blue", "tab:green"])):
    ax.scatter(*X3_tr[y3_tr == k].T, s=12, color=c, label=f"grade {name}")
ax.set_xlabel("hours studied"); ax.set_ylabel("practice tests taken"); ax.legend(fontsize=8, loc="upper left")
ax.set_title("Softmax regression divides the plane with straight boundaries")
fig.tight_layout(); fig.savefig("fig2_softmax_regions.png", dpi=120)
print("\nsaved fig0_sigmoid.png, fig1_decision_boundary.png, fig2_softmax_regions.png")
