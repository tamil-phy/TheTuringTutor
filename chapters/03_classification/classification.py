"""Chapter 3 — Classification: logistic regression, softmax and cross-entropy.

Part A: two kinds of shoppers, separated with logistic regression trained by gradient descent.
Part B: why cross-entropy instead of squared error.
Part C: three kinds of shoppers with softmax regression.
Part D: the link to language models.
Needs only NumPy. Run: python classification.py
"""
import numpy as np

rng = np.random.default_rng(42)


def make_shoppers(centers, n_per_class=100, spread=(2.0, 15.0)):
    """Fake supermarket data: (visits per month, average spend), one blob per shopper type."""
    X, y = [], []
    for label, (visits, spend) in enumerate(centers):
        X.append(np.column_stack([rng.normal(visits, spread[0], n_per_class),
                                  rng.normal(spend, spread[1], n_per_class)]))
        y.append(np.full(n_per_class, label))
    X, y = np.vstack(X), np.concatenate(y)
    order = rng.permutation(len(y))
    return X[order], y[order]


def standardize(X_train, X_other):
    """Put every feature on the same scale so one learning rate suits all of them."""
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    return (X_train - mean) / std, (X_other - mean) / std


def split(X, y, train_share=0.8):
    n = int(train_share * len(y))
    return X[:n], y[:n], X[n:], y[n:]


# --- Part A: two classes ------------------------------------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def bce(y, p, eps=1e-12):
    """Binary cross-entropy: -[y log p + (1 - y) log(1 - p)], averaged."""
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


# occasional shoppers vs regulars
X, y = make_shoppers([(8, 70), (12, 95)])
X_tr, y_tr, X_te, y_te = split(X, y)
X_tr, X_te = standardize(X_tr, X_te)

w, b, lr = np.zeros(2), 0.0, 0.1
print("Part A: logistic regression, 2 classes")
for step in range(501):
    p = sigmoid(X_tr @ w + b)
    if step in (0, 10, 50, 100, 500):
        acc = np.mean((p > 0.5) == y_tr)
        print(f"  step {step:3d}: loss {bce(y_tr, p):.4f}, train accuracy {acc:.1%}")
    grad = p - y_tr                       # the whole gradient of BCE w.r.t. z, for every point
    w -= lr * X_tr.T @ grad / len(y_tr)
    b -= lr * grad.mean()
p_te = sigmoid(X_te @ w + b)
print(f"  test accuracy {np.mean((p_te > 0.5) == y_te):.1%}, w = {np.round(w, 3)}, b = {b:.3f}")

# --- Part B: why not squared error? -------------------------------------------
print("\nPart B: the true class is 1 and the model says p")
print(f"  {'p':>6} {'squared error':>14} {'cross-entropy':>14}")
for p in [0.9, 0.5, 0.1, 0.01, 0.001]:
    print(f"  {p:>6} {(1 - p) ** 2:>14.3f} {-np.log(p):>14.3f}")

# --- Part C: three classes with softmax ---------------------------------------
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)  # subtract the max so exp never overflows
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(y, P, eps=1e-12):
    return -np.mean(np.log(P[np.arange(len(y)), y] + eps))


names = ["occasional", "regular", "big spender"]
X, y = make_shoppers([(6, 60), (14, 90), (10, 160)])
X_tr, y_tr, X_te, y_te = split(X, y)
X_tr, X_te = standardize(X_tr, X_te)
K = 3
W, b = np.zeros((2, K)), np.zeros(K)
Y = np.eye(K)[y_tr]                        # one-hot targets
print("\nPart C: softmax regression, 3 classes")
for step in range(1001):
    P = softmax(X_tr @ W + b)
    if step in (0, 100, 1000):
        print(f"  step {step:4d}: loss {cross_entropy(y_tr, P):.4f}, train accuracy {np.mean(P.argmax(1) == y_tr):.1%}")
    G = (P - Y) / len(y_tr)                # same shape of gradient as Part A: prediction minus truth
    W -= 0.5 * X_tr.T @ G
    b -= 0.5 * G.sum(axis=0)
P_te = softmax(X_te @ W + b)
pred = P_te.argmax(1)
print(f"  test accuracy {np.mean(pred == y_te):.1%}")
print("  confusion matrix (rows = true, columns = predicted):")
for i in range(K):
    row = [int(np.sum((y_te == i) & (pred == j))) for j in range(K)]
    print(f"    {names[i]:<12} {row}")
print(f"  one test shopper's probabilities: {np.round(P_te[0], 3)} (true: {names[y_te[0]]})")

# --- Part D: language models are classifiers ----------------------------------
print("\nPart D: loss of a model that knows nothing (uniform guess) = ln(number of classes)")
for V in [3, 65, 50_257]:
    print(f"  {V:>6} classes -> {np.log(V):.3f}")
