"""Chapter 5 — Neural networks: layers, backpropagation in matrix form, and training.

  1. a problem no linear model can solve: two classes arranged in rings
  2. a multi-layer perceptron (MLP) with matrix backpropagation, gradient-checked
  3. training with mini-batches
  4. initialization: zero weights, too small, too large, He
  5. optimizers: plain SGD, momentum, Adam
Needs NumPy; matplotlib (optional) to save the figures.
Run: python neural_network.py
"""
import numpy as np


def rings(n, seed):
    r = np.random.default_rng(seed)
    y = r.integers(0, 2, n)
    radius = np.where(y == 0, 1.0, 2.2) + r.normal(0, 0.25, n)
    angle = r.uniform(0, 2 * np.pi, n)
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)]), y


X_tr, y_tr = rings(800, 0)
X_te, y_te = rings(400, 1)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def bce(p, y, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


# --- 1. logistic regression on the rings --------------------------------------
lw, lb = np.zeros(2), 0.0
for _ in range(2000):
    p = sigmoid(X_tr @ lw + lb)
    lw -= 0.1 * X_tr.T @ (p - y_tr) / len(y_tr)
    lb -= 0.1 * np.mean(p - y_tr)
print(f"1. logistic regression: test accuracy {np.mean((sigmoid(X_te @ lw + lb) > 0.5) == y_te):.1%}")


# --- 2. the MLP ------------------------------------------------------------------
class MLP:
    """Linear -> ReLU -> ... -> Linear, with a sigmoid output for two classes."""

    def __init__(self, sizes, seed=0, init="he", scale=None):
        r = np.random.default_rng(seed)
        self.W, self.b = [], []
        for m, n in zip(sizes[:-1], sizes[1:]):
            if init == "zero":
                W = np.zeros((m, n))
            elif init == "he":
                W = r.normal(0, np.sqrt(2 / m), (m, n))
            else:
                W = r.normal(0, scale, (m, n))
            self.W.append(W)
            self.b.append(np.zeros(n))

    def params(self):
        return self.W + self.b

    def forward(self, X):
        self.h = [X]                                   # inputs to each layer, kept for backward
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.h[-1] @ W + b
            last = i == len(self.W) - 1
            self.h.append(z if last else np.maximum(z, 0))
        return self.h[-1][:, 0]                        # the logit

    def backward(self, dz_out):
        """dz_out = dLoss/dlogit for each example. Returns gradients in the order of params()."""
        g = dz_out[:, None]
        dW, db = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            if i < len(self.W) - 1:
                g = g * (self.h[i + 1] > 0)           # through the ReLU
            dW[i] = self.h[i].T @ g
            db[i] = g.sum(0)
            g = g @ self.W[i].T                        # to the previous layer
        return dW + db


def loss_and_grad(net, X, y):
    p = sigmoid(net.forward(X))
    return bce(p, y), (p - y) / len(y)


net = MLP([2, 16, 16, 1], seed=3)
print(f"\n2. MLP 2-16-16-1: {sum(p.size for p in net.params())} parameters")
_, dz = loss_and_grad(net, X_tr[:50], y_tr[:50])
grads = net.backward(dz)
worst = 0.0
for P, G in zip(net.params(), grads):
    for idx in [tuple(0 for _ in P.shape), tuple(s - 1 for s in P.shape)]:
        old = P[idx]
        P[idx] = old + 1e-6; lp, _ = loss_and_grad(net, X_tr[:50], y_tr[:50])
        P[idx] = old - 1e-6; lm, _ = loss_and_grad(net, X_tr[:50], y_tr[:50])
        P[idx] = old
        worst = max(worst, abs((lp - lm) / 2e-6 - G[idx]))
print(f"  gradient check: largest difference from numerical gradient {worst:.1e}")


# --- 3. training -----------------------------------------------------------------
class Optimizer:
    def __init__(self, params, kind, lr, beta1=0.9, beta2=0.999):
        self.p, self.kind, self.lr, self.b1, self.b2, self.t = params, kind, lr, beta1, beta2, 0
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]

    def step(self, grads):
        self.t += 1
        for P, G, m, v in zip(self.p, grads, self.m, self.v):
            if self.kind == "sgd":
                P -= self.lr * G
            elif self.kind == "momentum":
                m *= self.b1; m += G                   # running sum of past gradients
                P -= self.lr * m
            else:                                      # adam
                m *= self.b1; m += (1 - self.b1) * G
                v *= self.b2; v += (1 - self.b2) * G * G
                mh, vh = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
                P -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def train(net, kind="adam", lr=0.01, epochs=60, batch=32, seed=0, log=None):
    opt = Optimizer(net.params(), kind, lr)
    r = np.random.default_rng(seed)
    history = []
    for epoch in range(1, epochs + 1):
        order = r.permutation(len(y_tr))
        for s in range(0, len(y_tr), batch):
            idx = order[s:s + batch]
            _, dz = loss_and_grad(net, X_tr[idx], y_tr[idx])
            opt.step(net.backward(dz))
        L, _ = loss_and_grad(net, X_tr, y_tr)
        history.append(L)
        if log and epoch in log:
            acc = np.mean((net.forward(X_te) > 0) == y_te)
            print(f"  epoch {epoch:3d}: training loss {L:.4f}, test accuracy {acc:.1%}")
    return history


print("\n3. training the 2-16-16-1 network with Adam, batches of 32")
net = MLP([2, 16, 16, 1], seed=3)
train(net, log=(1, 5, 20, 60))
trained = net

# --- 4. initialization -----------------------------------------------------------
print("\n4. initialization")
z = MLP([2, 16, 16, 1], init="zero")
train(z, epochs=20)
print(f"  all weights zero: test accuracy {np.mean((z.forward(X_te) > 0) == y_te):.1%}; "
      f"distinct hidden units in layer 1: {len(np.unique(np.round(z.W[0], 6), axis=1)[0])}")

x = np.random.default_rng(5).normal(0, 1, (1000, 256))
print("  spread (standard deviation) of activations through 10 ReLU layers of width 256:")
print(f"  {'weights':<22} " + " ".join(f"{'L' + str(k):>8}" for k in (1, 2, 4, 6, 8, 10)))
for name, init, scale in [("std 0.01", "normal", 0.01), ("std 0.2", "normal", 0.2), ("He: std sqrt(2/256)", "he", None)]:
    deep = MLP([256] * 11, seed=1, init=init, scale=scale)
    h, stds = x, []
    for W, bias in zip(deep.W, deep.b):
        h = np.maximum(h @ W + bias, 0)
        stds.append(h.std())
    print(f"  {name:<22} " + " ".join(f"{stds[k - 1]:>8.2g}" for k in (1, 2, 4, 6, 8, 10)))

# --- 5. optimizers ---------------------------------------------------------------
print("\n5. optimizers: training loss after 5 and 30 epochs (same network, same batches)")
for kind, lr in [("sgd", 0.05), ("momentum", 0.005), ("adam", 0.01)]:
    hist = train(MLP([2, 16, 16, 1], seed=3), kind=kind, lr=lr, epochs=30)
    print(f"  {kind:<9} lr {lr:<6} epoch 5: {hist[4]:.4f}   epoch 30: {hist[-1]:.4f}")

# --- figures ---------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("(install matplotlib to save the figures)")

g1, g2 = np.meshgrid(np.linspace(-3.5, 3.5, 300), np.linspace(-3.5, 3.5, 300))
G = np.column_stack([g1.ravel(), g2.ravel()])
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, (title, prob) in zip(axes, [("logistic regression", sigmoid(G @ lw + lb)),
                                    ("MLP 2-16-16-1", sigmoid(trained.forward(G)))]):
    ax.contourf(g1, g2, prob.reshape(g1.shape), levels=np.linspace(0, 1, 11), cmap="RdBu", alpha=0.35)
    ax.contour(g1, g2, prob.reshape(g1.shape), levels=[0.5], colors="black", linewidths=1.2)
    ax.scatter(*X_tr[y_tr == 0].T, s=6, color="tab:red")
    ax.scatter(*X_tr[y_tr == 1].T, s=6, color="tab:blue")
    ax.set_title(title); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig("fig1_rings.png", dpi=120)

zs = np.linspace(-4, 4, 200)
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(zs, sigmoid(zs), label="sigmoid")
ax.plot(zs, np.tanh(zs), label="tanh")
ax.plot(zs, np.maximum(zs, 0), label="ReLU")
ax.axhline(0, color="gray", lw=0.6); ax.set_ylim(-1.3, 3); ax.legend(fontsize=8); ax.set_xlabel("z")
ax.set_title("Three activation functions")
fig.tight_layout(); fig.savefig("fig0_activations.png", dpi=120)
print("\nsaved fig0_activations.png and fig1_rings.png")
