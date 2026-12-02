"""Chapter 5 — Neural networks: teaching a network to add.

Chapter 4's network worked one number at a time. Here the same ideas run on
whole matrices, which is how every real framework works.

Part A: one linear neuron learns a + b.
Part B: a 2-16-8-1 ReLU network, with backprop written as matrix operations,
        checked against numerical gradients.
Part C: why the notebook's "broken" network fails, changing ONE thing at a time.
Part D: what each model does outside the range it was trained on.
Needs only NumPy. Run: python neural_network.py
"""
import numpy as np

SCALE = 100.0


def make_data(n, seed):
    r = np.random.default_rng(seed)
    x = r.integers(0, 100, size=(n, 2)).astype(float)
    return x / SCALE, x.sum(axis=1, keepdims=True) / SCALE   # scaled to roughly 0..2


X_train, Y_train = make_data(2000, seed=0)
X_val, Y_val = make_data(500, seed=1)
TESTS = np.array([[10, 20], [50, 50], [7, 2]], dtype=float)


# --- Part A: one neuron ----------------------------------------------------------
print("Part A: one linear neuron, y = w1*a + w2*b + c")
rng = np.random.default_rng(0)
w, c = rng.normal(0, 1, size=(2, 1)), 0.0
for step in range(301):
    pred = X_train @ w + c
    err = pred - Y_train
    if step in (0, 10, 100, 300):
        print(f"  step {step:3d}: loss {np.mean(err ** 2):.6f}, w1 = {w[0, 0]:.3f}, w2 = {w[1, 0]:.3f}, c = {c:.3f}")
    w -= 0.5 * 2 * X_train.T @ err / len(X_train)
    c -= 0.5 * 2 * err.mean()
print("  The answer is w1 = w2 = 1, c = 0: the neuron has discovered addition.")


# --- Part B: a multi-layer network, written with matrices -------------------------
class MLP:
    """Layers of Linear -> ReLU, with a plain Linear layer at the end."""

    def __init__(self, sizes, seed=0):
        r = np.random.default_rng(seed)
        # He initialization: scale weights by sqrt(2 / fan_in) so signals keep their size through ReLUs
        self.W = [r.normal(0, np.sqrt(2 / m), size=(m, n)) for m, n in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros((1, n)) for n in sizes[1:]]

    def params(self):
        return self.W + self.b

    def forward(self, X):
        self.acts = [X]                      # remember every layer's input for the backward pass
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = z if i == len(self.W) - 1 else np.maximum(z, 0)   # ReLU on hidden layers only
            self.acts.append(h)
        return h

    def backward(self, dout):
        """dout = dLoss/dOutput. Returns gradients in the same order as params()."""
        dW, db = [None] * len(self.W), [None] * len(self.b)
        g = dout
        for i in reversed(range(len(self.W))):
            if i < len(self.W) - 1:
                g = g * (self.acts[i + 1] > 0)      # ReLU passes gradient only where it was active
            dW[i] = self.acts[i].T @ g               # same rule as Chapter 4's multiply, for matrices
            db[i] = g.sum(axis=0, keepdims=True)
            g = g @ self.W[i].T                      # hand the gradient to the previous layer
        return dW + db


def mse_and_grad(pred, Y):
    err = pred - Y
    return np.mean(err ** 2), 2 * err / len(Y)


class Adam:
    """Gradient descent with momentum and a per-parameter step size (what the notebook uses)."""

    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g              # running average of the gradient
            v *= self.b2; v += (1 - self.b2) * g * g          # running average of its square
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


print("\nPart B: gradient check of the matrix backward pass (2-16-8-1 network)")
net = MLP([2, 16, 8, 1], seed=3)
Xs, Ys = X_train[:20], Y_train[:20]
loss, dout = mse_and_grad(net.forward(Xs), Ys)
grads = net.backward(dout)
worst = 0.0
for p, g in zip(net.params(), grads):
    for idx in [(0, 0), (p.shape[0] - 1, p.shape[1] - 1)]:
        old = p[idx]
        p[idx] = old + 1e-6; lp, _ = mse_and_grad(net.forward(Xs), Ys)
        p[idx] = old - 1e-6; lm, _ = mse_and_grad(net.forward(Xs), Ys)
        p[idx] = old
        worst = max(worst, abs((lp - lm) / 2e-6 - g[idx]))
print(f"  parameters: {sum(p.size for p in net.params())}, largest gap between backprop and numerical gradient: {worst:.1e}")


# --- Part C: the notebook's broken network, one change at a time -------------------
def train(sizes, lr, epochs, batch_size, seed=42):
    net = MLP(sizes, seed=seed)
    opt = Adam(net.params(), lr)
    r = np.random.default_rng(seed)
    updates = 0
    for _ in range(epochs):
        order = r.permutation(len(X_train))
        for start in range(0, len(X_train) - batch_size + 1, batch_size):
            idx = order[start:start + batch_size]
            _, dout = mse_and_grad(net.forward(X_train[idx]), Y_train[idx])
            opt.step(net.backward(dout))
            updates += 1
    val, _ = mse_and_grad(net.forward(X_val), Y_val)
    preds = net.forward(TESTS / SCALE)[:, 0] * SCALE
    return net, updates, val, preds


def report(name, result):
    _, updates, val, preds = result
    worst = np.max(np.abs(preds - TESTS.sum(axis=1)))
    shown = ", ".join(f"{a:.0f}+{b:.0f}={p:.1f}" for (a, b), p in zip(TESTS, preds))
    print(f"  {name:<44} updates {updates:>6}  val MSE {val:.6f}  worst error {worst:6.2f}  [{shown}]")


print("\nPart C: the notebook's 'broken' and 'fixed' runs, then one change at a time")
report("broken: [16,8], full batch, lr 0.01, 40 ep", train([2, 16, 8, 1], 0.01, 40, 2000))
report("fixed: [32,16], batch 32, lr 0.001, 200 ep", train([2, 32, 16, 1], 0.001, 200, 32))
print("  -- change only one thing from 'broken' --")
report("only more full-batch steps (12,400)", train([2, 16, 8, 1], 0.01, 12400, 2000))
report("only mini-batches of 32 (40 epochs)", train([2, 16, 8, 1], 0.01, 40, 32))
report("only lr 0.001", train([2, 16, 8, 1], 0.001, 40, 2000))
report("only bigger network [32,16]", train([2, 32, 16, 1], 0.01, 40, 2000))


# --- Part D: outside the training range --------------------------------------------
print("\nPart D: trained on numbers 0-99; now ask about bigger numbers")
mlp = train([2, 32, 16, 1], 0.001, 200, 32)[0]
far = np.array([[150, 150], [300, 400], [1000, 2000]], dtype=float)
lin_pred = (far / SCALE @ w + c)[:, 0] * SCALE
mlp_pred = mlp.forward(far / SCALE)[:, 0] * SCALE
for (a, b), lp, mp in zip(far, lin_pred, mlp_pred):
    print(f"  {a:>6.0f} + {b:<6.0f} = {a + b:>6.0f} | one neuron: {lp:9.2f} | 2-32-16-1 network: {mp:9.2f}")
