"""Chapter 4 — Gradients by hand and by machine: a tiny autograd engine.

A Value holds a number and remembers how it was made. Calling backward()
on the final result fills in .grad for every Value that fed into it.
Pure Python, no libraries. Run: python autograd.py
"""
import math
import random


class Value:
    def __init__(self, data, parents=(), op=""):
        self.data = data
        self.grad = 0.0
        self._parents = parents
        self._op = op
        self._backward = lambda: None   # how to pass my gradient to my parents

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # --- operations: each one computes a result AND records its local derivatives ---
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # d(a+b)/da = 1, d(a+b)/db = 1
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # d(a*b)/da = b, d(a*b)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only constant powers"
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():
            # d(a^k)/da = k * a^(k-1)
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad     # d(e^a)/da = e^a
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1 / self.data) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    # conveniences built from the operations above
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __truediv__(self, other): return self * other ** -1
    def __radd__(self, other): return self + other
    def __rsub__(self, other): return (-self) + other
    def __rmul__(self, other): return self * other

    def backward(self):
        # 1. order the graph so every node comes after everything it depends on
        order, seen = [], set()

        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v._parents:
                    visit(p)
                order.append(v)
        visit(self)
        # 2. the output's gradient with respect to itself is 1
        self.grad = 1.0
        # 3. walk backwards, each node handing its gradient to its parents (the chain rule)
        for v in reversed(order):
            v._backward()


def numerical_grad(f, x, h=1e-6):
    """The slope by brute force: nudge x a little and see how much f changes."""
    return (f(x + h) - f(x - h)) / (2 * h)


# --- Part A: one expression, by hand, by machine, by brute force ---------------
print("Part A: L = (a*b + c)^2 with a=2, b=-3, c=10")
a, b, c = Value(2.0), Value(-3.0), Value(10.0)
d = a * b          # -6
e = d + c          # 4
L = e ** 2         # 16
L.backward()
print(f"  L = {L.data}")
print(f"  autograd:   dL/da = {a.grad}, dL/db = {b.grad}, dL/dc = {c.grad}")
print(f"  by hand:    dL/da = 2e*b = {2*4*-3}, dL/db = 2e*a = {2*4*2}, dL/dc = 2e = {2*4}")
print(f"  numerical:  dL/da = {numerical_grad(lambda x: (x*-3+10)**2, 2.0):.4f}")

# --- Part B: why gradients must be ADDED (+=), not assigned ------------------
print("\nPart B: y = x * x at x = 3 (x is used twice)")
x = Value(3.0)
y = x * x
y.backward()
print(f"  dy/dx = {x.grad}  (should be 2x = 6; with '=' instead of '+=' you would get 3)")

# --- Part C: gradients pile up unless you reset them -------------------------
print("\nPart C: calling backward twice without resetting")
x = Value(3.0)
y = x * x
y.backward()
y.backward()
print(f"  dy/dx = {x.grad}  (12, not 6: always zero the gradients before each step)")

# --- Part D: check every operation against brute force -----------------------
print("\nPart D: autograd vs numerical gradient for f(x) = tanh(x^2) * exp(-x) + log(x + 2)")
f_num = lambda t: math.tanh(t ** 2) * math.exp(-t) + math.log(t + 2)
for x0 in [-1.0, 0.5, 2.0]:
    x = Value(x0)
    f = (x ** 2).tanh() * (-x).exp() + (x + 2).log()
    f.backward()
    print(f"  x = {x0:>4}: autograd {x.grad:+.6f}, numerical {numerical_grad(f_num, x0):+.6f}")

# --- Part E: Chapter 1 again, with no hand-written derivatives ---------------
print("\nPart E: fit score = w*hours + b to the Chapter 1 data with autograd")
xs = [5.4, 9.5, 1.9, 9.5, 3.5, 4.5, 8.4, 4.4, 5.7, 0.8, 7.7, 5.6, 3.6, 8.0, 3.4, 4.8, 1.8, 4.3, 2.4, 3.0]
ys = [65, 86, 52, 92, 41, 50, 80, 57, 67, 40, 88, 60, 53, 89, 57, 65, 42, 50, 49, 52]
w, b = Value(0.0), Value(0.0)
for step in range(5001):
    loss = sum(((w * xi + b) - yi) ** 2 for xi, yi in zip(xs, ys)) / len(xs)
    w.grad, b.grad = 0.0, 0.0          # zero the gradients
    loss.backward()                    # compute them
    if step in (0, 1, 100, 1000, 5000):
        print(f"  step {step:4d}: w = {w.data:.4f}, b = {b.data:.4f}, loss = {loss.data:.4f}")
    w.data -= 0.02 * w.grad            # step downhill
    b.data -= 0.02 * b.grad

# --- Part F: a neuron, and a tiny network ------------------------------------
class Neuron:
    def __init__(self, n_in):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)

    def __call__(self, x):
        return (sum((wi * xi for wi, xi in zip(self.w, x)), self.b)).tanh()

    def parameters(self):
        return self.w + [self.b]


class MLP:
    """Layers of neurons; the last layer is linear (no tanh) so it can output any number."""
    def __init__(self, sizes):
        self.layers = [[Neuron(sizes[i]) for _ in range(sizes[i + 1])] for i in range(len(sizes) - 1)]

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            last = i == len(self.layers) - 1
            x = [(sum((wi * xi for wi, xi in zip(n.w, x)), n.b) if last else n(x)) for n in layer]
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for n in layer for p in n.parameters()]


print("\nPart F: a 2-8-1 network learns XOR, which no straight line can separate")
random.seed(1)
data = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]
net = MLP([2, 8, 1])
print(f"  parameters: {len(net.parameters())}")
for step in range(301):
    loss = sum((net(x) - t) ** 2 for x, t in data) / len(data)
    for p in net.parameters():
        p.grad = 0.0
    loss.backward()
    for p in net.parameters():
        p.data -= 0.1 * p.grad
    if step % 100 == 0:
        print(f"  step {step:3d}: loss = {loss.data:.4f}")
print("  predictions: " + ", ".join(f"{x} -> {net(x).data:.2f}" for x, _ in data))
