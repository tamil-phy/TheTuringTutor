# Chapter 4 — Gradients by hand and by machine: a tiny autograd engine

In Chapters 1 and 3 we worked out every derivative by hand. That stops being possible once a model has more than a few layers, so every deep-learning library computes gradients automatically. In this chapter we build that machinery ourselves in about 100 lines of plain Python, and check it three ways. After this, `loss.backward()` in PyTorch will never be magic again.

Code in this folder: [`autograd.py`](autograd.py) (pure Python, no libraries).

## 4.1 The chain rule is all there is

Every model is built from small operations: add, multiply, exp, tanh. We know the derivative of each one. The **chain rule** tells us how to combine them: if L depends on e, and e depends on a, then

$$\frac{\partial L}{\partial a} = \frac{\partial L}{\partial e} \cdot \frac{\partial e}{\partial a}$$

So to get the gradient of the loss with respect to any input, we multiply local derivatives along the path from the loss back to that input. **Backpropagation** is simply doing that for every input at once, in the right order.

## 4.2 A worked example

Take a = 2, b = −3, c = 10 and compute:

```
d = a * b      = -6
e = d + c      =  4
L = e ** 2     = 16
```

That is the **forward pass**. Now go backwards, starting from ∂L/∂L = 1:

1. L = e², so ∂L/∂e = 2e = **8**.
2. e = d + c. Addition passes the gradient through unchanged: ∂L/∂d = 8 and ∂L/∂c = **8**.
3. d = a × b. Multiplication sends each input the *other* input times the incoming gradient: ∂L/∂a = b × 8 = **−24** and ∂L/∂b = a × 8 = **16**.

That is the **backward pass**. Notice that each step only needed its own local rule and the gradient arriving from above. That is what lets a machine do it.

## 4.3 The `Value` class

Our engine wraps every number in a `Value` that remembers three things: its number (`data`), the Values it was made from (`_parents`), and a small function (`_backward`) that knows how to pass a gradient back to those parents.

```python
def __mul__(self, other):
    out = Value(self.data * other.data, (self, other), "*")
    def _backward():
        self.grad += other.data * out.grad    # d(a*b)/da = b
        other.grad += self.data * out.grad   # d(a*b)/db = a
    out._backward = _backward
    return out
```

Every operation follows that pattern: compute the result, then record the local derivative. The file defines `+`, `*`, `**`, `exp`, `log` and `tanh`; subtraction and division are built from those.

`backward()` then does three things:

1. Sort all the Values so that each one comes after everything it was made from (a **topological sort**).
2. Set the output's own gradient to 1.
3. Walk the list in reverse, calling each Value's `_backward`.

Running it on the example above reproduces the hand calculation exactly: dL/da = −24, dL/db = 16, dL/dc = 8.

## 4.4 Two bugs everyone hits

**Assigning instead of adding.** Take y = x × x at x = 3. The true gradient is 2x = 6. Here `x` is *both* parents of the multiplication, so its `_backward` writes to `x.grad` twice. With `+=` the two contributions, 3 and 3, add up to 6. With `=` the second overwrites the first and you get 3. Whenever a value is used in more than one place, its gradients must be **accumulated**.

**Forgetting to reset.** Because gradients accumulate, calling `backward()` twice gives 12 instead of 6. Every training step must set the gradients to zero first. This is exactly why PyTorch training loops call `optimizer.zero_grad()`.

## 4.5 Trust, but check: numerical gradients

How do we know the engine is right? Compare it with brute force. Nudge x by a tiny h and see how much the output moves:

$$f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}$$

This is too slow for training (two forward passes per parameter) but perfect for testing. For f(x) = tanh(x²)·e^(−x) + log(x + 2):

| x | Autograd | Numerical |
|---|---|---|
| −1.0 | −3.353445 | −3.353445 |
| 0.5 | +0.821597 | +0.821597 |
| 2.0 | +0.115481 | +0.115481 |

They agree to six decimal places. Whenever you write a new operation, run this **gradient check** before you trust it.

## 4.6 Chapter 1, without a single hand-written derivative

Here is the Chapter 1 line fit rewritten with `Value`. There are no formulas for dw and db anywhere; the loss is just written down, and `backward()` works out the gradients:

```python
w, b = Value(0.0), Value(0.0)
for step in range(2001):
    loss = sum(((w * xi + b) - yi) ** 2 for xi, yi in zip(xs, ys)) / len(xs)
    w.grad, b.grad = 0.0, 0.0     # 1. zero the gradients
    loss.backward()               # 2. compute them
    w.data -= 0.01 * w.grad       # 3. step downhill
    b.data -= 0.01 * b.grad
```

```
step    0: w = 0.0000, b = 0.0000, loss = 54.1000
step  500: w = 1.1793, b = 1.1760, loss = 0.5635
step 2000: w = 1.1697, b = 1.2364, loss = 0.5624
```

These are the same numbers as Chapter 1, digit for digit. Those three steps, zero, backward, update, are the training loop of every model in the rest of this book.

## 4.7 From a line to a network

With gradients for free, we can stack as many operations as we like. A **neuron** is Chapter 3's linear score followed by a squashing function (here tanh); a **layer** is several neurons reading the same inputs; a **network** feeds one layer's outputs into the next.

The classic test is **XOR**: output 1 when exactly one of two inputs is 1. No single straight line separates those four points, so the models of Chapters 1–3 cannot learn it. A network with 2 inputs, 8 hidden tanh neurons and 1 output (33 parameters) can:

```
step   0: loss = 1.5227
step 100: loss = 0.0120
step 300: loss = 0.0000
predictions: [0, 0] -> 0.00, [0, 1] -> 1.00, [1, 0] -> 1.00, [1, 1] -> 0.00
```

The hidden layer bends the space so that a straight line *can* separate the points in it. Chapter 5 builds on exactly this, with PyTorch doing the bookkeeping.

## 4.8 The same thing in PyTorch

PyTorch's tensors are our `Value` class, generalized to whole arrays and running fast. The worked example looks almost identical:

```python
import torch
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)
c = torch.tensor(10.0, requires_grad=True)
L = (a * b + c) ** 2
L.backward()
print(a.grad, b.grad, c.grad)
```

Run it and check that it prints −24, 16 and 8, the same as our engine. `requires_grad=True` asks PyTorch to record the graph, and `.backward()` walks it in reverse, exactly as ours does.

## Key ideas

- **Backpropagation** is the chain rule applied in reverse order over a graph of simple operations.
- Each operation only needs its **local derivative** and the gradient arriving from above.
- Gradients must be **accumulated** (`+=`) and **reset to zero** before each step.
- A **gradient check** against numerical derivatives catches mistakes.
- The training loop is always: zero gradients, `backward()`, update.
- A hidden layer lets a network learn patterns, like XOR, that no straight line can.

## Exercises

1. Add a `relu` operation (output max(0, x)). What is its local derivative? Check it with the numerical gradient, including at x = 0. What do you notice?
2. Add `sigmoid` and train logistic regression from Chapter 3 with `Value`. Do you get the same weights?
3. Replace the hidden layer's tanh with no activation at all and retrain on XOR. Why does it fail? (Hint: what is a linear function of a linear function?)
4. Count how many `Value` objects one forward pass of the XOR network creates. Why is a pure-Python engine too slow for a real language model?
5. Change the XOR network's random seed several times. Does it always learn? What does that tell you about starting weights?

---
Previous: [Chapter 3](../03_classification/README.md) · [Contents](../../README.md) · Next: [Chapter 5 — Neural networks: teaching a network to add](../05_neural_networks/README.md)
