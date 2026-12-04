# Chapter 4 — Gradients by hand and by machine: a tiny autograd engine

Chapters 1 and 3 trained models by gradient descent, and in both we worked out the derivatives by hand. That is not practical for a network with many layers. Deep-learning libraries compute gradients automatically, by a method called **reverse-mode automatic differentiation**, or **backpropagation**. This chapter explains the method and implements it in about 100 lines of Python, so that the `loss.backward()` call used in every later chapter is fully understood.

Code: [`autograd.py`](autograd.py) (plain Python, no libraries) produces every number below.

## 4.1 The chain rule

A model is built from simple operations, such as addition, multiplication, exp and tanh, each with a known derivative. The **chain rule** combines them. If L depends on e, and e depends on a, then

$$\frac{\partial L}{\partial a} = \frac{\partial L}{\partial e} \cdot \frac{\partial e}{\partial a}$$

The derivative of the loss with respect to any input is therefore the product of the local derivatives along the path from the loss back to that input; if there are several paths, the contributions of the paths are added. Backpropagation computes this for every input at once, by visiting the operations in reverse order.

## 4.2 A worked example

Let a = 2, b = −3, c = 10 and compute

```
d = a * b      = -6
e = d + c      =  4
L = e ** 2     = 16
```

This is the **forward pass**. The **backward pass** starts from ∂L/∂L = 1 and moves towards the inputs:

1. L = e², so ∂L/∂e = 2e = **8**.
2. e = d + c. The derivative of a sum with respect to each term is 1, so the gradient passes through unchanged: ∂L/∂d = 8 and ∂L/∂c = **8**.
3. d = a × b. The derivative of a product with respect to one factor is the other factor: ∂L/∂a = b × 8 = **−24** and ∂L/∂b = a × 8 = **16**.

Each step uses only the local derivative of one operation and the gradient that arrived from the step before. This locality is what allows the procedure to be automated.

## 4.3 Recording the computation: the `Value` class

To automate the backward pass, each number must remember how it was computed. We wrap every number in a `Value` object that stores

- `data`, the number itself;
- `grad`, the derivative of the final output with respect to this number, initially 0;
- `_parents`, the Values it was computed from;
- `_backward`, a function that passes `grad` on to the parents using the local derivative.

Multiplication, for example:

```python
def __mul__(self, other):
    out = Value(self.data * other.data, (self, other), "*")
    def _backward():
        self.grad += other.data * out.grad    # d(a*b)/da = b
        other.grad += self.data * out.grad   # d(a*b)/db = a
    out._backward = _backward
    return out
```

Every operation follows the same pattern: compute the result, and record how to send gradients back. The file implements `+`, `*`, `**` (with a constant exponent), `exp`, `log` and `tanh`; subtraction and division are built from these.

The objects and their parent links form a **computational graph**. `backward()` processes it in three steps:

1. Order the Values so that each appears after all the Values it depends on (a **topological sort**).
2. Set the output's gradient to 1.
3. Visit the Values in reverse order and call each one's `_backward`.

The reverse order guarantees that a Value's gradient is complete before it is passed on. On the example of Section 4.2, the engine gives ∂L/∂a = −24, ∂L/∂b = 16 and ∂L/∂c = 8, the same as the hand calculation.

## 4.4 Two common mistakes

**Assigning instead of accumulating.** Consider y = x × x at x = 3, whose derivative is 2x = 6. Here `x` is both inputs of the multiplication, so its `_backward` writes to `x.grad` twice, once for each path. With `+=` the two contributions, 3 and 3, add to 6. With `=` the second would replace the first, giving 3. Whenever a value is used in more than one place, its gradient is the sum over all its uses, so gradients must be accumulated.

**Not resetting between steps.** For the same reason, calling `backward()` twice without resetting gives 12 instead of 6: the second call adds to the first. Gradients must be set to zero before each training step. This is the purpose of `optimizer.zero_grad()` in PyTorch.

## 4.5 Checking gradients numerically

A derivative can also be estimated directly from its definition, by changing the input slightly and measuring the change in the output:

$$f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}$$

This needs two evaluations of f per parameter, which is far too slow for training, but it is a reliable test. For f(x) = tanh(x²) · e^(−x) + log(x + 2), with h = 10⁻⁶:

| x | Automatic | Numerical |
|---|---|---|
| −1.0 | −3.353445 | −3.353445 |
| 0.5 | +0.821597 | +0.821597 |
| 2.0 | +0.115481 | +0.115481 |

The two agree to six decimal places. Comparing against numerical derivatives in this way, a **gradient check**, should be done whenever a new operation is added.

## 4.6 Linear regression without hand-written derivatives

With `Value`, the line fit of Chapter 1 needs no derivative formulas. We write down the loss and let `backward()` compute the gradients:

```python
w, b = Value(0.0), Value(0.0)
for step in range(5001):
    loss = sum(((w * x + b) - y) ** 2 for x, y in zip(hours, scores)) / len(hours)
    w.grad, b.grad = 0.0, 0.0     # 1. reset the gradients
    loss.backward()               # 2. compute them
    w.data -= 0.02 * w.grad       # 3. take a step
    b.data -= 0.02 * b.grad
```

On the 20 students of Chapter 1:

```
step    0: w = 0.0000, b = 0.0000, loss = 4081.2500
step    1: w = 13.6648, b = 2.4700, loss = 449.4252
step  100: w = 8.2977, b = 18.3308, loss = 69.1932
step 1000: w = 6.1324, b = 31.6383, loss = 32.5946
step 5000: w = 6.1308, b = 31.6476, loss = 32.5946
```

These are the same numbers as in Section 1.6, to every printed digit. The three steps, reset, backward, update, form the training loop of every model in the rest of the book.

## 4.7 From a line to a network

Because gradients are now computed automatically, we can build larger models without deriving anything by hand.

- A **neuron** computes a weighted sum of its inputs plus a bias and passes it through a non-linear function, here tanh. This is the linear score of Chapter 3 followed by a squashing function.
- A **layer** is a set of neurons that read the same inputs.
- A **network** feeds the outputs of one layer into the next.

A standard test is **XOR**: the output is 1 when exactly one of two binary inputs is 1. The four points (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→0 cannot be separated by a straight line, so the linear models of Chapters 1–3 cannot represent this function. A network with 2 inputs, one hidden layer of 8 tanh neurons and 1 linear output has 33 parameters:

```
step   0: loss = 1.5227
step 100: loss = 0.0120
step 300: loss = 0.0000
predictions: [0, 0] -> 0.00, [0, 1] -> 1.00, [1, 0] -> 1.00, [1, 1] -> 0.00
```

The hidden layer maps the inputs to a new representation in which the two classes can be separated by a straight line. Without the non-linear function the network would collapse to a single linear map (Exercise 3), so the non-linearity is essential.

## 4.8 The same computation in PyTorch

PyTorch tensors implement the same idea as our `Value` class, extended to whole arrays and implemented efficiently. The example of Section 4.2:

```python
import torch
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)
c = torch.tensor(10.0, requires_grad=True)
L = (a * b + c) ** 2
L.backward()
print(a.grad, b.grad, c.grad)   # tensor(-24.) tensor(16.) tensor(8.)
```

`requires_grad=True` tells PyTorch to record the operations applied to the tensor, building the computational graph, and `L.backward()` traverses it in reverse as in Section 4.3.

## Key ideas

- **Backpropagation** applies the chain rule over a graph of simple operations, in reverse order.
- Each operation needs only its **local derivative** and the gradient arriving from its output.
- A value used in several places receives the **sum** of the gradients from each use; gradients must be accumulated and reset before each step.
- A **gradient check** compares automatic derivatives with numerical ones.
- The training loop is: reset gradients, call `backward()`, update parameters.
- A hidden layer with a non-linear function can represent functions, such as XOR, that no linear model can.

## Exercises

1. Add a `relu` operation, max(0, x). What is its local derivative? Run a gradient check at x = −1, 1 and 0. What happens at 0, and why?
2. Add a `sigmoid` operation and train the logistic regression of Chapter 3 with `Value`. Compare the weights with those from `classification.py`.
3. Remove the tanh from the hidden layer and train on XOR again. Show algebraically that the network is now a linear function of its inputs, and explain why it cannot fit XOR.
4. Count the `Value` objects created in one forward pass of the XOR network on all four points. Estimate the count for a network with one million parameters, and explain why libraries operate on arrays instead.
5. Train the XOR network with several different random seeds. Does it always succeed? What does this suggest about the role of the initial weights?

---
Previous: [Chapter 3](../03_classification/README.md) · [Contents](../../README.md) · Next: [Chapter 5 — Neural networks](../05_neural_networks/README.md)
