# Chapter 1 — Learning from data: linear regression from scratch

A model "learns" when it adjusts its numbers to make its mistakes smaller. That one sentence is the whole of machine learning, from a straight line to GPT. In this chapter we fit a line to ten points three ways: by guessing, by a formula, and by gradient descent. Gradient descent is the method every later model in this book uses, so it is the real goal of the chapter.

Code in this folder: [`linear_regression.py`](linear_regression.py) (NumPy only) and the notebook [`hands_on_linear_regression.ipynb`](hands_on_linear_regression.ipynb).

## 1.1 Why NumPy, not Python lists

Python lists are general containers. Adding two lists joins them, and multiplying two lists is an error:

```python
[1, 2, 3] + [4, 5, 6]          # [1, 2, 3, 4, 5, 6]   — joined, not added
[1, 2, 3] * [4, 5, 6]          # TypeError
```

NumPy arrays do arithmetic element by element, which is what we want for data:

```python
import numpy as np
np.array([1, 2, 3]) + np.array([4, 5, 6])   # array([5, 7, 9])
np.array([1, 2, 3]) * np.array([4, 5, 6])   # array([ 4, 10, 18])
```

Every model in this book is arrays of numbers multiplied and added together. NumPy here, and PyTorch tensors later, make that one line of code instead of a loop.

## 1.2 The data and the model

We have ten points:

| x | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| y | 1 | 3 | 2 | 5 | 7 | 8 | 8 | 9 | 10 | 12 |

Plot them and they rise roughly along a line. So our **model** is a line:

$$\hat{y} = w x + b$$

- `w` (weight) is the slope: how much ŷ rises when x rises by 1.
- `b` (bias) is the intercept: ŷ when x is 0.
- `ŷ` ("y-hat") is the model's **prediction**; `y` is the true value.

`w` and `b` are the model's **parameters**. Learning means finding good values for them.

## 1.3 Measuring mistakes: the loss

To say one line is better than another, we need a single number for "how wrong". For each point the error is y − ŷ. We square it so that misses above and below both count, and big misses count more. Then we average:

$$L(w, b) = \frac{1}{n} \sum_{i=1}^{n} \left(y_i - (w x_i + b)\right)^2$$

This is the **mean squared error (MSE)**, our **loss function**. Lower is better; zero means every point lies exactly on the line.

Try some guesses:

| Guess | w | b | Loss |
|---|---|---|---|
| A | 1.0 | 0.0 | 4.800 |
| B | 1.0 | 1.0 | 1.800 |
| C | 1.5 | 0.0 | 1.525 |

Guessing works, but it does not scale. GPT-2 small has 124 million parameters; nobody guesses those. We need a method.

## 1.4 The exact answer: closed form

For a line, calculus gives the best `w` and `b` directly. The loss is a smooth bowl, and at the bottom of a bowl the slope is zero in every direction. Setting both derivatives to zero and solving gives:

$$w = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}, \qquad b = \bar{y} - w \bar{x}$$

where x̄ and ȳ are the means. On our data: **w = 1.1697, b = 1.2364, loss = 0.5624.** This is the same line `sklearn.linear_model.LinearRegression` finds, because it solves the same equations.

Closed forms exist for lines, but not for neural networks. For those we need a method that only ever asks "which way is downhill from here?"

## 1.5 Rolling downhill: gradient descent

Picture the loss as a landscape over every possible (w, b). We start somewhere, say w = 0, b = 0, where the loss is 54.1. At each step we:

1. Compute the **gradient**: the slope of the loss in the w direction and in the b direction.
2. Take a small step the opposite way, downhill.
3. Repeat.

The derivatives of the MSE are:

$$\frac{\partial L}{\partial w} = -\frac{2}{n} \sum x_i (y_i - \hat{y}_i), \qquad \frac{\partial L}{\partial b} = -\frac{2}{n} \sum (y_i - \hat{y}_i)$$

And the update rule, with **learning rate** η (eta) setting the step size, is:

$$w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}$$

In code, the whole learning algorithm is six lines:

```python
w, b = 0.0, 0.0
for step in range(2000):
    error = y - (w * x + b)
    dw = -2 / n * np.sum(x * error)
    db = -2 / n * np.sum(error)
    w -= lr * dw
    b -= lr * db
```

With η = 0.01 it reaches the exact answer:

```
step     0: w = 0.0000, b = 0.0000, loss = 54.1000
step   500: w = 1.1793, b = 1.1760, loss = 0.5635
step  1000: w = 1.1703, b = 1.2328, loss = 0.5624
step  2000: w = 1.1697, b = 1.2364, loss = 0.5624
```

Gradient descent never saw the closed-form formula. It found the same line by only following the slope. That is exactly how a Transformer learns, with millions of parameters instead of two.

## 1.6 When it goes wrong: the learning rate

Change η from 0.01 to 0.05 and run again:

```
step     0: loss = 54.1
step     2: loss = 726.9
step     4: loss = 9,904.3
step    10: loss = 25,129,812.7
```

Each step overshoots the bottom of the bowl and lands higher up the other side, and the overshoot grows. This is **divergence**. Too small a learning rate is safe but slow; too large and training explodes. Choosing it is the first hyperparameter you will tune, and you will meet this exact failure again when training neural networks in Chapter 5.

## 1.7 Using the model

With w = 1.1697 and b = 1.2364, the prediction for a new point x = 12 is 1.1697 × 12 + 1.2364 ≈ **15.27**. The model has turned ten examples into a rule it can apply to inputs it has never seen. That is the point of learning.

## Key ideas

- A **model** is a function with adjustable **parameters** (here w and b).
- A **loss function** turns "how wrong" into one number (here MSE).
- **Gradient descent** lowers the loss by stepping against the gradient, scaled by the **learning rate**.
- Too large a learning rate makes training **diverge**.

## Exercises

1. Run the script with learning rates 0.001, 0.01, 0.02 and 0.03. How many steps does each need to get the loss below 0.57? Which ones diverge?
2. Replace MSE with mean *absolute* error, |y − ŷ|. Derive its gradient. What happens at y = ŷ?
3. Add an outlier point (10, 40). How far do w and b move? Why does squaring the error make the line chase outliers?
4. Extend the code to two inputs, ŷ = w₁x₁ + w₂x₂ + b, and fit it on the house data in [`linear_vs_polynomial.ipynb`](../02_overfitting/linear_vs_polynomial.ipynb) using size and rooms.

---
[Contents](../../README.md) · Next: [Chapter 2 — Beyond the straight line](../02_overfitting/README.md)
