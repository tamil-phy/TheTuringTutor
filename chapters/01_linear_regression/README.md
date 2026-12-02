# Chapter 1 — Learning from data: linear regression from scratch

A model "learns" when it adjusts its numbers to make its mistakes smaller. That one sentence is the whole of machine learning, from a straight line to GPT. In this chapter we follow the notebook [`hands_on_linear_regression.ipynb`](hands_on_linear_regression.ipynb) step by step: from Python lists to NumPy, fitting a line by guessing, by a statistics formula and with scikit-learn, and then on a second dataset about butterflies. Then we add the one method the notebook does not have, gradient descent, which is how every later model in this book learns.

Code in this folder: the notebook [`hands_on_linear_regression.ipynb`](hands_on_linear_regression.ipynb), and [`linear_regression.py`](linear_regression.py), which repeats its calculations, adds gradient descent and saves the figures below (NumPy and matplotlib).

## 1.1 Why NumPy, not Python lists

The notebook opens with Python lists. A list can hold anything, even a mix of types:

```python
mixed_list = [1, "hello", 3.14, True, [1, 2, 3]]
```

That flexibility makes lists bad at arithmetic. Adding two lists joins them, subtracting is an error, and multiplying two lists is an error too:

```python
list1, list2 = [1, 2, 3], [4, 5, 6]
list1 + list2        # [1, 2, 3, 4, 5, 6]   joined, not added
list1[0] + list2[0]  # 5                    one element at a time works
list1 - list2        # TypeError
list1 * list2        # TypeError
```

To add element by element you have to loop, here with a list comprehension:

```python
[list1[i] + list2[i] for i in range(len(list1))]   # [5, 7, 9]
[list1[i] - list2[i] for i in range(len(list1))]   # [-3, -3, -3]
```

NumPy arrays hold numbers only, and do arithmetic element by element without a loop:

```python
import numpy as np
np.array([1, 2, 3]) + np.array([4, 5, 6])   # array([5, 7, 9])
np.array([1, 2, 3]) * np.array([4, 5, 6])   # array([ 4, 10, 18])
```

Every model in this book is arrays of numbers multiplied and added together. NumPy here, and PyTorch tensors later, make that one line of code instead of a loop.

## 1.2 Is it a line?

Before fitting anything, look at the shape of the data. The notebook's first example is x = [1, 2, 3, 4] and y = [1, 4, 9, 16]. That is y = x², a curve: no straight line y = mx + c passes through those points. Fitting curves is Chapter 2. Here we take data that does follow a line, roughly:

| x | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| y | 1 | 3 | 2 | 5 | 7 | 8 | 8 | 9 | 10 | 12 |

The notebook plots it with `plt.scatter(x, y)`. The points rise from left to right with some scatter (the red dots in the figure in Section 1.3). So our **model** is a line:

$$\hat{y} = w x + b$$

- `w` (weight) is the slope: how much ŷ rises when x rises by 1.
- `b` (bias) is the intercept: ŷ when x is 0.
- `ŷ` ("y-hat") is the model's **prediction**; `y` is the true value.

`w` and `b` are the model's **parameters**. Learning means finding good values for them. In the notebook the model is a three-line function:

```python
def cal_y(x, w, b):
    y = w * x + b
    return y
```

## 1.3 Guessing, and measuring how wrong a guess is

The notebook asks you to type in a w and a b with `input()`, then draws your line over the data. In the saved run the guess was w = 0.5, b = 0.9: the grey line below. It starts near the first points and then falls further and further below the data.

![A guessed line (grey) and the best line (blue) through the ten points](fig_guess_vs_best.png)

To say how wrong a line is with a single number, take each point's error y − ŷ, square it so that misses above and below both count and big misses count more, and average:

$$L(w, b) = \frac{1}{n} \sum_{i=1}^{n} \left(y_i - (w x_i + b)\right)^2$$

This is the **mean squared error (MSE)**, our **loss function**. Lower is better; zero means every point lies exactly on the line. The notebook's guess and a few others:

| Guess | w | b | Loss |
|---|---|---|---|
| Notebook's run | 0.5 | 0.9 | 15.485 |
| A | 1.0 | 0.0 | 4.800 |
| B | 1.0 | 1.0 | 1.800 |
| C | 1.5 | 0.0 | 1.525 |

Try it yourself in the notebook: each new guess you type gives a new line and a new loss. Guessing works, but it does not scale. GPT-2 small has 124 million parameters; nobody guesses those. We need a method.

## 1.4 The exact answer: the statistics formula

For a straight line, the best w and b can be calculated directly. The loss is a smooth bowl, and at the bottom of a bowl the slope is zero in every direction; setting both slopes to zero and solving gives the **least-squares** formula. The notebook's `estimate_coef` computes it:

```python
def estimate_coef(x, y):
    n = np.size(x)
    m_x, m_y = np.mean(x), np.mean(y)
    SS_xy = np.sum(y * x) - n * m_y * m_x    # how x and y vary together
    SS_xx = np.sum(x * x) - n * m_x * m_x    # how x varies on its own
    w = SS_xy / SS_xx
    b = m_y - w * m_x
    return (w, b)
```

As a formula, with x̄ and ȳ the means:

$$w = \frac{\sum x_i y_i - n\bar{x}\bar{y}}{\sum x_i^2 - n\bar{x}^2} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}, \qquad b = \bar{y} - w \bar{x}$$

The two fractions are the same number written two ways. On our data SS_xy = 96.5 and SS_xx = 82.5, so:

**w = 96.5 / 82.5 = 1.1697, b = 1.2364, loss = 0.5624.**

That is the blue line in the figure. The second line of the formula, b = ȳ − w x̄, says the best line always passes through the point (x̄, ȳ), the centre of the data.

## 1.5 The same line from scikit-learn

The notebook then fits the same data with scikit-learn:

```python
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(x.reshape(-1, 1), y.reshape(-1, 1))
model.coef_       # array([[1.16969697]])
model.intercept_  # array([1.23636364])
```

`reshape(-1, 1)` turns the 10 numbers into a column: 10 rows, 1 column. Scikit-learn always expects inputs as a table with one row per example and one column per feature, even when there is only one feature.

The answer is the statistics formula's, to every printed digit, because `LinearRegression` solves the same least-squares problem. When the notebook plots the manual guess, the scikit-learn line and the formula line together, the last two lie exactly on top of each other. That is worth noticing: a library is not magic; it computes something you can compute yourself.

## 1.6 Rolling downhill: gradient descent

The formula only exists for simple models like a line. Neural networks have no formula, so they need a method that only ever asks "which way is downhill from here?" That method is **gradient descent**, and it is the one thing this chapter adds to the notebook.

Picture the loss as a landscape over every possible (w, b). Start somewhere, say w = 0, b = 0, where the loss is 54.1. Then repeat:

1. Compute the **gradient**: the slope of the loss in the w direction and in the b direction.
2. Take a small step the opposite way, downhill.

The slopes of the MSE are:

$$\frac{\partial L}{\partial w} = -\frac{2}{n} \sum x_i (y_i - \hat{y}_i), \qquad \frac{\partial L}{\partial b} = -\frac{2}{n} \sum (y_i - \hat{y}_i)$$

and the update, with **learning rate** η (eta) setting the step size, is:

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

![Loss against step for gradient descent: a steep drop in the first few steps, then a slow approach to the minimum](fig_gradient_descent.png)

The loss falls from 54 to below 1 in the first few steps (b is still far off), then creeps down to the minimum. Gradient descent never saw the formula; it found the same line, w = 1.1697 and b = 1.2364, by only following the slope. That is exactly how a Transformer learns, with millions of parameters instead of two.

## 1.7 When it goes wrong: the learning rate

Change η from 0.01 to 0.05 and run again:

```
step     0: loss 54.1
step     2: loss 726.9
step     4: loss 9,904.3
step    10: loss 25,129,812.7
```

Each step overshoots the bottom of the bowl and lands higher up the other side, and the overshoot grows. This is **divergence**. Too small a learning rate is safe but slow; too large and training explodes. Choosing it is the first hyperparameter you will tune, and you will meet this failure again when training neural networks in Chapter 5.

## 1.8 Using the model

With w = 1.1697 and b = 1.2364, the prediction for a new point x = 12 is 1.1697 × 12 + 1.2364 ≈ **15.27**. The model has turned ten examples into a rule it can apply to inputs it has never seen. That is the point of learning.

## 1.9 A second dataset: butterflies

The last part of the notebook uses a small table about hunting: the more butterflies, the higher the percentage of successful hunts.

| Butterflies | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| % of hunts | 30 | 45 | 51 | 57 | 60 | 65 | 70 | 71 |

It loads the table with **pandas**, the standard library for tables in Python:

```python
import pandas as pd
df = pd.DataFrame({"No_of_Butterflies": [1, 2, 3, 4, 5, 6, 7, 8],
                   "Percent_of_Hunts": [30, 45, 51, 57, 60, 65, 70, 71]})
X = df[["No_of_Butterflies"]]   # double brackets: a table with one column, shape (8, 1)
y = df["Percent_of_Hunts"]      # single brackets: one column of values, shape (8,)
model = LinearRegression().fit(X, y)
```

The double brackets do the same job as `reshape(-1, 1)` in Section 1.5: inputs are a table, the target is a single column.

The fitted line is ŷ = 5.44 × butterflies + 31.64, and it explains 92.7% of the variation in the data (**R² = 0.927**; R² is 1 minus the MSE divided by the variance of y, so 1 is a perfect fit and 0 is no better than always predicting the average).

But look at the data: the gains shrink, +15 from 1 to 2 butterflies and only +1 from 7 to 8. Hunting success levels off, and a straight line cannot level off. Asked about 10 butterflies, the line predicts **86%**, well above anything in the data. The notebook's final cells try a curve instead with `PolynomialFeatures`. That is where Chapter 2 picks up, including what goes wrong when the curve gets too flexible.

## Key ideas

- Use NumPy arrays for numbers: element-by-element arithmetic without loops.
- A **model** is a function with adjustable **parameters** (here w and b).
- A **loss function** turns "how wrong" into one number (here MSE).
- For a straight line, the least-squares formula gives the best w and b directly; scikit-learn computes the same thing.
- **Gradient descent** reaches the same answer by stepping against the gradient, scaled by the **learning rate**; it works for models that have no formula.
- Too large a learning rate makes training **diverge**.
- Look at the data's shape before you fit: a line cannot follow a curve or a plateau.

## Exercises

1. In the notebook, guess w and b three times, trying to beat the loss of the previous guess. Then compute your loss with the MSE formula. How close can you get to 0.5624?
2. Show that the two fractions for w in Section 1.4 are equal. (Hint: expand Σ(xᵢ − x̄)(yᵢ − ȳ) and use Σxᵢ = n x̄.)
3. Run the script with learning rates 0.001, 0.01, 0.02 and 0.03. How many steps does each need to get the loss below 0.57? Which ones diverge?
4. Add an outlier point (10, 40). How far do w and b move? Why does squaring the error make the line chase outliers?
5. Fit the butterfly data with gradient descent instead of scikit-learn. Do you get w = 5.44 and b = 31.64? Which learning rates work, and how many steps do they need?
6. Fit a line to the notebook's x = [1, 2, 3, 4], y = [1, 4, 9, 16]. What is its loss? Now fit a line to x² instead of x. What happens, and why?

---
[Contents](../../README.md) · Next: [Chapter 2 — Beyond the straight line](../02_overfitting/README.md)
