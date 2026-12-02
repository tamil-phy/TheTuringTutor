# Chapter 1 — Learning from data: linear regression from scratch

Every model in this book, from a straight line to GPT, learns the same way: it has some adjustable numbers, a way to measure how wrong it is, and a rule for changing the numbers to be less wrong. This chapter builds all three for the simplest model there is, a straight line, and finds its best numbers twice: exactly with calculus, then step by step with **gradient descent**. Gradient descent is the real goal. It is the only method that still works when the model has millions of parameters.

Code: [`linear_regression.py`](linear_regression.py) (NumPy) produces every number and figure below.

## 1.1 What it means to learn from data

Suppose a teacher records, for 20 students, how many hours each studied and the score they got:

| Hours | 5.4 | 9.5 | 1.9 | 9.5 | 3.5 | 4.5 | 8.4 | 4.4 | 5.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Score | 65 | 86 | 52 | 92 | 41 | 50 | 80 | 57 | 67 | 40 |

(and ten more students like these). A new student says they will study 6 hours. What score should we expect?

Nobody wrote down a rule connecting hours to score. We have to **learn** the rule from the **examples**. That is the whole setting of machine learning:

- each example has an **input** x (hours) and a **target** y (score);
- we choose a family of possible rules, the **model**;
- we pick the member of that family that best fits the examples;
- we use it to **predict** y for inputs we have never seen.

When the examples come with their targets, as here, it is called **supervised learning**. A language model is trained the same way, with the input "the text so far" and the target "the next word".

## 1.2 The model: a straight line

Plotted, the points rise roughly along a line (Figure 1.1, in Section 1.5), so our family of rules is all straight lines:

$$\hat{y} = w x + b$$

- **w**, the **weight**, is the slope: how many extra points one more hour of study is worth.
- **b**, the **bias**, is the intercept: the score predicted for zero hours.
- **ŷ** ("y-hat") is the model's **prediction**, to keep it apart from the true score y.

w and b are the model's **parameters**. Every choice of (w, b) is a different line, and learning means choosing them well.

## 1.3 How wrong is a line? The loss

To compare lines we need a single number for "how wrong". For each student, the **error** (or **residual**) is the gap between the true and the predicted score, y − ŷ: the grey vertical lines in Figure 1.1. We square each error and average:

$$L(w, b) = \frac{1}{n} \sum_{i=1}^{n} \left(y_i - (w x_i + b)\right)^2$$

This is the **mean squared error (MSE)**, our **loss function**. Why squared?

- Errors above and below the line must not cancel out; squaring makes them all positive.
- Big errors are penalized much more than small ones: one error of 10 costs as much as a hundred errors of 1.
- The square is smooth, so we can take derivatives, which the next two sections need.

The absolute error |y − ŷ| would also work, and is less sensitive to outliers, but it has a sharp corner at zero that makes the calculus messier.

A few guesses on our data:

| w | b | Loss |
|---|---|---|
| 0 | 60 | 271.2 |
| 10 | 10 | 133.4 |
| 5 | 40 | 48.5 |

The first line ignores hours completely and predicts 60 for everyone. The third is much better. But guessing is hopeless for a model with millions of parameters; we need a method.

## 1.4 The loss landscape

Here is the most useful picture in this book. Every possible line is a point (w, b), and each point has a loss. So the loss is a **surface** over the (w, b) plane, and finding the best line means finding the lowest point on that surface. Figure 1.2 shows it as a contour map, like the height lines on a hiking map: each ring is a set of lines with equal loss, and the red star marks the bottom.

![Contour map of the loss over w and b, a long tilted valley, with the path of gradient descent](fig2_loss_landscape.png)

*Figure 1.2. The loss for every (w, b). The orange path is gradient descent (Section 1.6).*

For a line and squared error, the surface is always a smooth bowl with exactly one bottom. Here it is a long, narrow, tilted valley: you can trade a steeper slope for a lower intercept and stay almost equally good. That shape will matter in Section 1.8.

## 1.5 Finding the bottom exactly

At the bottom of a bowl the ground is flat in every direction, so the slope of the loss with respect to w and with respect to b are both zero. Let us compute those slopes, the **partial derivatives**. Write eᵢ = yᵢ − (w xᵢ + b) for each error. By the chain rule (the derivative of e² is 2e times the derivative of e):

$$\frac{\partial L}{\partial b} = -\frac{2}{n} \sum_i e_i, \qquad \frac{\partial L}{\partial w} = -\frac{2}{n} \sum_i x_i \, e_i$$

Setting ∂L/∂b = 0 says the errors sum to zero, Σ(yᵢ − w xᵢ − b) = 0. Divide by n:

$$\bar{y} - w\bar{x} - b = 0 \quad\Longrightarrow\quad b = \bar{y} - w\bar{x}$$

where x̄ and ȳ are the averages. So **the best line always passes through the point of averages (x̄, ȳ)**. Substitute that b into ∂L/∂w = 0 and solve for w:

$$w = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sum_i (x_i - \bar{x})^2}$$

The top measures how hours and score move together; the bottom measures how much hours vary on their own. On our data:

**w = 6.13 points per hour, b = 31.65, loss = 32.59.**

One extra hour of study is worth about six points. The line passes through (4.91 hours, 61.75 points), the averages, as promised. This is the **least-squares** solution, and it is exactly what `sklearn.linear_model.LinearRegression` computes.

![The 20 students as points, the best line through them, and each point's error as a grey vertical segment](fig1_best_line.png)

*Figure 1.1. The best line. The grey segments are the errors whose squares the loss adds up.*

## 1.6 Finding the bottom by walking downhill

The exact formula exists only because a line is so simple. For a neural network there is no formula: setting the derivatives to zero gives equations nobody can solve. What we *can* always do is compute the derivatives at the point where we are standing. That is enough to walk downhill.

The pair of partial derivatives is called the **gradient**. It points in the direction in which the loss rises fastest, so we step the opposite way:

$$w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}$$

η (eta) is the **learning rate**, the size of each step. Repeat until the ground is flat. That is **gradient descent**, and in code it is:

```python
w, b = 0.0, 0.0
for step in range(5000):
    err = (w * x + b) - y                 # prediction minus truth
    dw = 2 * np.mean(err * x)
    db = 2 * np.mean(err)
    w -= lr * dw
    b -= lr * db
```

Starting from w = 0, b = 0 with η = 0.02:

```
step    0: w =  0.0000, b =   0.0000, loss = 4081.2500
step    1: w = 13.6648, b =   2.4700, loss =  449.4252
step    2: w = 10.2412, b =   2.1574, loss =  225.1345
step   10: w = 10.6126, b =   4.1045, loss =  189.1583
step  100: w =  8.2977, b =  18.3308, loss =   69.1932
step 1000: w =  6.1324, b =  31.6383, loss =   32.5946
step 5000: w =  6.1308, b =  31.6476, loss =   32.5946
```

It reaches the exact answer of Section 1.5 without ever seeing the formula. Follow the orange path in Figure 1.2 and you can see how. The first step jumps far along w, because the slope in the w direction is steep. Then the path drops into the valley floor and crawls along it towards the star: along the floor the ground is nearly flat, so the steps there are small. Most of the 1,000 steps are spent on that crawl.

This is exactly how GPT is trained. The only differences are that it has billions of parameters instead of two, and that the gradients are computed automatically (Chapter 4).

## 1.7 The learning rate

How big should the steps be? Running the same descent with four learning rates:

| Learning rate | Result |
|---|---|
| 0.001 | still 35.9 after 5,000 steps (the minimum is 32.6) |
| 0.01 | within 1% of the minimum after 787 steps |
| 0.03 | within 1% of the minimum after 262 steps |
| 0.04 | diverges: the loss passes a million by step 7 |

![Loss against step for learning rates 0.001, 0.01 and 0.03](fig3_learning_rates.png)

*Figure 1.3. Bigger steps reach the bottom sooner, up to a limit.*

Bigger steps get there faster, until they are too big. Past a limit (here about 0.032), each step jumps across the valley and lands higher up the other side than where it started; the next jump is bigger still, and the loss explodes. This is **divergence**. The limit depends on how steep the bowl's walls are: the steeper the wall, the smaller the step it can take. Choosing the learning rate is the first **hyperparameter** you will tune, and it remains the most important one when training large models.

## 1.8 More than one input

Real predictions use several inputs. Suppose the teacher also records each student's attendance, as a percentage. The model becomes:

$$\hat{y} = w_1 x_1 + w_2 x_2 + b$$

With many inputs it is cleaner in vector form. Put each student's inputs in a row of a matrix X (20 rows, 2 columns) and the weights in a vector **w**. Then all 20 predictions are one matrix product, and the gradient for every weight at once is one more:

$$\hat{\mathbf{y}} = X\mathbf{w} + b, \qquad \nabla_{\mathbf{w}} L = \frac{2}{n} X^\top (\hat{\mathbf{y}} - \mathbf{y})$$

```python
err = X @ w + b - y
w -= lr * 2 * X.T @ err / n
b -= lr * 2 * err.mean()
```

This is the same code as before; only the shapes changed. Every neural network layer in this book is this `X @ w + b`.

The exact answer on our data is w_hours = 5.17, w_attendance = 0.31, b = 11.77, loss 9.45. Each extra hour is worth about 5 points and each extra percentage point of attendance about 0.3. Adding attendance has cut the loss from 32.6 to 9.5.

Now try gradient descent on it, and something goes wrong:

| Inputs | Learning rate | Loss after 1,000 steps | Within 1% of the minimum |
|---|---|---|---|
| Raw: hours 0–10, attendance 40–100 | 0.0001 | 21.405 | not after 20,000 steps |
| Standardized | 0.1 | 9.451 | after 27 steps |

With raw inputs, attendance values (around 80) are more than ten times larger than hours (around 5). The bowl becomes extremely steep in the attendance direction and almost flat in the hours direction. The learning rate has to be tiny (anything above about 0.00016 diverges) to survive the steep direction, and then progress in the flat direction takes forever. The fix is to **standardize** each input: subtract its average and divide by its standard deviation, so every feature is centred on 0 with spread 1. The bowl becomes round, a large learning rate is safe, and the same problem takes 27 steps instead of more than 20,000. Scaling inputs, and later keeping the numbers inside a network at a sensible scale, comes up again and again in this book.

## 1.9 How good is the fit, and what can it predict?

The loss of 32.6 is hard to read on its own. A common summary is **R²**, the share of the variation in y that the model explains:

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$

R² = 1 means a perfect fit; R² = 0 means no better than predicting the average score for everyone. Our one-input line has **R² = 0.878**: hours studied explain most, not all, of the differences in score.

Now the predictions. For the new student who will study 6 hours, the line predicts **68.4**. For 12 hours it predicts 105.2, and for 20 hours 154.3, on an exam marked out of 100. The line has no idea that scores stop at 100, because no student in the data studied more than 9.5 hours. A model is only trustworthy near the data it learned from; going beyond it is **extrapolation**, and it fails quietly. Chapter 2 shows what happens with curves that are free to bend.

## Key ideas

- Learning from data means choosing a **model** (a family of rules), measuring its error with a **loss**, and adjusting its **parameters** to reduce the loss.
- **Mean squared error** averages the squared residuals; it is smooth and punishes big errors.
- The loss is a surface over the parameters; the best model is its lowest point.
- For a line, setting the derivatives to zero gives the exact **least-squares** answer, and the best line passes through the averages.
- **Gradient descent** walks downhill using only the gradient; it works for any model whose gradient we can compute.
- The **learning rate** trades speed against stability; too large and training **diverges**.
- With several inputs, everything is matrix products; **standardize** inputs of different sizes.
- Predictions far outside the training data (**extrapolation**) are unreliable.

## Exercises

1. Without the formula: for the guess w = 5, b = 40, is ∂L/∂b positive or negative? Which way should b move? Check with the code.
2. Show that the best line passes through (x̄, ȳ) using only ∂L/∂b = 0.
3. Change the loss to mean absolute error. Write its gradient (use the sign of each error). Run gradient descent with it. Do you get the same line?
4. Add one student who studied 10 hours and scored 20. How far do w and b move? Why does squaring make the line chase this outlier?
5. Find the largest learning rate that still converges for the one-input problem by trying values between 0.03 and 0.04. Compare with the limit the script prints.
6. Fit the two-input model with raw features and learning rate 0.0002. What happens, and why?
7. Explain why R² can never be above 1 on the data the line was fitted to, and what a negative R² on new data would mean.

## Try it

The notebook [`hands_on_linear_regression.ipynb`](hands_on_linear_regression.ipynb) lets you guess w and b yourself and see your line drawn, compares the formula with scikit-learn, and fits a second dataset. The lecture series covers this chapter with live coding.

---
[Contents](../../README.md) · Next: [Chapter 2 — Beyond the straight line](../02_overfitting/README.md)
