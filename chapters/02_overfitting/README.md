# Chapter 2 — Beyond the straight line: polynomials, overfitting and generalization

A model is only useful if it does well on data it has not seen. Training error alone cannot tell you that: in this chapter, a degree-9 polynomial gets the lowest training error of all and validation error 5 times worse than a degree-5 one. Learning to spot that gap, and to close it, matters as much for a GPT as for a curve.

Code in this folder: [`overfitting.py`](overfitting.py) and the notebook [`linear_vs_polynomial.ipynb`](linear_vs_polynomial.ipynb) (house prices). The butterfly example is in Chapter 1's [`hands_on_linear_regression.ipynb`](../01_linear_regression/hands_on_linear_regression.ipynb).

## 2.1 When a line is not enough

In the butterfly data from the Chapter 1 notebook, the percentage of successful hunts rises quickly at first and then levels off: 30, 45, 51, 57, 60, 65, 70, 71. A straight line cannot bend to follow that. A curve can:

$$\hat{y} = w_0 + w_1 x + w_2 x^2 + \dots + w_d x^d$$

Here is the trick that makes this easy: a polynomial is still **linear in its parameters**. Build new input columns 1, x, x², …, x^d, and fitting the curve is the same linear regression as Chapter 1, just with more columns. In NumPy, `np.vander(x, d + 1, increasing=True)` builds those columns. Scikit-learn's `PolynomialFeatures` does the same.

The last cells of the Chapter 1 notebook do this for the butterflies. The code cell says `degree=1`, but its printed equation comes from an earlier run with degree 4:

```
y = 1.52 + 38.14x - 11.08x^2 + 1.55x^3 - 0.08x^4
```

That curve follows the eight points almost perfectly (R² = 0.9987, against 0.927 for the line). Now ask it about 10 butterflies: it predicts **42.6%**, lower than with 2 butterflies, where the line said 86%. The curve bends wherever it needs to pass close to the points, and outside them it goes wherever its x⁴ term takes it. A better fit to the training points has given a worse model. The rest of this chapter is about telling those two apart.

Turning raw inputs into more useful ones is called **feature engineering**. Neural networks, from Chapter 5 on, learn their own features instead.

## 2.2 The experiment

To see overfitting clearly we need to know the right answer, so we make the data ourselves:

- A hidden rule, y = sin(2πx), plus random noise with standard deviation 0.2.
- **12 training points** that the model learns from.
- **100 validation points** from the same rule that the model never trains on.

We fit polynomials of degree 0 to 9 to the training points and score each on both sets.

## 2.3 What happens

| Degree | Train MSE | Validation MSE | Largest weight |
|---|---|---|---|
| 0 | 0.344 | 0.602 | 0.4 |
| 1 | 0.211 | 0.409 | 1.1 |
| 2 | 0.209 | 0.421 | 1.5 |
| 3 | 0.036 | 0.066 | 36 |
| 4 | 0.034 | 0.074 | 23 |
| **5** | 0.028 | **0.050** | 270 |
| 6 | 0.024 | 0.125 | 1,251 |
| 7 | 0.018 | 0.797 | 12,169 |
| 8 | 0.018 | 0.861 | 4,110 |
| 9 | 0.015 | 0.252 | 263,201 |

Read the two error columns side by side:

- **Training error only ever falls.** More parameters can always fit the training points at least as well.
- **Validation error falls, bottoms out at degree 5, then jumps.** At degrees 7–8 it is 16–17 times worse than at degree 5.
- **The weights explode.** To pass through every noisy point, the degree-9 curve balances huge positive and negative terms against each other and swings wildly between the points.

A model with too few parameters **underfits**: it is too simple to capture the pattern (degrees 0–2 cannot make the sine wave's bend). A model with too many **overfits**: it fits the noise along with the pattern, and the noise does not repeat in new data. The space between "too simple" and "memorizing" is where good models live.

## 2.4 Why we hold data out

The model is judged on data it did not train on, so we split our data:

| Split | Used for | Typical share |
|---|---|---|
| Training | Fitting the parameters | 80% |
| Validation | Choosing hyperparameters (degree, learning rate, model size) | 10% |
| Test | One final, honest score, used once | 10% |

Why a separate test set? Every time you look at the validation score and change something, a little information about the validation set leaks into your choices. The test set stays untouched until the end. The GPT notebook in Chapter 17 does the same thing with text: the first 90% trains, the last 10% validates, and its training loop prints both losses so you can watch for the gap.

## 2.5 Two cures for overfitting

**More data.** The same degree-9 model trained on 200 points instead of 12 gets validation MSE **0.047**, as good as the best small model. With enough data, the noise averages out and there is nothing to memorize. This is a large part of why language models are trained on so much text.

**Regularization.** If we cannot get more data, we can penalize large weights by adding a term to the loss:

$$L = \text{MSE} + \lambda \sum_j w_j^2$$

This is **L2 regularization** (also called ridge regression). λ (lambda) sets how much we care about small weights versus a close fit. On degree 9:

| λ | Train MSE | Validation MSE | Largest weight |
|---|---|---|---|
| 0 | 0.015 | 0.252 | 263,201 |
| 0.000001 | 0.025 | 0.108 | 111 |
| 0.001 | 0.043 | 0.111 | 9 |
| 0.1 | 0.129 | 0.283 | 1 |

A tiny penalty cuts the validation error by more than half and shrinks the largest weight from 263,201 to 111. Too large a penalty and the model underfits again. In neural networks the same idea is called **weight decay**; it is the "W" in the `AdamW` optimizer the GPT notebook uses.

## 2.6 A fair comparison: the house-price notebook

`linear_vs_polynomial.ipynb` compares a straight line using house **size only** with a degree-2 polynomial using **size, rooms and age**, and the polynomial wins. But two things changed at once: the shape of the model and the number of inputs. Which one mattered?

Look at how the data was generated:

```python
price = 30000 + size * 50 + rooms * 10000 - age * 300 + noise
```

That rule is a straight line in all three inputs. Run the missing middle case:

| Model | Test R² |
|---|---|
| Linear, size only | 0.886 |
| Linear, all three features | **0.958** |
| Degree-2 polynomial, all three | 0.956 |

The linear model with all three features does as well as the polynomial, slightly better even. The win came from the extra features, not the curve. The lesson goes well beyond regression: **change one thing at a time**, or you will credit the wrong idea. You will use this habit in Chapter 16 when we race LSTMs against Transformers.

## Key ideas

- A polynomial is linear regression on engineered features x, x², …, x^d.
- **Underfitting**: too simple to capture the pattern. **Overfitting**: fits the noise and fails on new data.
- Judge models on held-out data: train to fit, validate to choose, test once.
- More data and **regularization** (L2 / weight decay) both reduce overfitting.
- When comparing models, change one thing at a time.

## Exercises

1. Run the script with a different random seed. Does the best degree stay at 5? Why does it move?
2. Change the noise level from 0.2 to 0.05, then to 0.5. How does the best degree change?
3. For degree 9, plot validation MSE against λ on a log scale from 10⁻¹⁰ to 1. Where is the minimum?
4. Fit the butterfly data with degrees 1, 2 and 7. With only 8 points, which would you trust to predict 10 butterflies, and why?
5. Rewrite `fit` to use gradient descent from Chapter 1 instead of `np.linalg.solve`. What goes wrong at degree 9 when x is not scaled? (Hint: how large is x⁹ when x = 0.1, compared with x itself?)

---
Previous: [Chapter 1](../01_linear_regression/README.md) · [Contents](../../README.md) · Next: [Chapter 3 — Classification](../03_classification/README.md)
