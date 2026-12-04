# Chapter 2 — Beyond the straight line: polynomials, overfitting and generalization

A model is useful only if it predicts well on data it has not seen. This chapter shows that a lower training error does not guarantee that. We fit curves of increasing flexibility to a small dataset, measure their error on new data, and introduce the tools used to choose a model: a held-out validation set, regularization, and cross-validation. The same ideas decide the size and training length of every language model later in the book.

Code: [`overfitting.py`](overfitting.py) (NumPy) produces every number and figure below.

## 2.1 When a straight line is the wrong model

In Chapter 1 the line predicted a score of 105 for 12 hours of study, on an exam marked out of 100. The problem is the model, not the data: real scores rise quickly at first and then level off, and a straight line cannot level off.

To study this we generate data from a known rule, score = 100(1 − e^(−0.3 × hours)), plus random noise with standard deviation 6. We draw 12 students for training and 200 more for validation. Because we know the rule, we can check what each model has really learned. Because of the noise, no model can predict new students with a mean squared error below 6² = 36.

## 2.2 Polynomial regression

A polynomial of degree d can bend d − 1 times:

$$\hat{y} = w_0 + w_1 x + w_2 x^2 + \dots + w_d x^d$$

Although the curve is not straight, the model is still **linear in its parameters**: ŷ is a weighted sum of the inputs 1, x, x², …, x^d. So we can build those powers as new input columns and fit them with exactly the method of Chapter 1, either by the least-squares formula or by gradient descent. Creating new inputs from existing ones in this way is called **feature engineering**.

In code, `np.vander(x, d + 1, increasing=True)` builds the columns. We divide hours by 10 first, so that x lies between 0 and 1. Otherwise 10⁹ and 1 would appear in the same table, which causes the same scaling problem as in Section 1.8 and also makes the least-squares solution numerically inaccurate.

## 2.3 Training error and validation error

Fitting polynomials of degree 0 to 9 to the 12 training points gives:

| Degree | Training MSE | Validation MSE | Largest weight |
|---|---|---|---|
| 0 | 553.0 | 686.5 | 60 |
| 1 | 63.0 | 110.2 | 93 |
| 2 | 13.6 | **61.2** | 210 |
| 3 | 13.6 | 62.6 | 207 |
| 4 | 13.6 | 65.3 | 213 |
| 5 | 13.5 | 155.5 | 2,795 |
| 6 | 7.2 | 12,260.8 | 154,770 |
| 9 | 3.7 | 4,651,752.5 | 53,894,004 |

![Training and validation error against polynomial degree, on a log scale](fig2_train_vs_validation.png)

*Figure 2.1. Training error never increases with the degree; validation error is lowest at degree 2.*

Three observations:

1. **Training error never increases with the degree.** A degree-9 polynomial contains every lower-degree polynomial as a special case (set the extra weights to 0), so it can always fit the training points at least as well.
2. **Validation error is lowest at degree 2 and then rises**, slowly up to degree 4 and then very fast. With 10 parameters and 12 points, the degree-9 curve passes close to every training point, noise included.
3. **The weights grow enormously.** To pass through noisy points, the high-degree curve adds and subtracts very large terms that nearly cancel at the training points and do not cancel between them.

Figure 2.2 shows three of the fits.

![Three fits to the same 12 points: a straight line, a degree-2 curve and a degree-9 curve](fig1_three_fits.png)

*Figure 2.2. Degree 1 is too rigid, degree 2 follows the trend, degree 9 follows the noise.*

Note also that the training error at degree 2 (13.6) is already below the noise level (36). With only 12 points, even a simple curve fits part of the noise. A training error far below the known noise level is a warning sign.

## 2.4 Underfitting, overfitting and generalization

The two failures have names.

- **Underfitting**: the model family is too restricted to represent the pattern. Degree 0 and 1 cannot bend, so both training and validation errors are high.
- **Overfitting**: the model is flexible enough to fit the noise in the particular training sample. Training error is low, validation error is high.

The ability to perform well on new data from the same source is called **generalization**, and the gap between validation error and training error measures how badly a model generalizes.

A useful way to think about the trade-off: a rigid model makes the same systematic mistake whatever sample it is trained on (high **bias**), while a flexible model changes a lot from one training sample to another (high **variance**). The best choice depends on how much data there is. Section 2.6 shows that with enough data, the degree-9 model is no longer a problem.

## 2.5 Extrapolation

All 12 training students studied between 0.9 and 8 hours. Predictions for 12 hours, where the true rule gives 97.3:

| Model | Prediction for 12 hours |
|---|---|
| Degree 1 | 136.0 |
| Degree 2 | 56.3 |
| Degree 9 | 476,878.7 |

Even the best model on the validation set fails here: a degree-2 polynomial is a parabola, and after its peak it must come down. No polynomial levels off, so no polynomial can match this rule far outside the data. Good validation error inside the range of the data says nothing about behaviour outside it. The choice of model family carries assumptions, and they matter most where there is no data to correct them.

## 2.6 Remedies for overfitting

### More data

The degree-9 model with more training points:

| Training points | Training MSE | Validation MSE |
|---|---|---|
| 12 | 3.7 | 4,651,752.5 |
| 30 | 25.7 | 47.0 |
| 100 | 30.5 | 39.4 |
| 1,000 | 37.5 | 36.8 |

With 1,000 points, both errors are close to the noise level of 36. With many more points than parameters, the noise in individual points averages out and there is nothing left to memorize. This is one reason language models are trained on very large amounts of text.

### Regularization

When more data is not available, we can discourage large weights by adding a penalty to the loss:

$$L = \text{MSE} + \lambda \sum_{j \ge 1} w_j^2$$

This is **L2 regularization**, also called **ridge regression** (the constant term w₀ is usually not penalized). The strength λ (lambda) is a hyperparameter. For the degree-9 model on the 12 points:

| λ | Training MSE | Validation MSE | Largest weight |
|---|---|---|---|
| 0 | 3.7 | 4,651,752.5 | 53,894,004 |
| 0.0001 | 13.4 | 109.8 | 192 |
| 0.01 | 18.0 | 197.2 | 120 |
| 1 | 191.6 | 197.1 | 44 |
| 100 | 539.0 | 661.9 | 60 |

A small penalty reduces the validation error from millions to about 110, because the curve can no longer use huge cancelling weights. A large penalty forces the weights towards zero and the model underfits. The penalty works like a reduction in flexibility that can be adjusted continuously rather than in whole degrees. In neural networks, the same penalty is called **weight decay**; it is the "W" in the AdamW optimizer used to train GPT models in Chapter 17.

### Choosing by validation

The most direct remedy is to choose the degree (or λ, or any other hyperparameter) by its validation error rather than its training error. The data should be split three ways:

| Set | Used for |
|---|---|
| Training | fitting the parameters |
| Validation | choosing hyperparameters such as the degree, λ or the learning rate |
| Test | one final measurement, made once, after all choices are fixed |

The test set must be kept separate because the validation set is used to make choices: after many comparisons, the selected model's validation error is slightly optimistic. Only a set that played no part in any decision gives an unbiased estimate.

## 2.7 Cross-validation

With only 12 points, holding out a separate validation set wastes data. **k-fold cross-validation** reuses the training data instead. Split it into k parts (folds); for each fold, fit on the other k − 1 folds and measure the error on the held-out fold; average the k errors. Every point is used for validation exactly once.

4-fold cross-validation using only the 12 training points:

| Degree | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Cross-validated MSE | 654.9 | 177.0 | **34.0** | 185.3 | 189.0 | 12,926.2 | 1,051.1 |

It selects degree 2, the same choice as the 200-point validation set, without using any extra data. The estimates are noisy, since each fit uses only 9 points, but the ranking is what matters. For large models, training k times is too expensive, so a single validation set is used instead, as in Chapter 17.

## Key ideas

- A polynomial is linear in its parameters, so it is fitted by the same least-squares method as a line.
- Training error never increases as a model becomes more flexible; it cannot be used to choose the model.
- **Underfitting**: too rigid, high training and validation error. **Overfitting**: low training error, high validation error.
- **Generalization** is measured on data not used for training.
- Remedies: more data, **L2 regularization** (weight decay), and choosing hyperparameters by validation or **cross-validation**.
- Keep a **test set** that is used only once, at the end.
- No amount of validation inside the data range protects against **extrapolation**.

## Exercises

1. Show that the training error of the best degree-(d + 1) polynomial is never larger than that of the best degree-d polynomial.
2. Increase the noise standard deviation from 6 to 15. Which degree has the lowest validation error now? Explain why.
3. Plot the validation error against λ on a log scale from 10⁻⁸ to 10² for degree 9. Where is the minimum, and how does it compare with degree 2 without regularization?
4. Repeat the 4-fold cross-validation with a different random split of the folds. Does it still choose degree 2? What does this say about cross-validation with very little data?
5. Fit the degree-9 polynomial without dividing hours by 10. Compare the weights and the validation error with the scaled version, and explain the difference.
6. Instead of a polynomial, fit the model ŷ = a(1 − e^(−bx)) to the 12 points by gradient descent on a and b. Predict the score for 12 hours. Why does this model extrapolate well when the polynomials do not?

## Try it

The notebook [`linear_vs_polynomial.ipynb`](linear_vs_polynomial.ipynb) fits linear and polynomial models with scikit-learn on a house-price dataset with three inputs. When comparing its two models, check how many things change between them at once.

---
Previous: [Chapter 1](../01_linear_regression/README.md) · [Contents](../../README.md) · Next: [Chapter 3 — Classification](../03_classification/README.md)
