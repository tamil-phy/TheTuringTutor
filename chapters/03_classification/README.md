# Chapter 3 — Classification: logistic regression, softmax and cross-entropy

A language model is a classifier. At every step it picks the next token from a fixed vocabulary, just as this chapter's model picks a shopper type from a fixed list. So the two tools we build here, **softmax** to turn scores into probabilities and **cross-entropy** to score those probabilities, are exactly what GPT uses in its last layer and its loss.

Code in this folder: [`classification.py`](classification.py) builds logistic regression and softmax from scratch (NumPy only). The notebooks [`supervised_vs_unsupervised.ipynb`](supervised_vs_unsupervised.ipynb) and [`customer_profiles.ipynb`](customer_profiles.ipynb) use scikit-learn on toy and real customer data; Sections 3.7 and 3.8 walk through them.

## 3.1 From numbers to categories

Chapters 1 and 2 predicted a number. Now we predict a **category**: is this supermarket customer an occasional shopper or a regular? Each customer has two features, visits per month and average spend.

We cannot use the line from Chapter 1 directly. Its output can be any number, like −3 or 7.2, and none of those is a category. What we want instead is a **probability**: "this customer is a regular with probability 0.83."

## 3.2 Squashing a line into a probability: logistic regression

Keep the linear part and pass its output through the **sigmoid** function:

$$z = w_1 x_1 + w_2 x_2 + b, \qquad p = \sigma(z) = \frac{1}{1 + e^{-z}}$$

The sigmoid takes any number and squeezes it into (0, 1). Very negative z gives p near 0; very positive z gives p near 1; z = 0 gives exactly 0.5. We predict "regular" when p > 0.5, which is the same as z > 0. So the **decision boundary**, where the model is undecided, is the line w₁x₁ + w₂x₂ + b = 0.

This is **logistic regression**. Despite the name it is a classifier.

## 3.3 Scoring probabilities: cross-entropy

For one customer with true label y (1 for regular, 0 for occasional) and predicted probability p, the **binary cross-entropy** loss is:

$$L = -\left[ y \log p + (1 - y) \log (1 - p) \right]$$

When y = 1 only the first term is left, −log p: the loss is small when p is close to 1. When y = 0 only −log(1 − p) is left. In words: **cross-entropy is the negative log of the probability the model gave to the right answer.**

Why not keep squared error from Chapter 1? Look at what each one charges a model that is confidently wrong (the true class is 1 and the model says p):

| p | Squared error | Cross-entropy |
|---|---|---|
| 0.9 | 0.010 | 0.105 |
| 0.5 | 0.250 | 0.693 |
| 0.1 | 0.810 | 2.303 |
| 0.01 | 0.980 | 4.605 |
| 0.001 | 0.998 | 6.908 |

Squared error tops out at 1, so being 99.9% sure of the wrong answer costs barely more than being 90% sure. Cross-entropy keeps climbing toward infinity. It punishes confident mistakes hardest, which is what we want from a model that will be asked for probabilities.

## 3.4 Training: the same gradient descent

The gradient of cross-entropy through a sigmoid comes out remarkably simple. For each example:

$$\frac{\partial L}{\partial z} = p - y$$

prediction minus truth. Then, as in Chapter 1, ∂L/∂w = (p − y)·x and ∂L/∂b = p − y, averaged over the examples:

```python
for step in range(500):
    p = sigmoid(X @ w + b)
    grad = p - y
    w -= lr * X.T @ grad / n
    b -= lr * grad.mean()
```

One preparation step matters: we **standardize** each feature to mean 0 and standard deviation 1. Visits are around 10 and spend is around 80, and with raw values one learning rate would be too big for one feature and too small for the other.

On 160 training shoppers whose two groups overlap a little (40 more are held out for testing):

```
step   0: loss 0.6931, train accuracy 51.9%
step  10: loss 0.5172, train accuracy 90.0%
step 100: loss 0.2685, train accuracy 90.0%
step 500: loss 0.2204, train accuracy 91.9%
test accuracy 95.0%
```

Two things to notice. The starting loss, 0.6931, is ln 2: with all weights at zero the model says 0.5 for everyone, the loss of knowing nothing about two classes. And accuracy barely moves after step 10 while the loss keeps falling. The model is still becoming *more confident* on points it already gets right, which accuracy cannot see but cross-entropy can. (Test accuracy beats training accuracy here only because the test set has just 40 shoppers; on a small set a couple of points swing it by 5%.)

## 3.5 More than two classes: softmax

Now three shopper types: occasional, regular and big spender. The model gives each class its own linear score, called a **logit**: z₁, z₂, z₃. The **softmax** function turns the logits into probabilities that are positive and sum to 1:

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

Exponentiating makes every score positive and makes bigger scores dominate; dividing by the total makes them sum to 1. With two classes, softmax reduces to the sigmoid.

The loss is the same idea as before, the negative log probability of the true class:

$$L = -\log p_{\text{true class}}$$

And the gradient is again prediction minus truth, where the truth is a **one-hot** vector such as [0, 1, 0] for "regular":

$$\frac{\partial L}{\partial z} = p - \text{onehot}(y)$$

In code, two details matter. We subtract the largest logit before exponentiating, so that e^z never overflows; this leaves the probabilities unchanged. And the gradient line is the same as in the two-class case:

```python
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

P = softmax(X @ W + b)
G = (P - Y_onehot) / n
W -= lr * X.T @ G
b -= lr * G.sum(axis=0)
```

Results on 60 test shoppers:

```
step    0: loss 1.0986, train accuracy 34.2%
step  100: loss 0.0749, train accuracy 98.3%
step 1000: loss 0.0330, train accuracy 98.8%
test accuracy 96.7%
```

The starting loss 1.0986 is ln 3, the loss of a uniform guess over three classes.

## 3.6 Accuracy is not the whole story: the confusion matrix

A single accuracy number hides *which* mistakes the model makes. A **confusion matrix** counts them, with true classes as rows and predictions as columns:

| True \ Predicted | Occasional | Regular | Big spender |
|---|---|---|---|
| Occasional | 18 | 0 | 0 |
| Regular | 1 | 18 | 0 |
| Big spender | 0 | 1 | 22 |

The two errors are between neighbouring groups, as you would expect. Now imagine a dataset where 95% of customers are "standard" and 5% are "high value": a model that always says "standard" scores 95% accuracy and is useless. That is why [`customer_profiles.ipynb`](customer_profiles.ipynb) also reports **precision** (of the customers it flagged, how many were right) and **recall** (of the real high-value customers, how many it found).

## 3.7 Supervised and unsupervised learning

[`supervised_vs_unsupervised.ipynb`](supervised_vs_unsupervised.ipynb) puts the two side by side on 300 made-up supermarket customers in three groups, which it names Bargain Hunters, Premium Shoppers and Frequent/Low Spend. Each customer has the same two features as above, visits per month and average spend.

- **Supervised.** Step 2 trains scikit-learn's `LogisticRegression` (the softmax model of Section 3.5) on 80% of the customers *with* their group labels and tests on the other 20%. It scores 100%: the three groups barely overlap. The next cell classifies a new customer, 25 visits and $80 a month, as group 1 (Premium Shoppers).
- **Unsupervised.** Step 3 gives the same customers to **k-means** *without* labels and asks for 3 groups. K-means places 3 centres, assigns each customer to the nearest one, moves each centre to the middle of its customers, and repeats. It finds the three groups on its own, marked with red crosses in the plot. What it cannot do is name them; a human has to look at each group and decide what it means.
- **The decision boundary.** The last cell trains logistic regression on two overlapping groups and colours the whole plane by the predicted class. The edge between the colours, the "fence", is the straight line w₁x₁ + w₂x₂ + b = 0 from Section 3.2. Dots on the wrong side of the fence are the errors. One caution from Chapter 2: this cell measures accuracy on the same points it trained on, so the number in the title is a training accuracy and flatters the model.

Language model training sits in between, and it is the trick that makes LLMs possible. It needs no human labels, yet it is trained exactly like a supervised classifier, because the label is already in the text: it is the next word.

## 3.8 A real dataset, end to end: supermarket customer profiles

The toy examples hide most of the work. [`customer_profiles.ipynb`](customer_profiles.ipynb) runs the whole process on a real marketing dataset of 2,240 customers and 29 columns, which it downloads from GitHub. The numbers below are from the notebook's saved run.

**1. Look at the data first.** `df.describe()` and `value_counts()` show the ranges. Two things stand out: one customer's income is 666,666 (the median is 51,381.5), and one birth year is 1893. Real data has typos and outliers, and you find them only by looking. `df.isnull().sum()` finds 24 customers with no income.

**2. Fill the gaps.** The missing incomes are filled with the **median**, 51,381.5, not the mean, because the mean is pulled up by that 666,666.

**3. Make the label.** The dataset has no "high-value customer" column, so the notebook defines one: add up spending on wine, fruit, meat, fish, sweets and gold, and call the top 30% of spenders high-value (1) and the rest standard (0). The label comes from spending, and none of the spending columns are used as inputs, which is what keeps the task honest. If total spending were an input, the model could just read the answer.

**4. Turn categories into numbers.** Education is text, so it is mapped to a scale: Basic 0, 2n Cycle 1, Graduation 2, Master 3, PhD 4. This works because the levels have a natural order. For categories without one (marital status, say), a scale would invent an order that is not there; Chapter 6 meets the same problem with words and solves it with one-hot vectors.

**5. Split, then scale.** Five inputs (education level, income, kids at home, teens at home, days since the last purchase) and the label are split 80/20 into 1,792 training and 448 test customers. Then `StandardScaler` is **fitted on the training set only** and applied to both, exactly as in Section 3.4. Fitting it on all the data would leak a little information about the test set into training.

**6. Train and compare two models.**

| Model | Accuracy | F1 (high-value) |
|---|---|---|
| Logistic regression (this chapter) | 0.857 | 0.773 |
| Random forest, 100 trees | 0.871 | 0.809 |

A **random forest** is 100 decision trees, each trained on a random sample of the data, voting together. It is not covered in this book, but it is a strong, standard baseline for tables. The simple logistic regression is only a little behind it.

**7. Read the errors.** The forest's report on the 448 test customers:

| Class | Precision | Recall | Test customers |
|---|---|---|---|
| Standard | 0.91 | 0.89 | 300 |
| High-value | 0.79 | 0.83 | 148 |

Recall 0.83 means it found 83% of the real high-value customers; precision 0.79 means 79% of those it flagged really were. **F1** is the harmonic mean of the two, one number that is high only when both are. Note the baseline: 300 of the 448 test customers are standard, so a model that always says "standard" already scores 67%. Accuracy of 87% is good, but much less impressive than it sounds without that comparison.

**8. Ask what the model uses.**

| Feature | Logistic regression weight | Random forest importance |
|---|---|---|
| Income | +2.29 | 0.64 |
| Recency | +0.08 | 0.15 |
| Kids at home | −1.08 | 0.13 |
| Teens at home | −0.55 | 0.05 |
| Education level | +0.15 | 0.04 |

Both agree that income matters most. Logistic regression's weights also have a sign, and because the inputs were standardized they can be compared: more income pushes towards high-value, and children at home push away from it. The forest's importances have no sign; they only say how much each feature was used. The forest leans on recency more than logistic regression does, which may mean its effect is not a simple straight line: something a tree can capture and a single weight cannot.

**9. Ship it.** The notebook saves the model and the scaler with `joblib` and wraps them in a small **Gradio** web app with sliders for each input. Both must be saved: the app has to scale new inputs exactly as the training data was scaled. The table at the end of the notebook suggests four customers to try in the app (a VIP, a family, an inactive high earner and a borderline case) and what each one tests.

That is the shape of every real machine-learning project, including language models: look at the data, clean it, define the target, encode the inputs, split before fitting anything, compare against a baseline, read the errors, then ship.

## 3.9 Language models are classifiers

Predicting the next token is softmax classification where the classes are the whole vocabulary. Every idea in this chapter carries over unchanged:

- The model's last layer produces one logit per token in the vocabulary.
- Softmax turns those logits into a probability for each possible next token.
- The loss is cross-entropy: −log of the probability given to the token that actually came next.

The "knows nothing" loss is ln V for a vocabulary of V tokens:

| Vocabulary | Example | Loss of a uniform guess |
|---|---|---|
| 3 | this chapter's shoppers | 1.099 |
| 65 | characters in a small English text | 4.174 |
| 50,257 | GPT-2's tokens | 10.825 |

When you train the GPT in Chapter 17, check its first printed loss against ln V. If it starts far above that, something is wrong before training has even begun.

## Key ideas

- **Logistic regression** = a linear score passed through a **sigmoid** to get a probability.
- **Softmax** turns a vector of scores (**logits**) into probabilities that sum to 1.
- **Cross-entropy** is −log(probability of the right answer); it punishes confident mistakes hardest.
- For both, the gradient with respect to the logits is **prediction − truth**.
- A model that knows nothing has loss ln(number of classes).
- Next-token prediction is classification over the vocabulary.

## Exercises

1. Remove the `standardize` call in Part A and train again with the same learning rate. What happens? Find a learning rate that works on raw features. How many steps does it need?
2. Show on paper that softmax over two logits [z, 0] equals σ(z).
3. Move the "regular" and "big spender" centers closer together in Part C. Watch the confusion matrix: which errors grow?
4. Compute the softmax of [1000, 1001, 1002] with and without subtracting the max. What goes wrong without it?
5. Derive ∂L/∂z = p − y for binary cross-entropy with a sigmoid. (Hint: σ′(z) = σ(z)(1 − σ(z)).)
6. In `customer_profiles.ipynb`, add `TotalSpending` to the input features and retrain. What happens to accuracy, and why is that result useless?
7. In the same notebook, fit the `StandardScaler` on all the data before splitting. Does the test accuracy change? Why is it still the wrong order?
8. Try the four scenarios from the notebook's last table in the Gradio app. Does the inactive high earner (income 120k, 90+ days since the last purchase) come out as high-value? What does that tell you about how the model weighs income against recency?

---
Previous: [Chapter 2](../02_overfitting/README.md) · [Contents](../../README.md) · Next: [Chapter 4 — Gradients by hand and by machine](../04_autograd/README.md)
