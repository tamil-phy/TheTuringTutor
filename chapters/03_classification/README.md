# Chapter 3 — Classification: logistic regression, softmax and cross-entropy

A language model is a classifier. At every step it picks the next token from a fixed vocabulary, just as this chapter's model picks a shopper type from a fixed list. So the two tools we build here, **softmax** to turn scores into probabilities and **cross-entropy** to score those probabilities, are exactly what GPT uses in its last layer and its loss.

Code in this folder: [`classification.py`](classification.py) (NumPy only), and the notebooks [`supervised_vs_unsupervised.ipynb`](supervised_vs_unsupervised.ipynb) and [`customer_profiles.ipynb`](customer_profiles.ipynb).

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

Everything so far is **supervised**: every training example comes with its label. [`supervised_vs_unsupervised.ipynb`](supervised_vs_unsupervised.ipynb) contrasts this with **unsupervised** learning, where k-means is given the same shoppers *without* labels and finds three groups on its own. It can discover structure, but it cannot name the groups; a human has to look at them and decide what they mean.

Language model training sits in between, and it is the trick that makes LLMs possible. It needs no human labels, yet it is trained exactly like a supervised classifier, because the label is already in the text: it is the next word.

## 3.8 Language models are classifiers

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

---
Previous: [Chapter 2](../02_overfitting/README.md) · [Contents](../../README.md) · Next: [Chapter 4 — Gradients by hand and by machine](../04_autograd/README.md)
