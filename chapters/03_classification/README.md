# Chapter 3 — Classification: logistic regression, softmax and cross-entropy

Chapters 1 and 2 predicted a number. Many problems instead ask for a **category**: pass or fail, spam or not, which of three grades. A language model also predicts a category at every step: which token comes next, out of a fixed vocabulary. This chapter builds the two tools that every classifier in the book uses, the **softmax** function, which turns scores into probabilities, and the **cross-entropy** loss, which measures how good those probabilities are.

Code: [`classification.py`](classification.py) (NumPy) produces every number and figure below.

## 3.1 Why linear regression is the wrong tool

Suppose we want to predict whether a student passes (y = 1) or fails (y = 0) from two inputs: hours studied and the number of practice tests taken. We have 300 students, 240 for training and 60 for testing.

The simplest idea is to fit the linear regression of Chapter 1 to the 0/1 labels and call a prediction above 0.5 a pass. It runs, but the outputs are not usable as probabilities: on our training data they range from −0.34 to 1.48, and 25% of them fall outside [0, 1]. Squared error also penalizes a confident correct prediction, such as 1.48 for a student who passed, which pulls the line towards points that are already classified correctly.

We want a model whose output always lies between 0 and 1, and a loss suited to probabilities.

## 3.2 Logistic regression

Keep the linear score from Chapter 1 and pass it through the **sigmoid** function:

$$z = w_1 x_1 + w_2 x_2 + b, \qquad p = \sigma(z) = \frac{1}{1 + e^{-z}}$$

![The sigmoid curve rising from 0 to 1, crossing 0.5 at z = 0](fig0_sigmoid.png)

*Figure 3.1. The sigmoid maps any real number into the interval (0, 1).*

p is the model's probability that the student passes. Large positive z gives p close to 1, large negative z gives p close to 0, and z = 0 gives exactly 0.5. This model is called **logistic regression**; despite the name, it is used for classification.

The score z has a direct meaning. Solving the sigmoid for z gives

$$z = \log \frac{p}{1 - p}$$

the logarithm of the **odds** of passing. Each weight says how much one unit of its input changes the log-odds. The score z is often called the **logit**, a name we will use for every model in the book, including GPT.

## 3.3 The loss: cross-entropy

A good probabilistic model gives high probability to what actually happened. For one student, the probability the model assigns to the observed outcome is p if the student passed and 1 − p if they failed. Assuming the students are independent, the probability of the whole training set is the product of these numbers, and the best parameters make that product as large as possible. This is the principle of **maximum likelihood**.

Products of many small numbers are awkward, so we take the logarithm, which turns the product into a sum, and put a minus sign in front so that smaller is better. Averaged over n students, this gives the **binary cross-entropy** loss:

$$L = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log p_i + (1 - y_i) \log (1 - p_i) \right]$$

Only one of the two terms is active for each student. In words: **the loss is the average of −log(probability given to the correct answer)**.

The cost of a single prediction when the true class is 1:

| p | Squared error (1 − p)² | Cross-entropy −log p |
|---|---|---|
| 0.9 | 0.010 | 0.105 |
| 0.5 | 0.250 | 0.693 |
| 0.1 | 0.810 | 2.303 |
| 0.01 | 0.980 | 4.605 |
| 0.001 | 0.998 | 6.908 |

Squared error can never exceed 1, so a prediction that is 99.9% confident and wrong costs almost the same as one that is 90% confident and wrong. Cross-entropy grows without limit as the probability of the correct answer goes to 0, so confident mistakes are penalized most.

## 3.4 Training by gradient descent

To use gradient descent we need ∂L/∂w and ∂L/∂b. Take one example and apply the chain rule through p = σ(z). The derivative of the sigmoid is σ′(z) = σ(z)(1 − σ(z)) = p(1 − p), and

$$\frac{\partial L}{\partial p} = -\frac{y}{p} + \frac{1 - y}{1 - p} = \frac{p - y}{p(1 - p)}$$

Multiplying the two, the p(1 − p) factors cancel:

$$\frac{\partial L}{\partial z} = p - y$$

The gradient with respect to the score is simply **prediction minus truth**. Since z = w·x + b, the gradients for the weights and the bias follow as in Chapter 1:

$$\frac{\partial L}{\partial \mathbf{w}} = \frac{1}{n} \sum_i (p_i - y_i)\, \mathbf{x}_i, \qquad \frac{\partial L}{\partial b} = \frac{1}{n} \sum_i (p_i - y_i)$$

```python
for step in range(2000):
    p = sigmoid(X @ w + b)
    g = p - y
    w -= lr * X.T @ g / n
    b -= lr * g.mean()
```

The inputs are standardized first (Section 1.8). Training on the 240 students with learning rate 0.1:

```
step    0: loss 0.6931, accuracy 48.3%
step   10: loss 0.5083, accuracy 94.6%
step  100: loss 0.2629, accuracy 94.6%
step 2000: loss 0.2174, accuracy 93.8%
test accuracy 93.3%
```

Two points to note.

- The initial loss, 0.6931, equals ln 2. With all weights zero the model predicts p = 0.5 for everyone, and −log 0.5 = ln 2. This is the loss of a model that knows nothing about a two-class problem.
- Accuracy stops improving after about 10 steps, but the loss keeps decreasing. The model is becoming more confident on examples it already classifies correctly. Accuracy only checks which side of 0.5 each prediction falls on; cross-entropy also measures how confident it is. Training uses the loss, not the accuracy, because accuracy changes in jumps and has no useful gradient.

## 3.5 The decision boundary

The model predicts "pass" when p > 0.5, which is the same as z > 0. The **decision boundary** is therefore the set of inputs where

$$w_1 x_1 + w_2 x_2 + b = 0$$

which is a straight line in the plane of the two inputs.

![Students plotted by hours and practice tests, coloured by outcome, with the logistic regression probabilities shaded and the 0.5 line drawn](fig1_decision_boundary.png)

*Figure 3.2. The shading shows the predicted probability of passing; the black line is p = 0.5.*

The probability changes smoothly across the line, so students near it get probabilities near 0.5. The trained weights (2.57 for hours and 2.24 for practice tests, in standardized units) say that both inputs matter by similar amounts. Because the boundary is a straight line, logistic regression cannot separate classes that need a curved boundary. Chapter 4 shows how a hidden layer removes that limitation.

## 3.6 More than two classes: softmax regression

Now suppose we predict one of three grades, C, B or A. The model computes one score per class, z_C, z_B, z_A, each with its own weights. The **softmax** function turns the scores into probabilities that are positive and sum to 1:

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

The exponential makes every score positive and makes larger scores dominate; dividing by the sum normalizes. With two classes, softmax reduces to the sigmoid (Exercise 2).

The loss is again the negative log-probability of the correct class, averaged over the examples:

$$L = -\frac{1}{n} \sum_i \log p_{i, y_i}$$

and the gradient has the same form as before, with the true class written as a **one-hot** vector (for grade B: [0, 1, 0]):

$$\frac{\partial L}{\partial \mathbf{z}} = \mathbf{p} - \text{onehot}(y)$$

```python
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)   # does not change the result, prevents overflow
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

P = softmax(X @ W + b)                     # W has one column per class
G = (P - Y_onehot) / n
W -= lr * X.T @ G
b -= lr * G.sum(axis=0)
```

Subtracting the largest score before exponentiating is necessary in practice: e¹⁰⁰⁰ overflows, but subtracting the same number from every score leaves the probabilities unchanged.

On 240 training students and 60 test students:

```
step    0: loss 1.0986, accuracy 34.2%
step  100: loss 0.3407, accuracy 85.4%
step 2000: loss 0.2998, accuracy 89.6%
test accuracy 85.0%
```

The initial loss 1.0986 = ln 3 is the loss of a uniform guess over three classes. Each pair of classes is separated by a straight boundary, so the plane is divided into three regions with straight edges:

![Three grades of students with the regions assigned to each grade by softmax regression](fig2_softmax_regions.png)

*Figure 3.3. Softmax regression assigns each point to the class with the largest score.*

## 3.7 Evaluating a classifier

Accuracy alone can be misleading. The **confusion matrix** counts each combination of true and predicted class. For the 60 test students:

| True \ Predicted | C | B | A |
|---|---|---|---|
| C | 17 | 1 | 0 |
| B | 0 | 19 | 4 |
| A | 0 | 4 | 15 |

All errors are between neighbouring grades: no C student is predicted A. The matrix shows where the model is confused, which one accuracy number cannot.

The problem is sharper when one class is rare. Suppose 5% of students need extra support (class 1), and we train logistic regression to find them. In a test set of 400 students, 20 need support. A model that always answers "no support needed" is 95.0% accurate and useless. Two measures focus on the rare class:

- **Precision**: of the students the model flags, the fraction who really need support.
- **Recall**: of the students who really need support, the fraction the model flags.

Their harmonic mean, **F1** = 2PR / (P + R), is high only when both are. The model outputs a probability, and the threshold for flagging a student does not have to be 0.5:

| Threshold | Accuracy | Precision | Recall | F1 | Found | False alarms | Missed |
|---|---|---|---|---|---|---|---|
| 0.5 | 96.8% | 0.77 | 0.50 | 0.61 | 10 | 3 | 10 |
| 0.3 | 96.5% | 0.64 | 0.70 | 0.67 | 14 | 8 | 6 |
| 0.1 | 95.0% | 0.50 | 0.85 | 0.63 | 17 | 17 | 3 |

Lowering the threshold finds more of the students who need help (higher recall) at the cost of more false alarms (lower precision), while accuracy hardly changes. Which threshold is right depends on the cost of each kind of error, which is a decision about the application, not about the model.

## 3.8 Language models are classifiers

Predicting the next token is softmax classification with one class per token in the vocabulary. Everything in this chapter carries over:

- the last layer of the model computes one logit per token;
- softmax turns the logits into a probability for every possible next token;
- the loss is cross-entropy: −log of the probability given to the token that actually came next.

A model that knows nothing gives every token the same probability 1/V, so its loss is ln V:

| Classes | Example | ln V |
|---|---|---|
| 2 | pass or fail | 0.693 |
| 3 | three grades | 1.099 |
| 65 | characters in a small English text | 4.174 |
| 50,257 | GPT-2's vocabulary | 10.825 |

This gives a useful check on any language model: before training, its loss should be close to ln V. A much higher initial loss means the initial logits are too large and the model is confidently wrong from the start, which usually points to a problem with initialization.

## Key ideas

- Linear regression is unsuitable for categories: its outputs are not probabilities.
- **Logistic regression** passes a linear score (the **logit**) through the **sigmoid**; the logit is the log-odds.
- **Cross-entropy** is the negative log-likelihood: the average of −log(probability of the correct answer).
- For sigmoid and softmax with cross-entropy, the gradient with respect to the logits is **prediction minus truth**.
- The **decision boundary** of a linear classifier is a straight line (a plane in more dimensions).
- **Softmax** generalizes the sigmoid to many classes; subtract the maximum logit for numerical stability.
- Use the **confusion matrix**, **precision** and **recall**, not accuracy alone, especially when one class is rare; the threshold sets the trade-off.
- A model that knows nothing has loss ln(number of classes); language models are classifiers over the vocabulary.

## Exercises

1. Show that σ′(z) = σ(z)(1 − σ(z)), and use it to derive ∂L/∂z = p − y for binary cross-entropy.
2. Show that softmax over the two scores [z, 0] gives the probabilities [σ(z), 1 − σ(z)].
3. Train logistic regression without standardizing the inputs, with the same learning rate. What happens? Find a learning rate that works.
4. Compute softmax([1000, 1001, 1002]) with and without subtracting the maximum. Explain the difference.
5. Make the two classes in Section 3.1 overlap completely (same centre). What weights does logistic regression learn, and what is its final loss?
6. In the rare-class problem, which threshold maximizes F1? Plot precision and recall against the threshold from 0.05 to 0.95.
7. Place the three grade clusters on a ring so that no straight lines can separate them well. How does softmax regression do? Keep the data for Chapter 4.

## Try it

The notebooks [`supervised_vs_unsupervised.ipynb`](supervised_vs_unsupervised.ipynb) and [`customer_profiles.ipynb`](customer_profiles.ipynb) apply scikit-learn's classifiers to customer data, including a complete project on a real dataset: cleaning, defining the target, scaling, comparison with a random forest, and a small web app.

---
Previous: [Chapter 2](../02_overfitting/README.md) · [Contents](../../README.md) · Next: [Chapter 4 — Gradients by hand and by machine](../04_autograd/README.md)
