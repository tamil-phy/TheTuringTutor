# Chapter 5 — Neural networks: layers, backpropagation and training

The models of Chapters 1–3 are linear: their decision boundaries are straight lines. Chapter 4 showed that adding a hidden layer with a non-linear function removes this limit. This chapter develops that idea into the standard **multi-layer perceptron (MLP)**: layers written as matrix products, backpropagation in matrix form, and the practical choices that decide whether training works, namely initialization, mini-batches and the optimizer. Every network later in the book, including the Transformer, is built from these parts.

Code: [`neural_network.py`](neural_network.py) (NumPy) produces every number and figure below.

## 5.1 A problem no linear model can solve

Consider two classes arranged in rings: class 0 near radius 1, class 1 near radius 2.2, with some noise. We use 800 points for training and 400 for testing. The rule is simple (the distance from the centre decides the class), but no straight line can separate an inner ring from an outer one.

Logistic regression reaches a test accuracy of **51.2%**, the same as always predicting the more common class. The best it can do is to predict a probability near 0.5 everywhere (Figure 5.2, left).

## 5.2 Layers and networks

A **layer** takes a batch of inputs X, one row per example, and computes

$$H = \phi(XW + \mathbf{b})$$

- W is a matrix with one column per **unit** (neuron) of the layer, so a layer of 16 units on 2 inputs has a 2 × 16 weight matrix and 16 biases.
- φ is an **activation function**, applied to each entry separately.
- H has one row per example and one column per unit. It is the input to the next layer.

An **MLP** stacks several layers. Our network for the rings is 2-16-16-1: two inputs, two hidden layers of 16 units, and one output, the logit of class 1, passed through a sigmoid as in Chapter 3. It has 2·16 + 16 + 16·16 + 16 + 16·1 + 1 = **337 parameters**.

## 5.3 Activation functions

Without an activation function, stacking layers gives nothing new: XW₁W₂ is the same as X(W₁W₂), a single linear layer. The non-linearity is what lets each layer bend the representation produced by the one before.

![The sigmoid, tanh and ReLU functions on the same axes](fig0_activations.png)

*Figure 5.1. Three common activation functions.*

| Function | Formula | Range | Derivative |
|---|---|---|---|
| Sigmoid | 1 / (1 + e⁻ᶻ) | (0, 1) | σ(z)(1 − σ(z)), at most 0.25 |
| tanh | (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ) | (−1, 1) | 1 − tanh²(z), at most 1 |
| ReLU | max(0, z) | [0, ∞) | 1 if z > 0, else 0 |

The sigmoid and tanh flatten out for large |z|, where their derivatives are close to 0; in a deep network these small factors multiply in the backward pass and the gradients of early layers shrink. ReLU (**rectified linear unit**) has derivative exactly 1 for every positive input, is cheap to compute, and is the usual default for hidden layers. We use it here. Its weakness is that a unit whose input is negative for every example passes no gradient and stops learning.

## 5.4 Backpropagation in matrix form

Chapter 4 propagated gradients through single numbers. For a layer Z = XW + b we need the same rules for matrices. Let G = ∂L/∂Z be the gradient arriving from above, with the same shape as Z. Then

$$\frac{\partial L}{\partial W} = X^\top G, \qquad \frac{\partial L}{\partial \mathbf{b}} = \sum_{\text{rows}} G, \qquad \frac{\partial L}{\partial X} = G\, W^\top$$

These are the multiplication rule of Chapter 4 (each factor receives the other factor times the incoming gradient), arranged so that the shapes match: X is n × m, W is m × k and G is n × k, so XᵀG is m × k like W. The sum over rows for the bias adds the contributions of the n examples. For the ReLU, H = max(0, Z), the gradient passes through where Z > 0 and is blocked elsewhere:

$$\frac{\partial L}{\partial Z} = \frac{\partial L}{\partial H} \odot \mathbb{1}[Z > 0]$$

where ⊙ is element-wise multiplication. With the sigmoid output and cross-entropy loss, the gradient with respect to the logit is p − y, as in Chapter 3. The backward pass applies these rules from the last layer to the first:

```python
g = (p - y)[:, None] / n                 # gradient at the output logit
for i in reversed(range(len(W))):
    if i < len(W) - 1:
        g = g * (H[i + 1] > 0)           # through the ReLU
    dW[i] = H[i].T @ g
    db[i] = g.sum(axis=0)
    g = g @ W[i].T                       # to the previous layer
```

A gradient check against numerical derivatives (Section 4.5) on 50 examples gives a largest difference of **3.5 × 10⁻¹⁰**, which is rounding error.

## 5.5 Training with mini-batches

Computing the gradient on all 800 training points at every step (**full-batch** gradient descent) is accurate but slow on large datasets. Instead we use a random **mini-batch** of 32 points per step. Each step is cheaper and its gradient is a noisy estimate of the full one, but many more steps can be taken for the same computation. One pass through the whole training set is an **epoch**; with 800 points and batches of 32, an epoch is 25 steps. The training set is shuffled at the start of each epoch.

Training the 2-16-16-1 network with the Adam optimizer (Section 5.7) and learning rate 0.01:

```
epoch  1: training loss 0.6092, test accuracy 49.5%
epoch  5: training loss 0.1437, test accuracy 98.8%
epoch 20: training loss 0.0352, test accuracy 98.2%
epoch 60: training loss 0.0290, test accuracy 98.5%
```

![Decision regions for the rings: logistic regression predicts about 0.5 everywhere, the MLP draws a closed boundary around the inner ring](fig1_rings.png)

*Figure 5.2. Left: logistic regression cannot separate the rings. Right: the MLP's boundary (black) encloses the inner ring.*

The MLP's boundary is a closed polygon. Each ReLU unit is linear on one side of a line and zero on the other, so the network's output is built from flat pieces, and the boundary is made of straight segments. With more units the polygon can follow a curve more closely.

## 5.6 Initialization

Before training, the weights must be given starting values. Two things matter.

**The weights must not all be equal.** If every weight starts at 0, every unit in a layer computes the same output and receives the same gradient, so the units stay identical forever. With ReLU it is worse: all hidden outputs are 0, no gradient reaches the hidden weights, and nothing is learned. After 20 epochs of training from zero weights, the first layer's 16 units are still identical, and the test accuracy is 51.2%, no better than logistic regression. Random initial values **break the symmetry** between units.

**The scale must be right.** Each layer multiplies its input by a weight matrix. If the weights are too small, the signal shrinks at every layer; if too large, it grows. The effect compounds with depth. Passing random inputs through 10 ReLU layers of width 256 and measuring the standard deviation of the activations:

| Initial weights | Layer 1 | Layer 2 | Layer 4 | Layer 6 | Layer 8 | Layer 10 |
|---|---|---|---|---|---|---|
| Standard deviation 0.01 | 0.093 | 0.011 | 0.00013 | 1.7 × 10⁻⁶ | 2 × 10⁻⁸ | 2.5 × 10⁻¹⁰ |
| Standard deviation 0.2 | 1.9 | 4.3 | 21 | 110 | 520 | 2,600 |
| He: standard deviation √(2/256) | 0.82 | 0.85 | 0.79 | 0.82 | 0.76 | 0.74 |

With small weights the signal has disappeared by layer 6; with large weights it has grown by a factor of more than a thousand. The gradients behave the same way in the backward pass (**vanishing** and **exploding gradients**). **He initialization** chooses the standard deviation √(2 / n_in), where n_in is the number of inputs to the layer. A layer of n_in inputs sums n_in terms, which multiplies the variance by n_in, and the ReLU sets about half the outputs to zero, which halves it; the factor 2 / n_in cancels both, so the scale stays roughly constant through the depth of the network. For tanh layers, the similar **Xavier** (or Glorot) initialization uses √(1 / n_in).

## 5.7 Optimizers

Plain gradient descent on mini-batches is called **stochastic gradient descent (SGD)**. Two refinements are widely used.

- **Momentum** keeps a running sum of past gradients and steps in that direction: m ← βm + g, w ← w − ηm, with β usually 0.9. Consistent gradient directions add up, while directions that change sign from step to step cancel. In the long, narrow valley of Figure 1.2, this speeds up progress along the valley floor.
- **Adam** keeps running averages of both the gradient and its square, and divides the first by the square root of the second. Each parameter therefore gets its own step size: parameters with consistently small gradients take relatively larger steps. Adam is the default optimizer for Transformers, in the form AdamW, which adds the weight decay of Section 2.6.

Training loss of the same network on the same mini-batches:

| Optimizer | Learning rate | After 5 epochs | After 30 epochs |
|---|---|---|---|
| SGD | 0.05 | 0.4332 | 0.0492 |
| Momentum (β = 0.9) | 0.005 | 0.4805 | 0.0591 |
| Adam | 0.01 | 0.1437 | 0.0340 |

The momentum learning rate is one tenth of SGD's because with β = 0.9 the running sum is about ten times a single gradient, so the effective step size is the same. On this small problem momentum gives no advantage over SGD, while Adam reaches a low loss much sooner. The advantages of momentum and Adam are larger on deep networks, whose loss surfaces have very different curvature in different directions. Each optimizer has its own best learning rate, so a comparison is only fair if each one's learning rate is tuned (Exercise 5).

## 5.8 The same network in PyTorch

PyTorch provides layers, activation functions, the loss, automatic gradients (Chapter 4) and optimizers:

```python
import torch, torch.nn as nn
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(),
                      nn.Linear(16, 16), nn.ReLU(),
                      nn.Linear(16, 1))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.BCEWithLogitsLoss()          # sigmoid and binary cross-entropy together
for epoch in range(60):
    for xb, yb in batches:
        loss = loss_fn(model(xb).squeeze(1), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

`nn.Linear` initializes its weights with a scale proportional to 1/√n_in, in the spirit of Section 5.6, and the training loop is the reset, backward, update loop of Chapter 4.

## Key ideas

- A **layer** computes φ(XW + b); an **MLP** stacks layers, with an activation function between them.
- Without a non-linear activation, any number of layers is equivalent to one linear layer.
- **ReLU** is the default hidden activation; sigmoid and tanh saturate and their gradients become small.
- Backpropagation for a layer: ∂L/∂W = XᵀG, ∂L/∂b = row-sum of G, ∂L/∂X = GWᵀ; ReLU passes gradient only where its input was positive.
- **Mini-batches** give many cheap, noisy gradient steps; an **epoch** is one pass through the data.
- Initialize randomly to **break symmetry**, with a scale that keeps activations stable through depth (**He** for ReLU).
- **Momentum** and **Adam** improve on plain SGD; Adam is the standard choice for language models.

## Exercises

1. Show that a network with two linear layers and no activation, (XW₁ + b₁)W₂ + b₂, can be written as a single layer XW + b. Give W and b.
2. Train the 2-16-16-1 network with tanh instead of ReLU. Compare the shape of the decision boundary with Figure 5.2.
3. Find the smallest single hidden layer (2-k-1) that reaches 95% test accuracy on the rings. Explain why k = 2 is not enough.
4. Repeat the initialization experiment with tanh layers. Which standard deviation keeps the activations stable: √(1/n_in) or √(2/n_in)?
5. For each optimizer in Section 5.7, try learning rates from 0.001 to 0.5 and report the best loss after 30 epochs. Does the ranking change?
6. Train with batch sizes 1, 32 and 800 for the same number of epochs. Compare the final loss and the time taken. Explain the result in terms of the number of steps and the noise in each step.

## Try it

The notebook [`add_nn.ipynb`](add_nn.ipynb) trains networks to add two numbers in TensorFlow. Its last cell shows a network that fails and a version that works, and lists four suspected causes. Using Section 5.5 and the idea from Chapter 2 of changing one thing at a time, find which change actually fixes it. (Hint: count the gradient steps each version takes.)

---
Previous: [Chapter 4](../04_autograd/README.md) · [Contents](../../README.md) · Next: [Chapter 6 — Turning text into numbers](../06_text_to_numbers/README.md)
