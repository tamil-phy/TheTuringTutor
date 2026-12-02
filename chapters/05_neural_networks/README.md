# Chapter 5 — Neural networks: teaching a network to add

Addition is a strange first task for a neural network, and that is the point: we already know the right answer, so every failure is visible. In this chapter we write a full network with matrix backpropagation, then debug the notebook's "broken" network properly. The cause turns out to be simpler than the notebook's list of four suspects: the network was only updated 40 times.

Code in this folder: [`neural_network.py`](neural_network.py) (NumPy only) and the notebook [`add_nn.ipynb`](add_nn.ipynb) (TensorFlow/Keras).

## 5.1 One neuron already knows how to add

The task: given two numbers a and b from 0 to 99, output a + b. A single linear neuron, ŷ = w₁a + w₂b + c, can do this exactly with w₁ = w₂ = 1 and c = 0. Does gradient descent find that?

```
step   0: loss 1.166512, w1 = 0.126, w2 = -0.132, c = 0.000
step  10: loss 0.023551, w1 = 0.679, w2 = 0.574, c = 0.392
step 100: loss 0.000001, w1 = 0.997, w2 = 0.997, c = 0.003
step 300: loss 0.000000, w1 = 1.000, w2 = 1.000, c = 0.000
```

Yes. This is Chapter 1's linear regression with two inputs, and it has discovered addition. The first cell of the notebook does the same with Keras (`Dense(1)`) and predicts 5 + 4 = 9.00.

The notebook's second cell writes that training loop out by hand, on unscaled numbers from 0 to 9, with Adam at a learning rate of 0.1 for 20 full-batch steps, printing the weights at every step. Its saved run is worth reading closely:

```
Epoch 01 | Loss: 31.93 | Weights: [w1: 0.124, w2: 0.971] | Bias: 0.100
Epoch 07 | Loss: 3.13  | Weights: [w1: 0.659, w2: 1.445] | Bias: 0.609
Epoch 11 | Loss: 6.03  | Weights: [w1: 0.842, w2: 1.448] | Bias: 0.706
Epoch 20 | Loss: 0.26  | Weights: [w1: 0.828, w2: 0.993] | Bias: 0.443
Input: 7 + 5 | Final Prediction: 11.21
```

Two things to notice. The loss goes *up* between steps 7 and 11 before falling again: Adam carries momentum (Section 5.4), and with a large learning rate it overshoots and swings back, a gentler cousin of Chapter 1's divergence. And after 20 steps the weights are still well off (w₁ = 0.83 and a bias of 0.44 instead of 1 and 0), so 7 + 5 comes out as 11.21. Nothing is wrong with the model; it simply has not had enough updates. Keep that in mind for Section 5.5.

We **scale** the inputs and outputs by dividing by 100, so the numbers are between 0 and 2. As in Chapter 3, unscaled inputs make one learning rate too big for some weights and too small for others.

## 5.2 From single numbers to matrices

Chapter 4's engine handled one number at a time, so even the 33-parameter XOR network created hundreds of `Value` objects. Real frameworks work on whole arrays at once. A **layer** takes a batch of inputs X (one row per example) and computes:

$$H = \text{ReLU}(X W + b)$$

- W is a matrix with one column per neuron in the layer, so all neurons are computed in one matrix multiplication.
- **ReLU** (rectified linear unit) is max(0, z). It is the simplest non-linearity that works well, and it is what the notebook uses.
- The last layer has no ReLU, so the network can output any number.

Stack layers and you have a **multi-layer perceptron (MLP)**. The notebook's networks are 2-16-8-1 and 2-32-16-1: two inputs, two hidden layers, one output.

## 5.3 Backpropagation with matrices

The backward pass uses Chapter 4's rules, rewritten for matrices. If G is the gradient arriving at a layer's output:

| Forward | Backward |
|---|---|
| Z = X W + b | dW = Xᵀ G, db = sum of G over the batch, dX = G Wᵀ |
| H = ReLU(Z) | dZ = G where Z > 0, and 0 elsewhere |

The first row is the multiplication rule from Chapter 4 ("each input gets the other input times the incoming gradient"), arranged so that the shapes line up. The second row says a ReLU lets the gradient through only where it was switched on.

The whole backward pass in [`neural_network.py`](neural_network.py) is a short loop over the layers from last to first:

```python
for i in reversed(range(len(self.W))):
    if i < len(self.W) - 1:
        g = g * (self.acts[i + 1] > 0)    # ReLU
    dW[i] = self.acts[i].T @ g
    db[i] = g.sum(axis=0, keepdims=True)
    g = g @ self.W[i].T                    # pass to the previous layer
```

As in Chapter 4, we check it against numerical gradients before trusting it. For the 2-16-8-1 network (193 parameters) the largest difference is **5.9 × 10⁻¹¹**, which is rounding error.

## 5.4 Two details that matter: initialization and the optimizer

**Initialization.** Weights start random, not zero. If all weights were equal, every neuron in a layer would compute the same thing and get the same gradient forever. The scale matters too: we use **He initialization**, random values with standard deviation √(2 / number of inputs), which keeps signals from shrinking or exploding as they pass through ReLU layers.

**Mini-batches and epochs.** Instead of computing the gradient on all 2,000 examples (a **full batch**), we can use a random **mini-batch** of, say, 32. Each step is cheaper and noisier, and we take many more of them. One **epoch** is one pass through the whole training set: with batches of 32 that is 62 updates, not 1.

**Adam.** The notebook trains with Adam rather than plain gradient descent. Adam keeps a running average of each parameter's gradient (momentum, so it keeps rolling in a consistent direction) and of its square (so each parameter gets its own step size). It is the default optimizer for almost every model in this book, including the GPT in Chapter 17. Our NumPy version is 15 lines.

## 5.5 Debugging a network that will not learn

The notebook's third cell trains a 2-16-8-1 network that gives badly wrong answers, then a fixed version that works. It lists four suspected causes: too few epochs, full-batch training, no validation, and a learning rate that is too high. The fixed version then changes **five things at once**: epochs 40 → 200, full batch → batches of 32, learning rate 0.01 → 0.001, a bigger network, and shuffling.

Chapter 2 warned about exactly this: when everything changes at once, you cannot tell which change mattered. So we rebuilt both runs in NumPy and then changed **one thing at a time** from the broken setup:

| Run | Updates | Validation MSE | Worst error on 10+20, 50+50, 7+2 |
|---|---|---|---|
| Broken: [16,8], full batch, lr 0.01, 40 epochs | 40 | 0.013557 | 22.32 |
| Fixed: [32,16], batch 32, lr 0.001, 200 epochs | 12,400 | 0.000001 | 0.49 |
| Broken + only more full-batch steps (12,400) | 12,400 | 0.000010 | 0.30 |
| Broken + only mini-batches of 32 | 2,480 | 0.000000 | 0.35 |
| Broken + only learning rate 0.001 | 40 | 0.323729 | 49.74 |
| Broken + only a bigger network | 40 | 0.004060 | 7.81 |

The pattern is clear:

- **The real problem is the number of updates.** With full-batch training, 40 epochs means only 40 steps of gradient descent. Give the same full-batch network 12,400 steps and it works; full-batch training was never the problem.
- **Mini-batches help because they give more updates for the same data:** 62 per epoch instead of 1.
- **Lowering the learning rate made it worse.** With only 40 steps, smaller steps get even less far. The learning rate was not too high.
- A bigger network helps a little, but does not fix it.
- Validation does not change training at all. It is how you *notice* a problem, not a cure for one.

The general lesson: when a network will not learn, first count how many updates it actually got, then change one thing at a time.

## 5.6 Outside the training range

Every training example used numbers from 0 to 99. What happens beyond that?

| Question | True | One neuron | 2-32-16-1 network |
|---|---|---|---|
| 150 + 150 | 300 | 300.00 | 300.03 |
| 300 + 400 | 700 | 700.00 | 610.82 |
| 1000 + 2000 | 3000 | 3000.00 | 2167.09 |

The single neuron is perfect everywhere, because its structure *is* addition. The bigger network learned a good approximation inside the range it saw, and drifts further off the further it goes outside it. Neural networks are good at **interpolating** between examples they have seen and unreliable at **extrapolating** past them.

This is why architecture matters. A model whose structure matches the problem (here, a straight line) needs less data and generalizes further. Much of the rest of the book is about finding the right structure for language: recurrence in Part III, attention in Part IV.

## 5.7 The same network in Keras and PyTorch

The notebook writes the training loop by hand with TensorFlow's `GradientTape`, which plays the same role as our `backward()`:

```python
with tf.GradientTape() as tape:
    predictions = model(x_batch, training=True)
    loss = loss_fn(y_batch, predictions)
gradients = tape.gradient(loss, model.trainable_variables)
optimizer.apply_gradients(zip(gradients, model.trainable_variables))
```

From Chapter 10 on, the book uses PyTorch. The same loop there is:

```python
import torch, torch.nn as nn
model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for x_batch, y_batch in batches:
    loss = nn.functional.mse_loss(model(x_batch), y_batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

Zero the gradients, `backward()`, update: the three steps from Chapter 4, in every framework.

## Key ideas

- A **layer** is a matrix multiplication plus a bias, followed by a non-linearity such as **ReLU**.
- Backprop for a layer: dW = Xᵀ G, dX = G Wᵀ; ReLU passes gradient only where it was active.
- Initialize weights randomly, at a scale that suits the activation (**He** for ReLU).
- **Mini-batches** give many cheap updates per epoch; **Adam** adapts the step size per parameter.
- When training fails, count the updates first, then change one thing at a time.
- Networks interpolate well and extrapolate poorly; the right structure generalizes further.

## Exercises

1. In Part A, set the learning rate to 1.1. What happens, and why does it match what you saw in Chapter 1?
2. Initialize every weight of the MLP to 0.5 instead of random values. Train it. Look at the first hidden layer's weights afterwards: what do you notice?
3. Find the smallest number of full-batch updates for which the broken [16,8] network gets every test sum within 1.
4. Train the MLP on numbers 0–999 instead of 0–99. Does it now get 1000 + 2000 right? What about 10,000 + 20,000?
5. Change the task to multiplication (a × b). Can one linear neuron learn it? Can the MLP? Why?
6. Rewrite the `Adam` class as plain gradient descent with momentum (drop the squared-gradient average). Compare the "broken" run with both.

---
Previous: [Chapter 4](../04_autograd/README.md) · [Contents](../../README.md) · Next: [Chapter 6 — Turning text into numbers](../06_text_to_numbers/README.md)
