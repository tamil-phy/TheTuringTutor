# Chapter 7 — Unigram and bigram models

The simplest language models just count. A **unigram** model counts how often each word appears; a **bigram** model counts which word follows which. They are easy to build and easy to break, and their failures explain every design choice that follows. At the end of the chapter we rebuild the bigram as a one-layer neural network, which is exactly the first model in the Tamil GPT notebook.

Code in this folder: [`counting_models.py`](counting_models.py) (NumPy), and the two interactive scripts [`unigram.py`](unigram.py) and [`bigram.py`](bigram.py), which ask you for your own sentence and context.

All examples use the same 19-word text that runs through the repo's scripts:

```
i like to eat apples and i like to eat bananas but i do not like to eat grapes
```

## 7.1 What a language model is

A language model assigns a probability to the next token given the ones before it:

$$P(w_t \mid w_1, w_2, \dots, w_{t-1})$$

Everything from here to GPT is a different way of estimating that one quantity. The models differ only in how much of the history they use and how they turn it into a probability.

## 7.2 Unigram: no memory at all

The unigram model ignores the history completely. The probability of a word is just its share of the text:

$$P(w) = \frac{\text{count}(w)}{N}$$

```
P(i) = P(like) = P(to) = P(eat) = 3/19 = 0.158
P(apples) = P(and) = ... = P(grapes) = 1/19 = 0.053
```

Asked for the most likely next word, it always says "i" (the four most frequent words tie, and the first one wins), whatever came before. [`unigram.py`](unigram.py) makes this point interactively: it asks you for a context and then ignores it.

Instead of always taking the most likely word (**greedy** decoding), we can **sample**: pick a word at random with its probability. Ten samples:

```
eat not bananas like like do i but but to
```

The words are right and the order is random, because the model knows nothing about order.

## 7.3 Bigram: one word of memory

The bigram model conditions on the previous word only:

$$P(w_t \mid w_{t-1}) = \frac{\text{count}(w_{t-1}, w_t)}{\text{count}(w_{t-1})}$$

Counting the pairs in our text:

| After | Next word and probability |
|---|---|
| i | like 0.67, do 0.33 |
| like | to 1.00 |
| eat | apples 0.33, bananas 0.33, grapes 0.33 |
| and | i 1.00 |
| grapes | nothing: it never had a successor |

This is a big step up: "like" is always followed by "to", which the unigram model could never know. It is exactly what [`bigram.py`](bigram.py) builds with a `Counter` per word.

## 7.4 Generating text

To generate, start with a word and repeatedly pick a next word. Greedy generation gets stuck in a loop:

```
i like to eat apples and i like to eat apples and i like to
```

With only one word of memory, every time the model reaches "i" it is in exactly the same state, so it makes exactly the same choices. Sampling breaks the loop and produces varied, locally sensible text:

```
i like to eat bananas but i do not like to eat apples and i
i like to eat grapes
i like to eat apples and i do not like to eat apples and i
```

The second sample stops at "grapes" because nothing ever followed "grapes" in training. Real models add special **start** and **end** tokens so they learn where sentences begin and finish.

These two problems, greedy repetition and the trade-off between safe and varied output, come back with every model up to GPT. Chapter 19 covers the modern answers: temperature, top-k and top-p sampling.

## 7.5 The probability of a whole sentence

The **chain rule of probability** turns next-word probabilities into the probability of a sentence:

$$P(w_1, \dots, w_n) = P(w_1) \cdot P(w_2 \mid w_1) \cdot P(w_3 \mid w_1, w_2) \cdots$$

A bigram model approximates each factor using only the previous word. Comparing the two models on three sentences:

| Sentence | Unigram P | Bigram P |
|---|---|---|
| i like to eat grapes | 3.3 × 10⁻⁵ | 3.5 × 10⁻² |
| grapes eat to like i | 3.3 × 10⁻⁵ | 0 |
| i do not like apples | 3.6 × 10⁻⁶ | 0 |

Two lessons:

- **The unigram model cannot tell a sentence from its scramble.** Same words, same probability.
- **The bigram model gives zero to a perfectly good sentence.** "i do not like apples" contains the pair "like apples", which never occurred in training, so the whole product is 0. With a real vocabulary of tens of thousands of words, almost every possible pair is unseen. A model that calls every new sentence impossible is useless, and fixing it (**smoothing**) is the first topic of Chapter 8.

In practice we add **log** probabilities instead of multiplying probabilities. A product of hundreds of numbers below 1 underflows to 0 on a computer; a sum of logs does not. That is the same log that appears in cross-entropy.

## 7.6 The bigram model as a neural network

Now the bridge to everything that follows. Take a weight matrix W with one row per current word and one column per next word. For current word x:

1. Look up row x of W. These are the **logits** for the next word. (Looking up a row is the same as multiplying a one-hot vector by W, Chapter 6.)
2. Softmax turns them into probabilities (Chapter 3).
3. The loss is cross-entropy against the word that actually came next.
4. Train W by gradient descent.

```python
P = softmax(W[X])                  # one row per training pair
G = P.copy()
G[np.arange(len(Y)), Y] -= 1       # prediction minus truth
np.add.at(dW, X, G / len(Y))
W -= lr * dW
```

```
step    0: loss 2.3979      (= ln 11, a uniform guess over 11 words)
step  100: loss 0.3141
step 2000: loss 0.2903
loss of the counting model (the best possible): 0.2892
learned P(next | 'eat'): apples 0.33, bananas 0.33, grapes 0.33
```

Gradient descent rediscovers the counting model. The learned probabilities after "eat" are exactly the counted ones, and the loss approaches the counting model's loss, which is the lowest any bigram model can reach on this text.

Why bother, if counting gives the same answer? Because the neural version can be extended and the counting version cannot. We can give it more context, share what it learns between similar words, and stack layers on top. That is the path from here to GPT. In fact, the first model in the Tamil GPT notebook (Chapter 17) is this exact model:

```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
```

`nn.Embedding(vocab_size, vocab_size)` is our matrix W: a lookup table of logits, one row per current token.

## Key ideas

- A language model estimates P(next token | previous tokens).
- **Unigram**: word frequencies, no context. **Bigram**: one previous word of context, from pair counts.
- **Greedy** decoding repeats itself; **sampling** gives variety.
- The **chain rule** gives the probability of a whole sentence; use log probabilities to avoid underflow.
- Counting models give probability 0 to anything unseen: the **sparsity** problem.
- A bigram model is a one-layer neural network (a lookup table of logits) trained with cross-entropy, and it is the first model in the GPT notebook.

## Exercises

1. Run [`bigram.py`](bigram.py) with your own sentence. Find a context word for which it prints `<UNKNOWN>`.
2. Add a start token `<s>` and end token `</s>` around each sentence of a longer text. How does generation change?
3. Build a *character-level* bigram model on the Tamil sentences from Chapter 6. Which character most often follows a consonant? Why is that the case in Tamil script?
4. In Part D, replace `W = np.zeros(...)` with random values. Does training still reach the counting model's loss?
5. Explain why the counting model's loss (0.2892) is the lowest any bigram model can achieve on this text. (Hint: for each current word, which distribution minimizes cross-entropy on the words that actually followed it?)

---
Previous: [Chapter 6](../06_text_to_numbers/README.md) · [Contents](../../README.md) · Next: [Chapter 8 — N-grams, smoothing and perplexity](../08_ngrams/README.md)
