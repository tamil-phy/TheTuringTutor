# Chapter 8 — N-grams, smoothing and perplexity

A bigram model remembers one word. The obvious fix is to remember more: condition on the last two, three or five words. These are **n-gram models**, and for decades they were the state of the art in speech recognition and machine translation. This chapter shows how far they get, how to measure that with **perplexity**, how **smoothing** handles contexts never seen in training, and the one limit no amount of counting can fix.

Code in this folder: [`ngram_lab.py`](ngram_lab.py) (pure Python) and the interactive [`ngram.py`](ngram.py), which lets you pick N and a context on your own sentence.

## 8.1 From bigrams to n-grams

An n-gram model predicts the next word from the previous n − 1 words:

$$P(w_t \mid w_{t-n+1}, \dots, w_{t-1}) = \frac{\text{count}(w_{t-n+1}, \dots, w_{t-1}, w_t)}{\text{count}(w_{t-n+1}, \dots, w_{t-1})}$$

n = 2 is the bigram model of Chapter 7, n = 3 a **trigram** model, and so on. [`ngram.py`](ngram.py) stores one `Counter` per (n − 1)-word context, exactly like `bigram.py` with a longer key.

## 8.2 A text where we know the rules

To study n-grams cleanly we generate our own text from a small grammar. Every sentence has a subject that is singular or plural, and the verb must agree with it, sometimes after a "who …" clause:

```
my friends buy mangoes
the teachers who live by the big school are hungry
the teacher is tired
```

We generate 3,000 training sentences and 500 held-out ones, with a vocabulary of 44 words (including the start and end markers `<s>` and `</s>`). Knowing the rules lets us check exactly what each model has and has not learned.

## 8.3 Measuring a language model: perplexity

We need one number for "how good is this language model on this text". Chapter 3 gave us the ingredient: the average cross-entropy, the average of −log P(the word that actually came next). **Perplexity** is its exponential:

$$\text{PPL} = \exp\left( -\frac{1}{N} \sum_{t=1}^{N} \log P(w_t \mid \text{context}) \right)$$

It has a friendly reading: perplexity is the **effective number of choices** the model is hesitating between at each step. A model that spreads its probability evenly over all 44 words has perplexity 44. A model that always knows the next word for certain has perplexity 1.

Perplexity and loss are the same measurement on different scales. When the GPT notebook in Chapter 17 prints a validation loss of L, its perplexity is e^L.

## 8.4 More context helps, up to a point

Perplexity of each model on the training text and on the held-out text:

| n | Train | Held-out, no smoothing | Held-out, add-1 | Held-out, add-0.01 |
|---|---|---|---|---|
| 1 | 33.746 | 33.567 | 33.564 | 33.567 |
| 2 | 2.805 | 2.795 | 2.963 | 2.797 |
| 3 | 2.240 | 2.241 | 2.657 | 2.246 |
| 4 | 2.239 | 2.243 | 3.073 | 2.259 |
| 5 | 2.217 | 2.219 | 3.190 | 2.236 |
| 6 | 2.145 | **inf** | 3.273 | 2.193 |

Going from unigram to bigram cuts perplexity from 34 to 2.8: one word of context removes most of the uncertainty. Each further word helps less. And at n = 6 something breaks: the held-out perplexity becomes **infinite**.

## 8.5 The zero problem, and smoothing

Infinite perplexity means the model gave probability 0 to something that actually happened. It happens because a few held-out 6-grams never appeared in training, and an unsmoothed model treats "never seen" as "impossible". Chapter 7 met the same problem with "i do not like apples".

Our grammar is small, so with 3,000 sentences this is rare. Train on only 100 sentences and it is everywhere:

| n | Held-out, no smoothing | Held-out, add-0.01 | Held-out n-grams never seen in training |
|---|---|---|---|
| 1 | 34.503 | 34.500 | 0.00% |
| 2 | inf | 3.315 | 3.25% |
| 3 | inf | 3.317 | 10.14% |
| 4 | inf | 4.338 | 16.95% |
| 5 | inf | 4.631 | 18.68% |
| 6 | inf | 5.042 | 22.19% |

The longer the context, the larger the share of held-out n-grams that were never seen: 22% at n = 6 even in this tiny, repetitive language. Real language is far richer. The number of possible n-grams grows as V^n, so with a vocabulary of 50,000 words almost every 5-gram you will ever meet is new. This is the **curse of dimensionality** for counting models.

**Smoothing** moves a little probability from seen events to unseen ones. The simplest kind is **add-k** (k = 1 is **Laplace** smoothing): pretend every word was seen k extra times after every context:

$$P(w \mid c) = \frac{\text{count}(c, w) + k}{\text{count}(c) + kV}$$

The tables show the trade-off. Add-1 is far too generous: with 44 words it adds 44 fake counts to every context and hurts every model, more as n grows. Add-0.01 removes the infinities while barely changing the good estimates. Better methods (backoff, interpolation, Kneser–Ney smoothing) fall back to shorter contexts when a long one is unseen, which is what real n-gram systems used. Exercise 4 asks you to build the simplest one.

Smoothing patches the symptom. The deeper problem is that a counting model cannot **share** what it knows: having seen "the boys eat mangoes" tells it nothing at all about "the girls eat mangoes", because those are different keys in a table. Chapter 9's embeddings fix exactly that.

## 8.6 What counting can never see

Now the limit that matters most. In our grammar the verb must agree with the subject: "the boy … **is**", "the boys … **are**". The number is marked twice: on the subject, and on "lives"/"live" in the "who" clause. Between them and the verb there can be one or two place phrases, each three or four words long. How often does each model prefer the correct form?

| Places between subject and verb | n = 2 | n = 3 | n = 4 | n = 5 | n = 6 |
|---|---|---|---|---|---|
| 0 | 100% | 100% | 100% | 100% | 100% |
| 1 | 49% | 49% | 42% | 59% | 100% |
| 2 | 44% | 61% | 56% | 40% | 50% |

With nothing in between, even a bigram gets it right: "boy" is right before the verb. With one place phrase, only the 6-gram can always reach back to "lives"/"live" (the 5-gram can when the phrase is three words long, which is why it does a little better than chance). With two, every model is at chance (about 50%), because the information is simply outside its window. **No amount of training data fixes this.** An n-gram model is blind to everything more than n − 1 words back, by construction.

And we cannot just raise n. Every extra word of context makes the table sparser (Section 8.5): a 20-gram model would almost never have seen its context.

Real language is full of these long-range links: agreement, a name mentioned three sentences ago, a quote that needs closing. To handle them we need a model that **compresses the whole history into a fixed-size summary** instead of looking it up in a table. That is the recurrent network of Chapter 10. And the cleanest solution, a model that can look directly at any earlier word, is attention, in Part IV.

## Key ideas

- An **n-gram** model predicts from the previous n − 1 words using counts.
- **Perplexity** = exp(average cross-entropy) = the effective number of choices per step; lower is better.
- Longer contexts lower perplexity at first, but held-out text contains more and more **unseen** n-grams.
- **Smoothing** gives unseen events a little probability; add-1 is too blunt, small k or backoff works better.
- Counting models cannot **share** knowledge between similar words.
- Anything more than n − 1 words back is invisible, and raising n makes sparsity worse.

## Exercises

1. Run [`ngram.py`](ngram.py) with N = 3 and a context that is not in your sentence. What does it print? How would add-k smoothing change that?
2. Add a third sentence pattern to the grammar, such as "the boy who lives near the river and his friends are …". Which models get the agreement right now?
3. Find the value of k that gives the lowest held-out perplexity for n = 4 with 100 training sentences.
4. Implement **interpolation**: P(w | c) = λ₃P₃ + λ₂P₂ + λ₁P₁ for a trigram, bigram and unigram model. Choose the λs on the held-out set. Does it beat add-0.01?
5. The 6-gram model reaches training perplexity 2.145 but held-out 2.193 with smoothing. Explain this gap in the words of Chapter 2.
6. Estimate how many distinct 5-grams are possible with a 50,000-word vocabulary. How many would you see in a billion words of text, at most?

---
Previous: [Chapter 7](../07_unigram_bigram/README.md) · [Contents](../../README.md) · Next: Chapter 9 — Embeddings
