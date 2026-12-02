"""Chapter 8 — N-grams, smoothing and perplexity.

We generate text from a small hand-written grammar, so we know exactly what
the "right" model is, then fit n-gram models of order 1 to 6 to it.

Part A: perplexity on training and held-out text, with and without smoothing.
Part B: the same with only 100 training sentences: unseen n-grams appear.
Part C: subject-verb agreement across a gap: what n-grams cannot see.
Pure Python + NumPy. Run: python ngram_lab.py
"""
from collections import Counter, defaultdict
import math
import random

random.seed(0)

SUBJECTS = {"sg": ["the boy", "the girl", "the teacher", "my friend"],
            "pl": ["the boys", "the girls", "the teachers", "my friends"]}
VERB = {"sg": ["eats", "likes", "buys"], "pl": ["eat", "like", "buy"]}
BE = {"sg": "is", "pl": "are"}
FRUIT = ["apples", "bananas", "grapes", "mangoes", "oranges"]
PLACES = ["near the river", "in the old house", "by the big school", "on our quiet street"]
ADJ = ["happy", "hungry", "tired", "late"]


def sentence(gap_clauses=None):
    """A sentence whose verb must agree with its subject, possibly after a 'who ...' clause."""
    num = random.choice(["sg", "pl"])
    words = random.choice(SUBJECTS[num]).split()
    k = random.choice([0, 0, 1, 1, 2]) if gap_clauses is None else gap_clauses
    if k:
        words += ["who", "lives" if num == "sg" else "live"]
        for i in range(k):
            words += random.choice(PLACES).split()
    if random.random() < 0.5:
        words += [random.choice(VERB[num]), random.choice(FRUIT)]
    else:
        words += [BE[num], random.choice(ADJ)]
    return ["<s>"] + words + ["</s>"]


train = [sentence() for _ in range(3000)]
test = [sentence() for _ in range(500)]
vocab = sorted({w for s in train for w in s})
V = len(vocab)


class NGram:
    def __init__(self, n, sents):
        self.n = n
        self.ctx = defaultdict(Counter)
        for s in sents:
            padded = ["<s>"] * (n - 2) + s
            for i in range(n - 1, len(padded)):
                self.ctx[tuple(padded[i - n + 1:i])][padded[i]] += 1

    def prob(self, word, context, k=0.0):
        """Add-k smoothing: pretend every word was seen k extra times after every context."""
        c = self.ctx.get(tuple(context[len(context) - self.n + 1:]) if self.n > 1 else (), Counter())
        return (c[word] + k) / (sum(c.values()) + k * V) if (sum(c.values()) + k * V) else 0.0

    def perplexity(self, sents, k=0.0):
        logp, count = 0.0, 0
        for s in sents:
            padded = ["<s>"] * (self.n - 2) + s
            for i in range(self.n - 1 if self.n > 1 else 1, len(padded)):
                p = self.prob(padded[i], padded[:i], k)
                if p == 0:
                    return float("inf")
                logp += math.log(p)
                count += 1
        return math.exp(-logp / count)


print(f"Grammar text: {len(train)} training and {len(test)} held-out sentences, vocabulary {V}")
print("Examples:", " | ".join(" ".join(s[1:-1]) for s in train[:3]))

print("\nPart A: perplexity (lower is better; a uniform guess would be", V, ")")
print(f"  {'n':>2} {'train, no smoothing':>20} {'held-out, no smoothing':>23} {'held-out, add-1':>16} {'held-out, add-0.01':>19}")
models = {n: NGram(n, train) for n in range(1, 7)}
for n, m in models.items():
    print(f"  {n:>2} {m.perplexity(train):>20.3f} {m.perplexity(test):>23.3f} {m.perplexity(test, 1):>16.3f} {m.perplexity(test, 0.01):>19.3f}")

print("\nPart B: the same, trained on only 100 sentences")
small = {n: NGram(n, train[:100]) for n in range(1, 7)}
print(f"  {'n':>2} {'held-out, no smoothing':>23} {'held-out, add-0.01':>19} {'held-out n-grams never seen':>28}")
for n, m in small.items():
    seen = total = 0
    for s in test:
        padded = ["<s>"] * (n - 2) + s
        for i in range(n - 1 if n > 1 else 1, len(padded)):
            total += 1
            ctx = tuple(padded[i - n + 1:i]) if n > 1 else ()
            seen += m.ctx.get(ctx, Counter())[padded[i]] > 0
    print(f"  {n:>2} {m.perplexity(test):>23.3f} {m.perplexity(test, 0.01):>19.3f} {100 * (1 - seen / total):>27.2f}%")

print("\nPart C: does the model pick 'is' after a singular subject and 'are' after a plural one?")
print("  (sentences of the form: the boy(s) who live(s) <k places> is/are ...)")
print(f"  {'gap (places)':>12} " + " ".join(f"{'n=' + str(n):>6}" for n in range(2, 7)))
for k in [0, 1, 2]:
    row = []
    for n in range(2, 7):
        right = total = 0
        for num in ["sg", "pl"]:
            for subj in SUBJECTS[num]:
                for _ in range(10):
                    words = ["<s>"] + subj.split()
                    if k:
                        words += ["who", "lives" if num == "sg" else "live"]
                        for _ in range(k):
                            words += random.choice(PLACES).split()
                    ctx = ["<s>"] * (n - 2) + words
                    p_good = models[n].prob(BE[num], ctx, 0.01)
                    p_bad = models[n].prob(BE["pl" if num == "sg" else "sg"], ctx, 0.01)
                    right += p_good > p_bad
                    total += 1
        row.append(f"{100 * right / total:5.0f}%")
    print(f"  {k:>12} " + " ".join(f"{r:>6}" for r in row))
