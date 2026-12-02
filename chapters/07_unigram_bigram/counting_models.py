"""Chapter 7 — Unigram and bigram models.

Part A: unigram probabilities, greedy prediction and sampling.
Part B: the bigram table, greedy generation loops, sampled generation.
Part C: the probability of a whole sentence, and the zero problem.
Part D: the same bigram model as a one-layer neural network trained with cross-entropy.
Needs only NumPy. Run: python counting_models.py
"""
from collections import Counter, defaultdict
import numpy as np

text = "i like to eat apples and i like to eat bananas but i do not like to eat grapes"
tokens = text.split()
vocab = sorted(set(tokens))
V = len(vocab)
idx = {w: i for i, w in enumerate(vocab)}
rng = np.random.default_rng(7)

# --- Part A: unigram -------------------------------------------------------------
print("Part A: unigram")
counts = Counter(tokens)
P_uni = {w: c / len(tokens) for w, c in counts.items()}
for w, p in sorted(P_uni.items(), key=lambda kv: -kv[1]):
    print(f"  P({w:<8}) = {counts[w]}/{len(tokens)} = {p:.3f}")
words, probs = zip(*P_uni.items())
print("  greedy prediction, whatever the context:", max(P_uni, key=P_uni.get))
print("  10 sampled words:", " ".join(rng.choice(words, size=10, p=probs)))

# --- Part B: bigram --------------------------------------------------------------
print("\nPart B: bigram")
pair_counts = defaultdict(Counter)
for a, b in zip(tokens, tokens[1:]):
    pair_counts[a][b] += 1


def P_bi(b, a):
    total = sum(pair_counts[a].values())
    return pair_counts[a][b] / total if total else 0.0


for a in ["i", "like", "eat", "and"]:
    dist = ", ".join(f"{b} {P_bi(b, a):.2f}" for b in pair_counts[a])
    print(f"  after {a!r:<7}: {dist}")
print(f"  after 'grapes': {dict(pair_counts['grapes']) or 'nothing ever followed it'}")

w, out = "i", ["i"]
for _ in range(14):
    if not pair_counts[w]:
        break
    w = pair_counts[w].most_common(1)[0][0]
    out.append(w)
print("  greedy generation :", " ".join(out))
for trial in range(3):
    w, out = "i", ["i"]
    while pair_counts[w] and len(out) < 15:
        nxt, cnt = zip(*pair_counts[w].items())
        w = rng.choice(nxt, p=np.array(cnt) / sum(cnt))
        out.append(w)
    print(f"  sampled generation: {' '.join(out)}")

# --- Part C: probability of a sentence -------------------------------------------
print("\nPart C: probability of a sentence")


def logp_unigram(s):
    return sum(np.log(P_uni.get(w, 0) or 1e-300) for w in s.split())


def logp_bigram(s):
    ws = s.split()
    lp = np.log(P_uni.get(ws[0], 0) or 1e-300)     # first word from the unigram
    for a, b in zip(ws, ws[1:]):
        p = P_bi(b, a)
        if p == 0:
            return float("-inf")
        lp += np.log(p)
    return lp


for s in ["i like to eat grapes", "grapes eat to like i", "i do not like apples"]:
    print(f"  {s!r:<24} unigram P = {np.exp(logp_unigram(s)):.2e}   bigram P = {np.exp(logp_bigram(s)):.2e}")

# --- Part D: the bigram model as a neural network --------------------------------
print("\nPart D: a bigram neural network: logits = W[current word], softmax, cross-entropy")
X = np.array([idx[a] for a in tokens[:-1]])
Y = np.array([idx[b] for b in tokens[1:]])
W = np.zeros((V, V))                         # one row of logits per current word


def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


count_loss = -np.mean([np.log(P_bi(vocab[y], vocab[x])) for x, y in zip(X, Y)])
for step in range(2001):
    P = softmax(W[X])                        # looking up a row = one-hot vector times W
    loss = -np.mean(np.log(P[np.arange(len(Y)), Y]))
    if step in (0, 100, 500, 2000):
        print(f"  step {step:4d}: loss {loss:.4f}")
    G = P.copy()
    G[np.arange(len(Y)), Y] -= 1             # prediction minus truth (Chapter 3)
    dW = np.zeros_like(W)
    np.add.at(dW, X, G / len(Y))             # each example updates only its own row
    W -= 5.0 * dW
print(f"  loss of the counting model (the best possible): {count_loss:.4f}")
learned = softmax(W[[idx['eat']]])[0]
print("  learned P(next | 'eat'):", ", ".join(f"{vocab[j]} {learned[j]:.2f}" for j in np.argsort(-learned)[:4]))
print(f"  uniform-guess loss ln(V) = ln({V}) = {np.log(V):.4f}")
