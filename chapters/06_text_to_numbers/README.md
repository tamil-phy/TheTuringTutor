# Chapter 6 — Turning text into numbers: characters, words and vocabularies

Every model so far has taken numbers as input. Language models must too, so before we can model language we have to decide how text becomes numbers. That decision is called **tokenization**. It looks like bookkeeping, but it shapes everything downstream, and it matters even more for Tamil than for English: "தமிழ்" is 3 letters to a reader, 5 characters to Python, and 15 bytes to a computer.

Code in this folder: [`text_to_numbers.py`](text_to_numbers.py) (pure Python).

## 6.1 What is a "character"?

Computers store text as **Unicode code points**, numbers assigned to every character in every script. In English, one letter is one code point:

```
'cat': 3 code points, 3 UTF-8 bytes
  U+0063  LATIN SMALL LETTER C
  U+0061  LATIN SMALL LETTER A
  U+0074  LATIN SMALL LETTER T
```

Tamil works differently. A letter such as மி (mi) is written as a consonant **plus a vowel sign**, and ழ் (zh) as a consonant **plus the pulli** (virama), which removes the inherent vowel:

```
'தமிழ்': 5 code points, 15 UTF-8 bytes
  U+0BA4  TAMIL LETTER TA
  U+0BAE  TAMIL LETTER MA
  U+0BBF  TAMIL VOWEL SIGN I
  U+0BB4  TAMIL LETTER LLLA
  U+0BCD  TAMIL SIGN VIRAMA
as a reader counts letters: ['த', 'மி', 'ழ்'] -> 3 letters
```

So "character" can mean three different things:

| Unit | தமிழ் | When it matters |
|---|---|---|
| Letters as a reader sees them (grapheme clusters) | 3 | What a human counts |
| Unicode code points | 5 | What `len()` and `list()` in Python give you |
| UTF-8 bytes | 15 | What is stored on disk, and what byte-level tokenizers see (Chapter 18) |

Each Tamil code point takes 3 bytes in UTF-8, against 1 for English letters. So the same amount of Tamil text takes about three times as many bytes as English, which makes it more expensive for byte-based tokenizers, the subject of Chapter 18.

The Tamil GPT notebook in Chapter 17 works on **code points**, which is the simplest choice. Its model therefore has to learn that a vowel sign always follows a consonant, something a reader never has to think about.

## 6.2 One letter, two spellings: normalization

Some Tamil letters can be stored in two ways. கொ (ko) can be one consonant followed by a single vowel sign ொ, or a consonant followed by two pieces, ெ and ா:

```
composed (NFC)    கொ  code points: ['U+0B95', 'U+0BCA']
decomposed (NFD)  கொ  code points: ['U+0B95', 'U+0BC6', 'U+0BBE']
equal as Python strings? False
equal after normalizing both to NFC? True
```

Both look identical on screen, but to a model they are different sequences. Text scraped from different websites can mix the two. **Unicode normalization** fixes this: always convert to one form, usually NFC, before building a vocabulary:

```python
import unicodedata
text = unicodedata.normalize("NFC", text)
```

Other cleaning steps are choices, not rules: lowercasing English, removing stray characters from other scripts, deciding what to do with digits and punctuation. A cleaning example near the end of the Tamil GPT notebook keeps only the Tamil block (U+0B80–U+0BFF, of which 72 code points are assigned) and whitespace. The notebook's main training run does not clean its text, which is why stray Latin letters and symbols appear in its early samples (Chapter 17).

## 6.3 A character vocabulary

The simplest tokenizer gives every distinct character its own number. This is exactly what the Tamil GPT notebook does:

```python
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}    # string to integer
itos = {i: ch for ch, i in stoi.items()}        # integer to string
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
```

On a short Tamil text of 232 characters there are 27 distinct ones, so the **vocabulary size** is 27:

```
encode('தமிழ்') = [7, 11, 20, 17, 26]
decode([7, 11, 20, 17, 26]) = 'தமிழ்'   round trip ok: True
encode('தமிழ் 2026') fails: '2' is not in the vocabulary
```

Two properties matter. Encoding then decoding must give back exactly the original text (**lossless**). And any character the vocabulary never saw cannot be encoded at all. With a big enough training text, almost every character turns up, so at the character level this rarely bites.

## 6.4 Characters or words?

Why not give every *word* a number instead? Each word carries more meaning than a character, and sequences get much shorter. Compare the two on a tiny English text and the short Tamil text:

| Text | Character tokens | Distinct characters | Word tokens | Distinct words |
|---|---|---|---|---|
| English: "i like to eat apples and i like to eat bananas …" | 78 | 16 | 19 | 11 |
| Tamil: 9 short sentences | 232 | 27 | 26 | 25 |

This is the central trade-off:

- **Characters**: tiny vocabulary, never an unknown token, but long sequences, and the model must learn spelling before it can learn meaning.
- **Words**: short sequences with meaningful units, but a huge vocabulary, and any word not seen in training is **out of vocabulary (OOV)**.

Tamil makes the word side much harder. Tamil is **agglutinative**: suffixes for tense, person, number and case attach to the root. Our tiny text already has five different words built on படி (study, read):

```
படிக்கிறான், படிக்கிறேன், படித்தார்கள், படித்தாள், படிப்போம்
```

25 of its 26 words are distinct. Now give the word-level vocabulary a new sentence:

```
new sentence: அவள் நாளை படிப்பாள்.
word level: unknown words ['படிப்பாள்']
character level: unknown characters []
```

"She will study" is unknown as a word, although the model has seen the root and every letter in it. A word-level Tamil model would need a vocabulary entry for every form of every verb.

The way out is in between: **subword** tokens, such as படி + ப்பாள், that are frequent pieces of words. That is what GPT-style tokenizers do, and we build one from scratch in Chapter 18. Until then, the book's code uses characters (names in Chapter 10, translation in Chapter 12, the Tamil GPT in Chapter 17) or words on small English texts (most scripts in Chapters 7–16).

## 6.5 From token ids to vectors: one-hot

A token id like 7 is just a label; the number itself means nothing (token 7 is not "bigger" than token 3). So we cannot feed ids into a network as if they were measurements. The classic fix is a **one-hot vector**: a vector as long as the vocabulary, all zeros except a 1 at the token's position. With the 16-character English vocabulary ' abdegiklnoprstu':

```
one-hot('e') = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

One-hot vectors treat every token as equally different from every other: "e" is as far from "a" as from "t". Multiplying a one-hot vector by a weight matrix simply picks out one row of the matrix. That observation is the start of **embeddings**, the subject of Chapter 9.

## 6.6 Text as training examples

A language model learns to predict the next token. So a text gives us training examples for free (Chapter 3 called this self-supervision): every position is an example whose label is the token that follows it. The Tamil GPT notebook shows this with a **block size** (the longest context the model sees):

```
context 'i'      -> next ' '
context 'i '     -> next 'l'
context 'i l'    -> next 'i'
context 'i li'   -> next 'k'
```

One block of 4 tokens gives 4 examples with contexts of length 1 to 4. A text of a million characters gives a million examples. Every model in Parts II–V is trained on exactly these pairs. What changes from chapter to chapter is only *how much* of the context the model can use, and *how* it uses it.

## Key ideas

- Text becomes numbers through a **tokenizer** and a **vocabulary** (string → id → string).
- "Character" is ambiguous: Tamil letters are often 2–3 Unicode code points, and each code point is 3 UTF-8 bytes.
- **Normalize** text (NFC) before building a vocabulary, or identical-looking text becomes different tokens.
- Characters: small vocabulary, no unknowns, long sequences. Words: short sequences, huge vocabulary, unknown words, which is much worse for agglutinative languages like Tamil.
- **Subword** tokenization sits in between (Chapter 18).
- Token ids are labels, not quantities; **one-hot** vectors are the first fix, embeddings the better one.
- Any text gives (context → next token) training pairs.

## Exercises

1. Modify `graphemes()` so it also handles the Tamil letter க்ஷ (ksha), which joins two consonants. How many code points is it?
2. Build a vocabulary from the NFD-normalized Tamil text instead of NFC. Is it bigger or smaller? Why?
3. Collect 20 more Tamil sentences of your own. As the text grows, plot the number of distinct words against the number of word tokens. Do the same for English. Which curve flattens out?
4. Write a vocabulary that maps every Tamil *letter* (grapheme) to an id instead of every code point. What is its vocabulary size on your text? What would you expect for a large corpus? (Hint: 12 vowels, 18 consonants, and their combinations.)
5. For a text of N tokens and block size B, how many (context, next) pairs does Section 6.6's method produce?

---
Previous: [Chapter 5](../05_neural_networks/README.md) · [Contents](../../README.md) · Next: [Chapter 7 — Unigram and bigram models](../07_unigram_bigram/README.md)
