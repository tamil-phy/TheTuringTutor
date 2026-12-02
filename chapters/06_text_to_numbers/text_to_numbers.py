"""Chapter 6 — Turning text into numbers: characters, words and vocabularies.

Part A: what a "character" is, in English and in Tamil.
Part B: Unicode normalization: two strings that look the same but are not.
Part C: a character vocabulary, encode and decode (as in the Tamil GPT notebook).
Part D: characters vs words: vocabulary size, sequence length, unknown words.
Part E: one-hot vectors, and turning text into (context, next) training pairs.
Pure Python. Run: python text_to_numbers.py
"""
import re
import unicodedata

# --- Part A: characters -------------------------------------------------------
print("Part A: what is a character?")
for word in ["cat", "தமிழ்"]:
    cps = list(word)
    print(f"  {word!r}: {len(cps)} code points, {len(word.encode('utf-8'))} UTF-8 bytes")
    for ch in cps:
        print(f"    U+{ord(ch):04X}  {unicodedata.name(ch)}")


def graphemes(text):
    """Split Tamil into letters as a reader sees them: a base letter plus any vowel sign or pulli."""
    marks = {"Mn", "Mc"}                    # combining marks: vowel signs and the pulli (virama)
    out = []
    for ch in text:
        if out and unicodedata.category(ch) in marks:
            out[-1] += ch
        else:
            out.append(ch)
    return out


print(f"  as a reader counts letters: {graphemes('தமிழ்')} -> {len(graphemes('தமிழ்'))} letters")

# --- Part B: normalization ----------------------------------------------------
print("\nPart B: one letter, two spellings")
ko_composed = "கொ"                       # க + ொ (one vowel-sign code point)
ko_decomposed = unicodedata.normalize("NFD", ko_composed)   # க + ெ + ா
for name, s in [("composed (NFC)", ko_composed), ("decomposed (NFD)", ko_decomposed)]:
    print(f"  {name:<17} {s}  code points: {[f'U+{ord(c):04X}' for c in s]}")
print(f"  equal as Python strings? {ko_composed == ko_decomposed}")
print(f"  equal after normalizing both to NFC? {unicodedata.normalize('NFC', ko_decomposed) == ko_composed}")

# --- Part C: a character vocabulary -------------------------------------------
tamil = ("நான் பள்ளிக்குச் சென்றேன். அவள் புத்தகம் படித்தாள். அவன் பாடம் படிக்கிறான். "
         "அவர்கள் நேற்று படித்தார்கள். நாங்கள் நாளை படிப்போம். "
         "குழந்தைகள் தோட்டத்தில் விளையாடுகிறார்கள். அம்மா சமையல் செய்கிறார். "
         "மழை பெய்தது. நான் தமிழ் படிக்கிறேன்.")
english = "i like to eat apples and i like to eat bananas but i do not like to eat grapes"

print("\nPart C: a character vocabulary for the Tamil text")
chars = sorted(set(tamil))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
print(f"  {len(tamil)} characters in the text, {len(chars)} distinct -> vocabulary size {len(chars)}")
ids = encode("தமிழ்")
print(f"  encode('தமிழ்') = {ids}")
print(f"  decode({ids}) = {decode(ids)!r}  round trip ok: {decode(ids) == 'தமிழ்'}")
try:
    encode("தமிழ் 2026")
except KeyError as e:
    print(f"  encode('தமிழ் 2026') fails: {e} is not in the vocabulary")

# --- Part D: characters vs words ----------------------------------------------
print("\nPart D: characters vs words")


def words(text):
    return re.findall(r"[^\s.,!?]+", text)


for name, text in [("English", english), ("Tamil", tamil)]:
    w = words(text)
    print(f"  {name:<8} chars: {len(text):>4} tokens / {len(set(text)):>3} distinct | "
          f"words: {len(w):>3} tokens / {len(set(w)):>3} distinct")

train_words = set(words(tamil))
new_sentence = "அவள் நாளை படிப்பாள்."
unknown = [w for w in words(new_sentence) if w not in train_words]
print(f"  new sentence: {new_sentence}")
print(f"  word level: unknown words {unknown}")
print(f"  character level: unknown characters {[c for c in new_sentence if c not in stoi]}")
print("  forms of படி ('study/read') in the text:", sorted(w for w in train_words if w.startswith("படி")))

# --- Part E: one-hot vectors and training pairs -------------------------------
print("\nPart E: one-hot vectors")
small = sorted(set(english))
s2i = {c: i for i, c in enumerate(small)}
print(f"  English vocabulary ({len(small)}): {''.join(small)!r}")
onehot = [1 if i == s2i["e"] else 0 for i in range(len(small))]
print(f"  one-hot('e') = {onehot}")

print("\n  next-character training pairs from 'i like to', block size 4:")
data = [s2i[c] for c in "i like to"]
block = 4
x, y = data[:block], data[1:block + 1]
for t in range(block):
    ctx = "".join(small[i] for i in x[:t + 1])
    print(f"    context {ctx!r:<8} -> next {small[y[t]]!r}")
