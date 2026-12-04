# The Turing Tutor: Building Language Models from Scratch

This repo is a book, with code, for learning NLP and language models. I use it for 1-on-1 tutoring, but it works just as well if you're learning on your own.

The main idea is simple: you don't really understand something until you've built it yourself. So instead of just reading papers or using libraries, we implement things from scratch. We start by fitting a straight line and work our way up through n-grams, RNNs and Transformers to a GPT trained on Tamil, then on to how modern LLMs are built and fine-tuned.

## How the book is organized

Each chapter is a folder in [`chapters/`](chapters). Open a chapter's folder and its `README.md` is the chapter text; the notebooks and scripts next to it are the hands-on part. Every chapter includes:

- The underlying math and intuition
- Implementations from scratch (minimal dependencies)
- Comparisons between different approaches
- Exercises that ask you to change the code and predict what happens

This isn't about memorizing APIs or copying code. It's about understanding the core ideas well enough that you could rebuild them if you needed to.

## Contents

| Ch | Chapter | Hands-on code | Text |
|---|---|---|---|
| | **Part I — Learning from data** | | |
| 1 | [Learning from data: linear regression from scratch](chapters/01_linear_regression/README.md) | `linear_regression.py`, `hands_on_linear_regression.ipynb` | Drafted |
| 2 | [Beyond the straight line: polynomials, overfitting and generalization](chapters/02_overfitting/README.md) | `overfitting.py`, `linear_vs_polynomial.ipynb` | Drafted |
| 3 | [Classification: logistic regression, softmax and cross-entropy](chapters/03_classification/README.md) | `classification.py`, `supervised_vs_unsupervised.ipynb`, `customer_profiles.ipynb` | Drafted |
| 4 | [Gradients by hand and by machine: a tiny autograd engine](chapters/04_autograd/README.md) | `autograd.py` | Drafted |
| 5 | [Neural networks: layers, backpropagation and training](chapters/05_neural_networks/README.md) | `neural_network.py`, `add_nn.ipynb` | Drafted |
| | **Part II — Language as counting** | | |
| 6 | [Turning text into numbers: characters, words and vocabularies](chapters/06_text_to_numbers/README.md) | `text_to_numbers.py` | Drafted |
| 7 | [Unigram and bigram models](chapters/07_unigram_bigram/README.md) | `counting_models.py`, `unigram.py`, `bigram.py` | Drafted |
| 8 | [N-grams, smoothing and perplexity](chapters/08_ngrams/README.md) | `ngram_lab.py`, `ngram.py` | Drafted |
| | **Part III — Learned representations and memory** | | |
| 9 | Embeddings: from one-hot vectors to meaning | `09_embeddings/` (to write) | Planned |
| 10 | Recurrent networks: generating names | `10_rnn/rnn_name_generation.ipynb`, `neural_lm_intro.py`, `rnn_lm.py`, `rnn_lm_generate.py` | Planned |
| 11 | LSTMs and the vanishing gradient | `11_lstm/lstm_lm.py` | Planned |
| 12 | Sequence to sequence: English to Tamil | `12_seq2seq/seq2seq_english_tamil.ipynb`, `sequence_task_shapes.py` | Planned |
| | **Part IV — Attention and the Transformer** | | |
| 13 | Attention: fixing the seq2seq bottleneck | `13_attention/` (to write): attention added to the Chapter 12 model, with an alignment plot | Planned |
| 14 | Self-attention and multi-head attention | `14_self_attention/self_attention_intro.py`, `transformer_deep_dive.py` | Planned |
| 15 | The Transformer block: residuals, normalization and positions | `15_transformer/transformer_lm.py`, `transformer_training_demo.py` | Planned |
| 16 | The race: n-gram vs RNN vs LSTM vs Transformer | `16_model_race/lstm_vs_transformer_race.py`, `amnesia_test.py`, `all_language_models.py`, `all_models_tiny_corpus.py`, `story_rnn_lstm_transformer.py`, `train_three_models.py`, `pure_python_lstm_check.py`, `speed_benchmark.py` | Planned |
| | **Part V — GPT and modern LLMs** | | |
| 17 | Building a GPT, in Tamil | `17_tamil_gpt/tamil_gpt.ipynb` | Planned |
| 18 | Tokenizers: byte-pair encoding from scratch, and why Tamil needs care | `18_tokenizers/` (to write) | Planned |
| 19 | Generating text: temperature, top-k, top-p and the KV cache | `19_generation/inference_test.py` | Planned |
| 20 | What changed since GPT-2: RoPE, RMSNorm, SwiGLU, grouped-query attention | `20_modern_architecture/` (to write) | Planned |
| 21 | From a text predictor to an assistant: fine-tuning, LoRA, RLHF and DPO | `21_alignment/` (to write) | Planned |
| A | Appendix: the math toolkit | `appendix_a_math/` (to write) | Planned |
| B | Appendix: setting up Python, Jupyter and PyTorch | `requirements.txt` (to write) | Planned |

You don't have to read in order, but jumping straight to Transformers without RNNs first makes it harder to appreciate why Transformers are designed the way they are.

## Getting started

You'll need Python 3.8+ with NumPy, pandas, scikit-learn and matplotlib for Part I, and PyTorch from Chapter 5 on (TensorFlow for a couple of notebooks):

```bash
pip install numpy pandas scikit-learn matplotlib jupyter torch
```

Run a chapter's script from its folder:

```bash
cd chapters/01_linear_regression
python linear_regression.py
```

Or open its notebook with `jupyter notebook`.

## Video lectures

I've recorded a lecture series that walks through many of these concepts. If you prefer video explanations alongside the code, check out the playlist here:

**[Lecture Series](https://youtube.com/playlist?list=PLIez9dJD6K9YJVjckIwQbq3ebP97OSH-f)**

The videos cover the same material but with more explanation and live coding demos.

## How to use this

**If you're learning on your own:**
- Read the code before you run it. Everything is commented pretty heavily.
- Don't just run the demos. Modify them, change hyperparameters, break things, see what happens.
- Try implementing small variations yourself.
- The code is meant to be readable, not production-ready. Focus on understanding the concepts.

**If you're using this for teaching:**
- Each chapter is self-contained, so you can pick and choose what's relevant.
- The demos work well as starting points for discussions.
- Students learn more when they modify the code themselves rather than just reading it.

## Beyond the book

Topics I may add later, after the 21 chapters: masked-language-model pretraining (BERT-style), efficient Transformer variants, and retrieval-augmented generation (RAG).

This is a living repo. I add new material as I teach new topics or find better ways to explain existing ones.

## Contributing

This is mainly for my own tutoring work, but if you spot bugs or have suggestions, feel free to open an issue. Just keep in mind that the goal here is teaching, not performance, so "this could be 10x faster if..." suggestions might not be the priority. Clarity wins over optimization.

## License

Everything here is for educational purposes. Use the code however you want for learning.

---

If you have questions about the materials or want to suggest improvements, open an issue. For private tutoring inquiries, reach out to tamilarasanbakthavatchalam@gmail.com.
