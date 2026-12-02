# The Turing Tutor: Building Language Models from Scratch

A book that goes from fitting a straight line to training a GPT, building every step yourself. Each chapter explains the intuition and the math, then points to runnable code in this repository. Chapter companion scripts live in `book/code/`; the original notebooks and scripts stay where they are.

## Status

| Ch | Title | Code in the repo | Status |
|---|---|---|---|
| | **Part I — Learning from data** | | |
| 1 | [Learning from data: linear regression from scratch](01-linear-regression.md) | `machine_learning/Hands_on_linear_regression.ipynb`, `book/code/ch01_linear_regression.py` | Drafted |
| 2 | [Beyond the straight line: polynomials, overfitting and generalization](02-overfitting.md) | `machine_learning/Linear_vs_Polynomial.ipynb`, `book/code/ch02_overfitting.py` | Drafted |
| 3 | Classification: logistic regression, softmax and cross-entropy | `machine_learning/real_world.ipynb`, `toronto_session_2_supervised_learning.ipynb` | Planned |
| 4 | Gradients by hand and by machine: a tiny autograd engine | — | Planned (new) |
| 5 | Neural networks: teaching a network to add | `neural_network/add_nn.ipynb` | Planned |
| | **Part II — Language as counting** | | |
| 6 | Turning text into numbers: characters, words and vocabularies | `language_models/ngram_models.py` | Planned (new) |
| 7 | Unigram and bigram models | `language_models/unigram.py`, `bigram.py` | Planned |
| 8 | N-grams, smoothing and perplexity | `language_models/ngram.py` | Planned |
| | **Part III — Learned representations and memory** | | |
| 9 | Embeddings: from one-hot vectors to meaning | `language_models/nn_models.py` | Planned (new) |
| 10 | Recurrent networks: generating names | `rnn_name_generation/RNN.ipynb`, `language_models/rnn_lm.py`, `rnn_lm_generate.py` | Planned |
| 11 | LSTMs and the vanishing gradient | `lstm_transformer_pedagogy/lstm_lm.py`, `test_pure_lstm.py`, `amnesia_test_demo.py` | Planned |
| 12 | Sequence to sequence: English to Tamil | `seq2seq/seq_2_seq.ipynb` | Planned |
| | **Part IV — Attention and the Transformer** | | |
| 13 | Attention: fixing the seq2seq bottleneck | — | Planned (new) |
| 14 | Self-attention and multi-head attention | `lstm_transformer_pedagogy/transformer_deep_dive.py` | Planned |
| 15 | The Transformer block: residuals, normalization and positions | `transformer_lm.py`, `transformer_demo.py`, `transformer_training_demo.py` | Planned |
| 16 | The race: n-gram vs RNN vs LSTM vs Transformer | `lstm_vs_transformer_race.py`, `test_speed2.py`, `language_models/all_language_models.py`, `demo.py`, `multi_lm.py`, `sequence_tasks_demo.py` | Planned |
| | **Part V — GPT and modern LLMs** | | |
| 17 | Building a GPT, in Tamil | `தமிழ்_gpt/தமிழ்_GPT.ipynb` | Planned |
| 18 | Tokenizers: byte-pair encoding from scratch, and why Tamil needs care | — | Planned (new) |
| 19 | Generating text: temperature, top-k, top-p and the KV cache | `lstm_transformer_pedagogy/inference_test_demo.py` | Planned |
| 20 | What changed since GPT-2: RoPE, RMSNorm, SwiGLU, grouped-query attention | — | Planned (new) |
| 21 | From a text predictor to an assistant: fine-tuning, LoRA, RLHF and DPO | — | Planned (new) |
| A | Appendix: the math toolkit | — | Planned (new) |
| B | Appendix: setting up Python, Jupyter and PyTorch | — | Planned (new) |

## Running the code

```bash
pip install numpy pandas scikit-learn matplotlib
python book/code/ch01_linear_regression.py
python book/code/ch02_overfitting.py
```
