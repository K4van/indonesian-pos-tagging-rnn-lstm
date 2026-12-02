# Part-of-Speech Tagging for Bahasa Indonesia with RNN and LSTM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/indonesian-pos-tagging-rnn-lstm/blob/main/indonesian_pos_tagging_rnn_lstm.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-orange)

> **Many-to-many sequence labelling:** a neural network reads an Indonesian sentence word by word and assigns a grammatical tag (noun, verb, adjective, ...) to **every** word. We compare a feed-forward network, a SimpleRNN, an LSTM and their bidirectional versions on the manually annotated *IDN Tagged Corpus* (10,030 sentences, 23 tags).

**Result in one line:** the best recurrent taggers reach **97.3% token accuracy** on the test set (dictionary baseline: 93.0%, no-context network: 96.6%). Reading the *right-hand* context helps clearly, while the LSTM gates give no measurable benefit over a plain RNN on this task.

| Model | Test accuracy (%) | Accuracy on unseen words (%) |
|---|---|---|
| MEMO | 93.04 | 18.44 |
| MEMO + rules | 95.06 | 70.78 |
| FNN | 96.56 ± 0.03 | 87.20 ± 0.22 |
| RNN | 97.03 ± 0.01 | 88.14 ± 0.21 |
| LSTM | 97.07 ± 0.05 | 88.06 ± 0.23 |
| BiRNN | 97.32 ± 0.05 | 88.26 ± 0.41 |
| BiLSTM | 97.32 ± 0.03 | 88.50 ± 0.43 |

*(mean ± std over 3 random seeds, test fold 1, see [Performance Analysis](#4-performance-analysis))*

## Table of contents
1. [Introduction](#1-introduction)
2. [Case description](#2-case-description)
3. [Data description](#3-data-description)
4. [Performance analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [References and license](#6-references-and-license)

---

## 1. Introduction

**Sequential data** is data in which the order of the observations carries information. Text is the classic example: *"the dog bit the man"* and *"the man bit the dog"* contain the same words but mean different things. A feed-forward network treats every input independently and has no memory of what came before.

A **recurrent neural network (RNN)** processes a sequence one element at a time and carries a hidden state from step to step,

$$h_t = \tanh(W_{xh}\,x_t + W_{hh}\,h_{t-1} + b_h), \qquad y_t = \mathrm{softmax}(W_{hy}\,h_t + b_y),$$

re-using the same weights at every step. Trained with backpropagation through time, a plain RNN has trouble keeping information over long distances because the gradient is multiplied by $W_{hh}$ at every step and shrinks (vanishing gradient). The **LSTM** adds a cell state and gates (input, forget, output) that regulate what is written, kept and read, which eases this problem. A **bidirectional** RNN runs a second network from right to left, so that every position sees both its left and its right context.

**Part-of-speech (POS) tagging** labels every word of a sentence with its grammatical category. It is one of the most basic tasks in natural language processing: a POS tagger is usually the first component of an NLP pipeline, and POS tags are useful features for named-entity recognition, machine translation and parsing (Kurniawan & Aji, 2018). The task is *many-to-many*: one input word and one output tag at every time step, exactly like the unrolled RNN with outputs $y_1 \dots y_T$.

Many frequent Indonesian words are ambiguous. In our training data, 11.3% of all tokens belong to a word that carries a second tag in at least 10% of its uses, for example *untuk* (subordinating conjunction `SC` or preposition `IN`). Only the surrounding words can decide, which makes tagging a natural test bed for recurrent networks.

**Objectives.** We train and evaluate five models under identical settings and ask:

1. Does reading the **context** help (FNN vs. RNN/LSTM)?
2. Does the **right-hand context** help (unidirectional vs. bidirectional)?
3. Do **LSTM gates** help compared with a plain RNN, in particular on long sentences?
4. How much do **sub-word features** (prefixes, suffixes, word shape) matter for words never seen in training?

---

## 2. Case description

**Problem statement.** Given a tokenised Indonesian sentence $x_1, \dots, x_T$, predict a tag $y_t \in \{$23 tags$\}$ for every word. Input and output sequences have the same length (synchronous many-to-many).

**Why it matters.** Indonesian is the national language of a country with hundreds of millions of people, yet it has far fewer ready-made language-technology resources than English. A reliable tagger is a building block for search and question answering, named-entity recognition, machine translation, grammar checking and the text analysis of news and social media.

**Approach.**

```mermaid
flowchart LR
    A[IDN Tagged Corpus<br/>10,030 sentences] --> B[Official split<br/>fold 1: 7,222 / 802 / 2,006]
    B --> C[Features per word<br/>word, prefixes, suffixes, shape]
    C --> D[Integer IDs +<br/>masked, length-bucketed batches]
    D --> E[Embeddings]
    E --> F[FNN / RNN / LSTM /<br/>BiRNN / BiLSTM]
    F --> G[Softmax over 23 tags<br/>at every time step]
    G --> H[Metrics, baselines,<br/>bootstrap, error analysis]
```

![Tagger architecture](images/08_tagger_architecture.png)

**Models compared** (identical embeddings, 128 hidden units, dropout 0.3, Adam, early stopping):

| Model | Reads context? | Direction | Cell |
|---|---|---|---|
| FNN | no | – | Dense layer |
| RNN | yes | left → right | SimpleRNN |
| LSTM | yes | left → right | LSTM |
| BiRNN | yes | both | SimpleRNN |
| BiLSTM | yes | both | LSTM |

**Baselines.** `MAJOR` always predicts the most frequent tag (`NN`). `MEMO` predicts the most frequent training tag of the word (lower-cased) and `NN` for unseen words. `MEMO + rules` handles unseen words with three rules (punctuation → `Z`, contains a digit → `CD`, capitalised → `NNP`).

**Evaluation protocol.** Official split of Kurniawan & Aji (fold 1). The development set is used for early stopping and for choosing the architecture to analyse; the test set is used only once per trained model. Each model is trained with 3 seeds. Metrics: accuracy, weighted F1 (the metric of the literature), macro F1, accuracy on unseen words (OOV) and sentence accuracy. Differences between models are checked with a paired bootstrap over test sentences.

---

## 3. Data description

| | |
|---|---|
| **Name** | IDN Tagged Corpus |
| **Creators** | A. Dinakaramani, F. Rashel, A. Luthfi, R. Manurung (Universitas Indonesia, 2014) |
| **Content** | Indonesian sentences from the IDENTIC corpus, tagged manually with a 23-tag tagset |
| **Size** | 10,030 sentences, 256,622 tokens |
| **License** | CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike) - **downloaded by the notebook, not stored in this repository** |
| **Corpus** | <https://github.com/famrashel/idn-tagged-corpus> |
| **Split** | 5-fold split of Kurniawan & Aji (2018), <https://github.com/kmkurn/id-pos-tagging>; we use fold 1 |

The split files contain only sentence IDs. The notebook reproduces the authors' procedure (shuffle the corpus with `random.seed(12345)`, then pick the listed IDs) and checks that train, development and test are disjoint and cover the corpus.

| Split | Sentences | Tokens | Avg. length |
|---|---|---|---|
| train | 7,222 | 184,345 | 25.5 |
| development | 802 | 20,659 | 25.8 |
| test | 2,006 | 51,618 | 25.7 |
| total | 10,030 | 256,622 | 25.6 |

**Format.** One `word<TAB>TAG` pair per line, blank line between sentences. Multi-word expressions (e.g. *juru bicara*) are single tokens.

```
Kera<TAB>NN
untuk<TAB>SC
amankan<TAB>VB
pesta olahraga<TAB>NN

```
*(the first lines of the corpus file; `<TAB>` stands for a tab character)*

### 3.1 Tagset (23 tags)

| Tag | Description | Example | Train tokens | Share % |
|---|---|---|---|---|
| `NN` | Common noun | monyet 'monkey' | 44,672 | 24.23 |
| `NNP` | Proper noun | India | 24,845 | 13.48 |
| `VB` | Verb | pergi 'go' | 22,790 | 12.36 |
| `Z` | Punctuation | , | 18,862 | 10.23 |
| `IN` | Preposition | dengan 'with' | 15,371 | 8.34 |
| `CD` | Cardinal number | enam 'six' | 12,758 | 6.92 |
| `SC` | Subordinating conjunction | jika 'if' | 9,366 | 5.08 |
| `JJ` | Adjective | bersih 'clean' | 6,997 | 3.80 |
| `PRP` | Personal pronoun | saya 'I, me' | 5,408 | 2.93 |
| `CC` | Coordinating conjunction | dan 'and' | 5,322 | 2.89 |
| `PR` | Demonstrative pronoun | ini 'this' | 3,896 | 2.11 |
| `MD` | Modal and auxiliary verb | harus 'must' | 3,774 | 2.05 |
| `RB` | Adverb | sangat 'very' | 3,463 | 1.88 |
| `FW` | Foreign word | change | 1,666 | 0.90 |
| `SYM` | Symbol | % | 1,569 | 0.85 |
| `NEG` | Negation | tidak 'no, not' | 1,113 | 0.60 |
| `NND` | Classifier, partitive and measurement noun | ton | 1,021 | 0.55 |
| `OD` | Ordinal number | pertama 'first' | 541 | 0.29 |
| `X` | Unknown | statemen | 294 | 0.16 |
| `DT` | Determiner / article | sang 'the' | 277 | 0.15 |
| `WH` | Question word | siapa 'who' | 180 | 0.10 |
| `RP` | Particle | pun | 137 | 0.07 |
| `UH` | Interjection | aduh 'ouch' | 23 | 0.01 |

### 3.2 Exploration

![Tag and length distribution](images/01_tags_and_lengths.png)

* The tag distribution is strongly imbalanced: `NN` and `NNP` together cover about 38% of the training tokens, while several tags (`UH`, `X`, `RP`, `WH`, `DT`) are extremely rare. This is why we report macro F1 and per-tag scores in addition to accuracy.
* Sentences are short: median 25 tokens, 95th percentile 44 tokens, longest 77 tokens.
* **Ambiguity:** the training set has 13,870 word types (lower-cased); 1,060 (7.6%) of them occur with two or more tags, but they account for 47.0% of all tokens because frequent words are the ambiguous ones. For 11.3% of the tokens the word carries a second tag in at least 10% of its uses. Examples: *untuk* (`SC` 1,296 times, `IN` 348), *dengan* (`IN` 1,147, `SC` 429), *bank* (`NNP` 504, `NN` 187), *atas* (`IN` 211, `NN` 82).
* **Unseen words:** 3.7% of the development tokens and 3.8% of the test tokens are word forms that never occur in the training set (OOV). In the test set 31.6% of them are proper nouns, 23.3% numbers, 18.4% common nouns and 15.8% verbs; they are much harder to tag than average (Section 4.5).

### 3.3 Preprocessing

| Step | Description |
|---|---|
| Normalisation | one tag is written in lower case in the file (`fw`) and is upper-cased |
| Features per word | `word` (lower-cased), `p2`/`p3` (first 2/3 characters), `s2`/`s3` (last 2/3 characters), `shape` (e.g. `Jakarta` → `Xx`, `2014` → `d`) |
| Vocabularies | built from the **training set only**; words seen once and rare affixes/shapes become `<unk>` (word 7,382, prefix-2 445, prefix-3 1,533, suffix-2 484, suffix-3 1,553, shape 57 entries including `<pad>` and `<unk>`) |
| Embeddings | word 100, affixes 16 each, shape 8 → 172 numbers per word |
| Padding | sentences padded with ID 0 and **masked** (verified: predictions do not change when extra padding is added) |
| Batching | length-bucketed batches of 32 sentences to avoid wasted computation on padding |

**Limitations of the data.** The corpus is written, edited text (news and translated text), so the models should not be expected to work equally well on informal social-media Indonesian. Annotation is context-dependent: for example *bank* is tagged `NNP` 504 times and `NN` 187 times in the training set, so some "errors" of a tagger are judgement calls rather than clear mistakes.

---

## 4. Performance analysis

### 4.1 Main results

| Model | Accuracy % | Weighted F1 % | Macro F1 % | OOV acc. % | In-vocab acc. % | Sentence acc. % | Parameters | Best epoch | Train time (s) |
|---|---|---|---|---|---|---|---|---|---|
| MAJOR | 23.88 | 9.20 | 1.68 | 18.44 | 24.09 | 0.00 | - | - | - |
| MEMO | 93.04 | 93.00 | 90.02 | 18.44 | 96.03 | 29.56 | - | - | - |
| MEMO + rules | 95.06 | 95.02 | 90.68 | 70.78 | 96.03 | 37.34 | - | - | - |
| FNN | 96.56 ± 0.03 | 96.53 ± 0.04 | 90.94 ± 0.08 | 87.20 ± 0.22 | 96.93 ± 0.04 | 49.25 ± 0.38 | 853,095 | 9.7 | 37 |
| RNN | 97.03 ± 0.01 | 96.98 ± 0.02 | 90.55 ± 0.74 | 88.14 ± 0.21 | 97.38 ± 0.01 | 54.12 ± 0.13 | 844,391 | 4.7 | 40 |
| LSTM | 97.07 ± 0.05 | 97.04 ± 0.04 | 90.34 ± 0.34 | 88.06 ± 0.23 | 97.43 ± 0.05 | 54.45 ± 0.48 | 959,975 | 6.0 | 75 |
| BiRNN | 97.32 ± 0.05 | 97.28 ± 0.06 | 90.18 ± 0.63 | 88.26 ± 0.41 | 97.68 ± 0.04 | 56.56 ± 0.16 | 885,863 | 4.7 | 49 |
| BiLSTM | 97.32 ± 0.03 | 97.29 ± 0.03 | 90.67 ± 0.65 | 88.50 ± 0.43 | 97.67 ± 0.01 | 56.90 ± 0.55 | 1,117,031 | 5.7 | 102 |

*Mean ± standard deviation over 3 seeds; baselines are deterministic. Weighted F1 is the metric used by Kurniawan & Aji (2018); OOV = word form not seen in the training set.*

![Model comparison](images/02_model_comparison.png)

**Reading the results**

* **Every neural model clearly beats the dictionary baselines.** Even the feed-forward network (FNN, no context) reaches 96.56% accuracy, against 93.04% for MEMO and 95.06% for MEMO + rules; MAJOR (always `NN`) gets 23.88%.
* **Accuracy increases step by step:** FNN 96.56% → RNN 97.03% / LSTM 97.07% → BiRNN 97.32% / BiLSTM 97.32%. Sentence accuracy (every word of a sentence correct) rises from 49.3% to 54.1-54.5% to 56.6-56.9%.
* **The standard deviation over seeds is tiny** (0.01-0.05 points of accuracy), so the ordering is not seed luck; Section 4.2 checks the sampling noise of the test set.
* **Macro F1 cannot rank the models** (90.2-90.9%, std up to 0.7): it is dominated by a few very rare tags (for example `UH` has only 5 test tokens), so a single token can move it.
* **Unseen words:** the neural taggers get 87.2-88.5% of the OOV tokens right, MEMO + rules only 70.8% and plain MEMO 18.4% (it can only guess `NN`).

### 4.2 Are the differences real? (paired bootstrap)

| question | accuracy difference (pts) | 95% CI low | 95% CI high | CI excludes 0 |
|---|---|---|---|---|
| Does recurrence (context) help?  RNN vs FNN | 0.47 | 0.36 | 0.57 | True |
| Does recurrence (context) help?  LSTM vs FNN | 0.51 | 0.4 | 0.62 | True |
| Does the right context help?  BiRNN vs RNN | 0.29 | 0.21 | 0.38 | True |
| Does the right context help?  BiLSTM vs LSTM | 0.25 | 0.16 | 0.34 | True |
| Does gating help (one direction)?  LSTM vs RNN | 0.04 | -0.02 | 0.1 | False |
| Does gating help (both directions)?  BiLSTM vs BiRNN | -0.0 | -0.07 | 0.06 | False |

*Test sentences are resampled 2,000 times; each model's predictions are averaged over its seeds. "CI excludes 0" means the difference is unlikely to be an accident of this particular test set.*

**What the bootstrap says**

* **Context helps:** RNN vs FNN +0.47 points and LSTM vs FNN +0.51 points; the 95% intervals ([0.36, 0.57] and [0.40, 0.62]) exclude 0.
* **Right-hand context helps:** BiRNN vs RNN +0.29 and BiLSTM vs LSTM +0.25 points (intervals [0.21, 0.38] and [0.16, 0.34]).
* **LSTM gates do not help here:** LSTM vs RNN +0.04 [-0.02, 0.10] and BiLSTM vs BiRNN -0.00 [-0.07, 0.06]; both intervals contain 0, so the data give no evidence for a difference.

The bootstrap measures only the sampling noise of the test sentences (training noise is in the ± of Section 4.1). Differences of less than about 0.1 points cannot be told apart from zero on a test set of this size.

### 4.3 Sentence length and the vanishing-gradient question

![Accuracy by sentence length](images/03_accuracy_by_length.png)

| tokens per sentence | sentences | tokens | FNN | RNN | LSTM | BiRNN | BiLSTM |
|---|---|---|---|---|---|---|---|
| 1-10 | 83 | 671 | 96.87 | 97.32 | 97.86 | 97.32 | 97.37 |
| 11-20 | 591 | 9561 | 96.12 | 96.67 | 96.75 | 97.12 | 97.0 |
| 21-30 | 730 | 18530 | 96.83 | 97.16 | 97.18 | 97.36 | 97.4 |
| 31-40 | 446 | 15473 | 96.36 | 96.93 | 97.01 | 97.32 | 97.42 |
| >40 | 156 | 7383 | 96.82 | 97.35 | 97.24 | 97.49 | 97.31 |

**Does the LSTM help on long sentences?** There is no clear sign of it. If gating mattered for long-distance information, the LSTM-minus-RNN gap should grow with sentence length. It does not: LSTM minus RNN is +0.54 points for 1-10 tokens, then +0.08, +0.02, +0.08 and -0.11 for more than 40 tokens; BiLSTM minus BiRNN is +0.05, -0.12, +0.04, +0.10 and -0.18. The +0.54 comes from only 83 sentences (671 tokens, about four tokens) and is noise-level.

The bidirectional models are ahead of their one-directional counterparts in every bucket with more than 100 sentences (for example BiRNN vs RNN +0.45 at 11-20 tokens and +0.39 at 31-40 tokens), with the smallest margin for sentences longer than 40 tokens (+0.14 and +0.07).

A likely reason why the vanishing-gradient problem does not show up: sentences are short (median 25 tokens) and the evidence for a tag is mostly local (neighbouring words, prefixes, suffixes), so a plain RNN rarely has to carry information over long distances.

### 4.4 Training behaviour and cost

![Learning curves](images/04_learning_curves.png)

**Reading the curves.** The best epoch is reached after about 5-10 epochs. After it, the training loss keeps falling while the development loss creeps up (BiLSTM, averaged over the seeds: training 0.059 → 0.037, development 0.084 → 0.090 during the three patience epochs), a mild over-fitting; early stopping therefore restores the best weights.

**Cost.** On one CPU core an LSTM takes 75 s per model against 40 s for the RNN (1.9 times), a BiLSTM 102 s against 49 s for the BiRNN (2.1 times), and the LSTM models have 14% and 26% more parameters (959,975 vs 844,391; 1,117,031 vs 885,863). Since accuracy is the same, the BiRNN is the most economical bidirectional tagger on this data.

### 4.5 Error analysis

![F1 per tag](images/05_per_tag_f1.png)

| Tag | Description | Precision % | Recall % | F1 % | Test tokens |
|---|---|---|---|---|---|
| NN | Common noun | 96.9 | 97.7 | 97.3 | 12324 |
| NNP | Proper noun | 96.0 | 95.6 | 95.8 | 6963 |
| VB | Verb | 98.2 | 99.2 | 98.7 | 6388 |
| Z | Punctuation | 99.5 | 99.8 | 99.7 | 5326 |
| IN | Preposition | 96.0 | 96.8 | 96.4 | 4213 |
| CD | Cardinal number | 99.3 | 99.1 | 99.2 | 3640 |
| SC | Subordinating conjunction | 95.7 | 94.5 | 95.1 | 2703 |
| JJ | Adjective | 95.3 | 93.7 | 94.5 | 1966 |
| CC | Coordinating conjunction | 98.8 | 98.0 | 98.4 | 1542 |
| PRP | Personal pronoun | 99.9 | 99.3 | 99.6 | 1540 |
| MD | Modal and auxiliary verb | 98.1 | 98.8 | 98.4 | 1072 |
| PR | Demonstrative pronoun | 99.7 | 99.8 | 99.7 | 1041 |
| RB | Adverb | 97.6 | 95.6 | 96.6 | 1029 |
| FW | Foreign word | 88.3 | 81.7 | 84.9 | 454 |
| SYM | Symbol | 99.6 | 99.2 | 99.4 | 440 |
| NEG | Negation | 98.8 | 98.9 | 98.9 | 313 |
| NND | Classifier, partitive and measurement noun | 97.9 | 88.5 | 92.9 | 283 |
| OD | Ordinal number | 86.3 | 91.1 | 88.6 | 138 |
| DT | Determiner / article | 100.0 | 93.3 | 96.6 | 75 |
| X | Unknown | 48.2 | 25.2 | 33.1 | 70 |
| WH | Question word | 85.2 | 89.3 | 87.2 | 56 |
| RP | Particle | 91.7 | 90.1 | 90.9 | 37 |
| UH | Interjection | 50.0 | 40.0 | 44.4 | 5 |

![Error matrix](images/06_error_matrix.png)

| true tag | predicted | avg. errors per run | share of all errors % | most frequent words (avg. count) |
|---|---|---|---|---|
| NNP | NN | 196.7 | 14.2 | pemerintah (8.3), juru bicara (6.3), rapat (5.0) |
| NN | NNP | 159.0 | 11.5 | tahun (5.3), presiden (5.0), ketua (4.0) |
| SC | IN | 121.7 | 8.8 | dengan (61.0), untuk (40.7), sampai (11.3) |
| IN | SC | 95.7 | 6.9 | dengan (38.7), untuk (36.0), karena (7.0) |
| JJ | NN | 49.7 | 3.6 | misterius (2.0), sentral (2.0), nahas (2.0) |
| FW | NNP | 42.0 | 3.0 | ldr (4.0), of (2.7), npl (2.3) |
| NN | JJ | 34.0 | 2.5 | krisis (5.0), dalam negeri (1.7), terminal (1.3) |
| NN | VB | 34.0 | 2.5 | dimulainya (2.7), kesulitan (2.0), menara (2.0) |
| NNP | FW | 34.0 | 2.5 | spot (5.0), single (1.7), capital (1.7) |
| JJ | VB | 27.3 | 2.0 | jelas (3.0), maju (2.3), gagal (1.7) |

**Reading the error analysis** (BiLSTM, which has the highest development accuracy; BiRNN ties with it on the test set)

* The model makes 1,384 errors per run on 51,618 test tokens (2.68%).
* **Frequent function words and punctuation are tagged almost perfectly** (F1 of 98.4-99.7% for `VB`, `Z`, `CD`, `PRP`, `MD`, `PR`, `CC`, `NEG` and `SYM`). The weak spots are the **rare tags**: `X` (F1 33.1%, 70 test tokens), `UH` (44.4%, 5 tokens), `FW` (84.9%), `WH` (87.2%), `OD` (88.6%), `RP` (90.9%) and `NND` (92.9%).
* **Proper vs. common noun** is the biggest confusion: `NNP`→`NN` and `NN`→`NNP` together are 25.7% of all errors, typically for titles and institutions such as *pemerintah*, *juru bicara*, *presiden* and *ketua*; whether these are names is partly an annotation judgement.
* **Preposition vs. subordinating conjunction** (`IN`↔`SC`) causes another 15.7% of the errors, about 90% of them on *dengan*, *untuk*, *sampai* and *karena*: exactly the ambiguity shown in Section 3.2. In the first printed example, *untuk* in "waktu lama untuk hidup tenang" is labelled `IN` in the corpus but predicted `SC`; a reader could defend either.
* **Unseen words** are 3.8% of the test tokens but 16.6% of the errors (seed 0), about 4.4 times more error-prone than an average token.

### 4.6 Ablation: words only vs. words + affixes + shape

![Feature ablation](images/07_ablation_features.png)

| Model | Accuracy % | Weighted F1 % | Macro F1 % | OOV acc. % | In-vocab acc. % | Sentence acc. % | Parameters | Best epoch | Train time (s) |
|---|---|---|---|---|---|---|---|---|---|
| MAJOR | 23.88 | 9.20 | 1.68 | 18.44 | 24.09 | 0.00 | - | - | - |
| MEMO | 93.04 | 93.00 | 90.02 | 18.44 | 96.03 | 29.56 | - | - | - |
| MEMO + rules | 95.06 | 95.02 | 90.68 | 70.78 | 96.03 | 37.34 | - | - | - |
| FNN | 92.11 ± 0.02 | 92.28 ± 0.03 | 88.44 ± 0.10 | 31.64 ± 0.00 | 94.53 ± 0.02 | 21.30 ± 0.12 | 769,967 | 10.0 | 33 |
| RNN | 95.01 ± 0.09 | 94.95 ± 0.09 | 86.76 ± 0.25 | 68.36 ± 1.32 | 96.08 ± 0.05 | 38.30 ± 0.83 | 770,479 | 5.0 | 35 |
| LSTM | 94.96 ± 0.07 | 94.91 ± 0.07 | 89.13 ± 0.20 | 67.54 ± 0.91 | 96.06 ± 0.08 | 38.62 ± 0.20 | 858,415 | 6.0 | 73 |
| BiRNN | 95.66 ± 0.05 | 95.60 ± 0.06 | 88.05 ± 1.34 | 73.50 ± 0.53 | 96.54 ± 0.03 | 43.04 ± 0.73 | 802,735 | 5.0 | 44 |
| BiLSTM | 95.67 ± 0.02 | 95.62 ± 0.01 | 88.18 ± 1.63 | 72.78 ± 0.68 | 96.59 ± 0.04 | 42.67 ± 0.18 | 978,607 | 5.3 | 96 |

**What the sub-word features buy**

* **Every model loses accuracy without them:** FNN 96.56 → 92.11% (-4.45 points), RNN 97.03 → 95.01% (-2.02), LSTM 97.07 → 94.96% (-2.11), BiRNN 97.32 → 95.66% (-1.66), BiLSTM 97.32 → 95.67% (-1.65). Accuracy on unseen words collapses most for the FNN (87.2 → 31.6%), which can only guess for a word it has never seen; the recurrent models still reach 67.5-73.5% because they use the context.
* **Context matters much more when the word is all the network knows:** the gain of the RNN over the FNN is +2.90 points (against +0.47 with the full features) and the gain of the BiRNN over the RNN is +0.65 points (against +0.29). This is the clearest demonstration in this notebook of why sequence models are needed.
* The words-only FNN (92.11%) is even below the MEMO dictionary (93.04%), most likely because words seen only once in training become `<unk>` in the network but stay in the dictionary.
* **Gating again makes no difference:** LSTM 94.96% vs RNN 95.01%, BiLSTM 95.67% vs BiRNN 95.66%.

### 4.7 Comparison with the literature

Kurniawan & Aji (2018) report weighted F1 averaged over the 5 folds of this corpus: **MAJOR 9.39, MEMO 90.62, CRF 96.22, biLSTM+CRF 97.47**. Our weighted F1 on **fold 1 only** is MAJOR 9.2, MEMO 93.0, BiLSTM 97.29. The numbers are in the same range, but they are **not strictly comparable**: we evaluate one fold, our MEMO lower-cases words, and our models use a simpler architecture (softmax output, no CRF layer, no character CNN). The published model additionally uses character features and a CRF layer.

### 4.8 Limitations and threats to validity

* Only one of the five folds is used; differences of a few tenths of a percentage point may change on other folds.
* Three seeds give a rough idea of training variance, not a precise estimate. TensorFlow on CPU/GPU is not bit-wise deterministic, so re-running gives slightly different numbers.
* Hyper-parameters (128 units, dropout 0.3, ...) were chosen once and not tuned per model; a tuned LSTM might behave differently.
* Rare tags (`UH`: 5 test tokens, `X`: 70) have very noisy F1 scores.
* The corpus is edited text; there is no evaluation on social-media Indonesian.

### 4.9 Conclusions

* A part-of-speech tagger for Bahasa Indonesia built from embeddings and one recurrent layer reaches **97.3% token accuracy** (weighted F1 97.3%) on the official test fold, against 93.0% for a dictionary look-up and 95.1% for a dictionary with simple rules for unseen words.
* **Context:** reading the neighbouring words improves a context-free network by about 0.5 points with the full feature set and by 2.9 points when only the word identity is available.
* **Direction:** adding the right-hand context (bidirectional models) gives a further 0.25-0.29 points.
* **Gating:** the LSTM and the plain RNN perform the same (differences of 0.04 points or less, intervals contain 0), also on long sentences, while the LSTM needs about twice the training time. The vanishing-gradient problem that motivates the LSTM does not show up on this task because sentences are short and the useful evidence is local. A task with long-range dependencies would be a fairer test of the gates.
* **Remaining errors** are dominated by proper vs. common nouns, preposition vs. subordinating conjunction, unseen words and very rare tags.
* **Next steps:** a character-level encoder and a CRF output layer (as used in the literature), pretrained word embeddings, hyper-parameter tuning for each model, evaluation on all five folds and on informal social-media text.

---

## 5. Coding

### 5.1 Repository structure

```
indonesian-pos-tagging-rnn-lstm/
├── README.md                              <- this documentation
├── indonesian_pos_tagging_rnn_lstm.ipynb  <- the complete, executed notebook (runs on Google Colab)
├── predict.py                             <- command-line tagger using the saved model
├── requirements.txt
├── images/                                <- all figures used in this README
├── results/                               <- result tables (CSV) and run configuration (JSON)
├── models/                                <- best_pos_model.keras, vocab.json
├── data/                                  <- created by the notebook (corpus download, git-ignored)
└── cache/                                 <- finished models, created by the notebook (git-ignored)
```

### 5.2 Run it on Google Colab

1. Push this folder to a GitHub repository and replace `YOUR_GITHUB_USERNAME` in the badge at the top of this file (or open the notebook through *File → Open notebook → GitHub* in Colab).
2. *Runtime → Run all*. The notebook downloads the corpus and the split itself.
3. Runtime: about 29 minutes (sum of the per-model training times on one CPU core) for all 30 trained networks; every finished model is cached in `cache/`, so an interrupted run resumes instead of restarting. Set `QUICK_DEMO = True` in the configuration cell for a 3-minute smoke test (1 seed, 2 epochs).

### 5.3 Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook indonesian_pos_tagging_rnn_lstm.ipynb
```

Tag your own sentences with the saved model:

```bash
python predict.py "Saya membeli tiga buku baru di toko dekat kampus kemarin."
```

### 5.4 Notebook walkthrough

| Section | Content |
|---|---|
| 1 Setup | imports, configuration, plotting style |
| 2 Data | download, official split, tagset, exploration, ambiguity |
| 3 Preprocessing | features, vocabularies, encoding, padding + masking, length-bucketed batches |
| 4 Baselines | MAJOR, MEMO, MEMO + rules |
| 5 Models | FNN / RNN / LSTM / BiRNN / BiLSTM builder, masking sanity check |
| 6 Training | early stopping, 3 seeds, learning curves |
| 7 Evaluation | metrics, paired bootstrap, sentence length, per-tag scores, confusion matrix, examples |
| 8 Ablation | words-only models |
| 9 Demo | tag new sentences, architecture figure |
| 10 Save | results, model and vocabulary |

### 5.5 Key code

**Features of a word** (what the network sees):

```python
def shape(w):                       # 'Jakarta' -> 'Xx', '2014' -> 'd'
    s = re.sub("[A-Z]", "X", w); s = re.sub("[a-z]", "x", s); s = re.sub("[0-9]", "d", s)
    return re.sub(r"(.)\1+", r"\1", s)

def token_features(w):
    lw = w.lower()
    return dict(word=lw, p2=lw[:2], p3=lw[:3], s2=lw[-2:], s3=lw[-3:], shape=shape(w))
```

**One model skeleton for all five architectures** (only the middle part changes):

```python
def build_model(arch, feats):
    inputs = {k: keras.Input(shape=(None,), dtype="int32", name=k) for k in feats}
    embs = [layers.Embedding(len(vocabs[k]), EMB_DIM[k], mask_zero=True)(inputs[k]) for k in feats]
    x = layers.Concatenate()(embs) if len(embs) > 1 else embs[0]
    x = layers.Dropout(DROPOUT)(x)
    if arch == "FNN":
        x = layers.Dense(2 * UNITS, activation="relu")(x)
    else:
        cell = layers.LSTM if arch.endswith("LSTM") else layers.SimpleRNN
        rnn = cell(UNITS, return_sequences=True)            # one output per time step (many-to-many)
        x = layers.Bidirectional(rnn)(x) if arch.startswith("Bi") else rnn(x)
    x = layers.Dropout(DROPOUT)(x)
    outputs = layers.Dense(N_TAGS, activation="softmax")(x)   # tag distribution for every word
    model = keras.Model(inputs, outputs, name=arch)
    model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="sparse_categorical_crossentropy")
    return model
```

**Training with early stopping** on the development loss:

```python
callbacks = [keras.callbacks.EarlyStopping("val_loss", patience=3, restore_best_weights=True),
             keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=2, min_lr=1e-5)]
model.fit(Batches(train_enc, feats, 32, True), validation_data=Batches(dev_enc, feats, 128, False),
          epochs=30, callbacks=callbacks, verbose=0)
```

### 5.6 Hyper-parameters

| Parameter | Value |
|---|---|
| Hidden units | 128 (per direction) |
| Embedding sizes | word 100, prefix/suffix 16, shape 8 |
| Dropout | 0.3 (after embeddings and after the recurrent layer) |
| Optimiser | Adam, learning rate 1e-3, gradient-norm clipping 1.0, learning rate halved after 2 stagnant epochs |
| Batch size | 32 sentences (length-bucketed) |
| Early stopping | patience 3 on development loss, best weights restored, at most 30 epochs |
| Seeds | 0, 1, 2 |
| Minimum frequencies | word 2, affixes 5, shape 3 (otherwise `<unk>`) |

### 5.7 Reproducibility

* Tested with Python 3.12, TensorFlow 2.21.0, Keras 3.15.1. The notebook requires Keras 3 (TensorFlow 2.16 or newer), which Google Colab provides.
* Seeds are set with `keras.utils.set_random_seed`; because of floating-point non-determinism in TensorFlow, re-runs differ slightly from the numbers reported here.
* All tables in this README are produced by the notebook and stored in `results/`.

---

## 6. References and license

* A. Dinakaramani, F. Rashel, A. Luthfi, R. Manurung. *Designing an Indonesian Part of Speech Tagset and Manually Tagged Indonesian Corpus.* International Conference on Asian Language Processing (IALP), 2014, pp. 66-69.
* K. Kurniawan, A. F. Aji. *Toward a Standardized and More Accurate Indonesian Part-of-Speech Tagging.* IALP 2018. arXiv:1809.03391.
* S. Hochreiter, J. Schmidhuber. *Long Short-Term Memory.* Neural Computation 9(8), 1997.

**Licenses.** The corpus is licensed CC BY-NC-SA 4.0 by its creators and is not redistributed here. Choose a license for your own code (for example MIT) before publishing the repository.
