# TypeBoard Algorithms

This document explains, in beginner-friendly academic language, every algorithm that TypeBoard implements itself. Each section states the idea, the equations or pseudocode, how the code realises it, and the concrete values used by the bundled model and knowledge base.

**Important:** TypeBoard does **not** use TensorFlow, Keras, PyTorch, scikit-learn, transformers, NLTK, spaCy, NetworkX, Graphviz, or any pretrained model/embedding. NumPy is used only for array storage, indexing, matrix multiplication, exponentials, and sums. All architecture, training, inference, matching, rule evaluation, graph traversal, and layout logic is implemented in this repository.

Notation used below:

| Symbol | Meaning | Bundled value |
| --- | --- | --- |
| `B` | mini-batch size | 64 |
| `C` | context length (tokens) | 3 |
| `D` | embedding dimension | 32 |
| `H` | hidden layer width | 96 |
| `V` | vocabulary size | 325 |
| `C·D` | flattened context input width | 96 |
| `η` | Adam learning rate | 0.001 |
| `E`, `W1`, `b1`, `W2`, `b2` | model parameters | weights file sections |

---

## 1. Tokenization and vocabulary

### 1.1 ANN tokenizer (`ai/tokenizer.py`)

The ANN uses a deterministic rule-based tokenizer written from scratch. Its purpose is to turn raw text into a stable sequence of tokens and to split a corpus file into sentences.

**Normalization `normalize_text(text)`:**

1. Convert `None` to `""`; coerce non-strings with `str()`.
2. Apply Unicode **NFKC** compatibility normalization: `unicodedata.normalize("NFKC", text)`. This unifies visually identical compatibility characters (for example full-width letters).
3. Apply **case folding**: `.casefold()` (stronger than `.lower()` for some Unicode characters).
4. Canonicalise curly/typographic apostrophes (`‘`, `’`, `ʼ`, `′`) to ASCII `'`.
5. Collapse every run of whitespace (`\s+`) to one space and `.strip()`.

Unlike the expert-system normalizer, the ANN tokenizer **keeps** apostrophes inside contractions (`don't` stays `don't`) so that the model can learn contractions as words.

**Tokenization `tokenize(text)`** applies the regex

```text
[^\W_]+(?:['’][^\W_]+)*   |   [^\w\s]
```

to the normalized string. This means:

- a word is one or more Unicode word characters (underscores excluded), optionally with internal apostrophes (`don't`, `it's`);
- every other non-whitespace, non-word character (`.`, `,`, `!`, `?`, `-`, …) is emitted as its **own single token**;
- underscores are ignored because they are neither word characters (`\w` minus `_`) nor `[^\w\s]` (they are word characters, so `_` is dropped rather than emitted);
- special tokens (`<PAD>`, `<UNK>`, `<BOS>`) can never be produced by tokenizing ordinary text.

Examples:

| Input | Tokens |
| --- | --- |
| `Hello, how are you today?` | `hello`, `,`, `how`, `are`, `you`, `today`, `?` |
| `Don't stop!` | `don't`, `stop`, `!` |
| `  GOOD   Morning  ` | `good`, `morning` |
| `Café` | `café` |
| `3.14` | `3`, `.`, `14` |

**Sentence splitting `split_sentences(text)`:**

- Process the text line by line.
- Trim each line; skip empty lines and lines whose first non-space character is `#` (corpus comments).
- Split each line after sentence-ending punctuation followed by whitespace: regex `(?<=[.!?])\s+`. This avoids splitting decimals like `3.14` because there is no whitespace after the dot.
- Remove empty fragments.
- `tokenize_sentences(text)` tokenizes each sentence and keeps non-empty token lists.

### 1.2 Vocabulary (`ai/vocabulary.py`)

The vocabulary maps tokens to integer IDs and back, reserving three special tokens at fixed IDs:

| Token | Meaning | ID |
| --- | --- | --- |
| `<PAD>` | padding for short contexts | 0 |
| `<UNK>` | unknown token | 1 |
| `<BOS>` | beginning-of-sentence marker | 2 |

**Construction `Vocabulary.from_counts(counts, min_frequency, max_size)`:**

1. Validate inputs (`min_frequency >= 1`, optional positive `max_size >= number of special tokens`).
2. Ignore tokens already in the special list.
3. Keep tokens whose count is `>= min_frequency` (bundled value `min_frequency = 2`, so tokens seen only once become `<UNK>`).
4. Sort kept tokens deterministically by `(-count, token)`: descending frequency, ascending token text for ties. This removes any dependence on dictionary or set iteration order.
5. If `max_size` is set, truncate to `max_size - 3` ordinary tokens.
6. Build `itos = special_tokens + ordinary_tokens` and `stoi = {token: index}`.

**Lookup operations:**

- `id(token)` / `encode(tokens)`: known token → its ID; unknown token → `unk_id` (1). `encode(..., add_bos=True)` prepends `bos_id` (2). Special tokens encode to their own IDs when `allow_special=True` (default), otherwise to `<UNK>`.
- `decode(ids, skip_special=True)`: IDs → tokens; by default skips special tokens.
- `word_tokens` / `word_ids`: ordinary vocabulary tokens that are genuine words (`is_word_token`: not special, matches the word-only regex) — punctuation and specials are excluded. Predictors rank only these IDs.

Bundled vocabulary: 325 IDs = 3 special tokens + 319 word tokens + 3 punctuation tokens (`.`, `,`, `?`).

### 1.3 Dataset construction (`ai/dataset.py`)

A training example is a pair `(context, target)`:

- `context` is a fixed-length list of `C` token IDs (left-padded with `<PAD>`).
- `target` is the ID of the next word token.

**`build_examples(token_sequences, vocabulary, context_length, add_bos=True, skip_unknown_targets=True, skip_non_word_targets=True)`:**

```text
for each sentence tokens:
    ids = vocabulary.encode(tokens, add_bos=True)     # [BOS, t1, t2, ..., tn]
    if len(ids) <= 1: skip sentence
    for target_index in 1 .. len(ids)-1:
        target = ids[target_index]
        if skip_unknown_targets and target == UNK: continue
        if target in {PAD, BOS}: continue
        target_token = tokens[target_index - 1]        # because BOS was prepended
        if skip_non_word_targets and not is_word_token(target_token): continue
        context = ids[max(0, target_index - C) : target_index]
        if len(context) < C: left-pad with PAD
        emit (context, target)
```

Why `target_index - 1`? Token index 1 in `ids` is `tokens[0]`; in general `ids[k]` is `tokens[k-1]`.

Consequences with `C = 3` and a sentence `t1 t2 t3 t4`:

| target | context IDs | target token |
| --- | --- | --- |
| `t1` | `[PAD, PAD, BOS]` | `t1` |
| `t2` | `[PAD, BOS, t1]` | `t2` |
| `t3` | `[BOS, t1, t2]` | `t3` |
| `t4` | `[t1, t2, t3]` | `t4` |

- Short contexts are **left-padded** so the most recent token is always adjacent to the position where the next word will be predicted.
- Targets that are unknown words (`<UNK>`), special tokens, or punctuation are skipped by default, so the model is trained to predict **words**.
- The same padded example for the first word (`[PAD, PAD, BOS] → t1`) is what the predictor uses when the input is empty; `[PAD, BOS, "sir"]` is what it uses after the single word `Sir`.

`Dataset` stores two integer arrays: `contexts` of shape `(N, C)` and `targets` of shape `(N,)`. `Dataset.batches(batch_size, shuffle, rng)` yields mini-batches, optionally after a deterministic permutation (`np.random.default_rng(seed).permutation(N)`).

### 1.4 Deterministic split without validation leakage (`ai/trainer.py`)

The corpus is small; neighbouring context windows of the same sentence overlap heavily. A random split **by example** would put almost-identical windows in both train and validation, inflating validation scores. TypeBoard therefore splits **by sentence**:

```text
sentences = tokenize_sentences(corpus_text)                 # 358 in bundled corpus
order = list(range(len(sentences)))
random.Random(seed).shuffle(order)                           # seed = 42
val_count = round(N * validation_fraction)
val_count = max(1, min(val_count, N - 1))
val_set = set(order[:val_count])
train, validation = remaining sentences, selected sentences

# duplicate handling:
train_keys = {tuple(s) for s in train}
duplicates = [s in validation if tuple(s) in train_keys]
unique_validation = [s in validation if tuple(s) not in train_keys]
if unique_validation:
    train += duplicates          # exact repeated sentences move to training
    validation = unique_validation
```

Then:

1. The **vocabulary is built only from training sentences** (counts + `min_frequency`), so validation words never influence the vocabulary.
2. Training examples and validation examples are built separately with `build_examples`.
3. Only if validation sentences exist but produce zero examples (all validation targets are unknown to the training vocabulary), the trainer falls back to an example-level deterministic split (`split_dataset`) so the pipeline still works. The bundled run did not need this fallback.

Bundled split: 358 sentences → initial validation selection of `round(35.8) = 36` sentences; 3 of them were copies of the repeated practice sentence that also appeared in training, so they were moved to training. Final: **325 training sentences → 2,491 examples**, **33 unseen unique validation sentences → 194 examples**. All 30 copies of the repeated practice sentence are in training, so validation contains no duplicate of it.

---

## 2. Embedding lookup and the feed-forward ANN (`ai/neural_network.py`)

The model is a fixed-window feed-forward neural language model. It reads `C` context token IDs and outputs a probability distribution over all `V` vocabulary items.

### 2.1 Parameters and shapes

| Parameter | Shape | Count (bundled) | Meaning |
| --- | --- | --- | --- |
| `E` | `(V, D)` = `(325, 32)` | 10,400 | embedding vector for each token ID |
| `W1` | `(C·D, H)` = `(96, 96)` | 9,216 | hidden layer weights |
| `b1` | `(H,)` = `(96,)` | 96 | hidden layer bias |
| `W2` | `(H, V)` = `(96, 325)` | 31,200 | output layer weights |
| `b2` | `(V,)` = `(325,)` | 325 | output layer bias |
| **Total** | | **51,237** | |

### 2.2 Initialization (deterministic, seed 42)

NumPy `default_rng(seed)` generates:

- `E ~ Normal(0, 0.1)` of shape `(V, D)` — small random embeddings;
- `W1 ~ Normal(0, sqrt(2 / (C·D)))` — He initialization suited to ReLU;
- `b1 = 0`;
- `W2 ~ Normal(0, sqrt(2 / (H + V)))` — Xavier-style initialization for the output layer;
- `b2 = 0`.

All arrays are `float64`. Same seed ⇒ identical initialization and identical training run.

### 2.3 Forward pass

Let `ids` be a batch of shape `(B, C)`.

1. **Embedding lookup:**
   `L[b, c, :] = E[ids[b, c], :]`, shape `(B, C, D)`.
2. **Concatenate** the `C` embedding vectors of each example (token order preserved):
   `X = L.reshape(B, C·D)`.
3. **Hidden pre-activation and ReLU:**
   `Z1 = X W1 + b1` shape `(B, H)`;
   `A1 = max(0, Z1)` element-wise.
4. **Output logits:**
   `Z2 = A1 W2 + b2` shape `(B, V)`.
5. **Softmax:**
   `P = softmax(Z2)` row-wise.

In compact form:

```text
f(x) = softmax( ReLU(E[x] concat W1 + b1) W2 + b2 )
```

with `E[x] concat` denoting the concatenation of the `C` looked-up rows. After each forward pass the code checks that all logits and probabilities are finite.

### 2.4 ReLU and softmax

**ReLU (Rectified Linear Unit):**

```text
ReLU(z) = max(0, z)
```

It introduces non-linearity; without it the two linear layers would collapse into one linear map. Its derivative is `1` if `z > 0`, else `0`.

**Softmax** converts logits into a probability distribution. The naive definition is

```text
softmax(z)_i = exp(z_i) / Σ_j exp(z_j)
```

which can overflow when logits are large. TypeBoard uses the numerically stable form

```text
m = max_j z_j
softmax(z)_i = exp(z_i - m) / Σ_j exp(z_j - m)
```

Subtracting the maximum leaves the result mathematically unchanged but keeps all exponentials ≤ 1. `log_softmax` uses the same shift:

```text
log_softmax(z)_i = (z_i - m) - log( Σ_j exp(z_j - m) )
```

so log-probabilities are finite even when a probability is extremely small.

### 2.5 Cross-entropy loss

For one example with target class `y` and predicted probability `p_y`:

```text
ℓ(y, p) = - log(p_y)
```

For a batch of `B` examples, the **mean categorical cross-entropy** is

```text
L = -(1/B) Σ_{b=1..B} log( p[b, y_b] )
```

In training, the loss is computed from logits via stable `log_softmax` (`-log_softmax(Z2)[b, y_b]`). The metric helper `cross_entropy(probabilities, targets, epsilon=1e-12)` clips probabilities to `[1e-12, 1]` before taking the log. Both reject empty batches, bad shapes, non-integer targets, out-of-range target IDs, and non-finite results.

**Perplexity** is the exponentiated average cross-entropy:

```text
perplexity = exp(L)
```

It can be read as the effective number of equally likely choices the model is uncertain between; lower is better. Bundled final validation loss 4.0213 ⇒ perplexity `e^4.0213 = 55.77`.

### 2.6 Top-k prediction (`predict_top_k`, `ai/predictor.py`, `ai/metrics.py`)

```text
probs = model.forward([context_ids])[0]          # shape (V,)
mask excluded IDs with -infinity               # special IDs during evaluation
order = stable argsort of -masked_probs
return first k (token_id, probs[token_id]) entries whose masked score is finite
```

- Sorting by `(-probability, token_id)` (stable argsort) makes ties deterministic.
- `NeuralLanguageModel.predict_top_k` and the metrics functions mask supplied excluded IDs (`<PAD>`, `<UNK>`, `<BOS>` in training/validation accuracy).
- `NextWordPredictor.predict(context, top_k)` ranks **only word token IDs** (`vocabulary.word_tokens`, i.e. no special tokens and no punctuation), so suggestions are always actual vocabulary words.

**Context window for inference (`NextWordPredictor._context_window`):**

1. Tokenize raw text (or accept a token list).
2. Encode tokens without `<BOS>`; unknown words → `<UNK>`.
3. If fewer than `C` IDs: prepend `<BOS>`, then left-pad with `<PAD>` to length `C`.
4. If at least `C` IDs: keep the last `C` IDs.
5. Run one forward pass and rank word tokens.

Examples with the bundled model (`C = 3`, `top_k = 3`):

| Context string | Window token IDs (conceptual) | Top-3 output (probability) |
| --- | --- | --- |
| `""` | `[<PAD>, <PAD>, <BOS>]` | `i` 0.2189, `the` 0.2110, `sir` 0.1052 |
| `"Sir"` | `[<PAD>, <BOS>, sir]` | `rasool` 0.9919, `me` 0.0012, `do` 0.0005 |
| `"Sir rasool"` | `[<BOS>, sir, rasool]` | `baksh` 0.9987, `you` 0.0003, `a` 0.0003 |
| `"I will"` | `[<BOS>, i, will]` | `be` 0.1708, `see` 0.1356, `send` 0.1235 |
| `"Please send me the"` | `[send, me, the]` | `latest` 0.2772, `weekend` 0.0501, `movie` 0.0426 |

---

## 3. Backpropagation (`NeuralLanguageModel.loss_and_gradients`)

Backpropagation applies the chain rule to compute the gradient of the batch loss with respect to every parameter. The forward pass caches `ids`, `X`, `Z1`, `A1`/`hidden`, `Z2`, and `P`.

### 3.1 Output layer

The loss is mean cross-entropy, and softmax + cross-entropy has the well-known simplified derivative:

```text
∂L/∂Z2 = (P − Y) / B
```

where `Y` is the one-hot target matrix of shape `(B, V)`. In code: copy `P`, subtract `1` at the target position of each row, divide by `B`.

Then, with `A1 = hidden`:

```text
∂L/∂W2 = A1ᵀ · ∂L/∂Z2                # (H, V)
∂L/∂b2 = Σ_b ∂L/∂Z2[b, :]           # (V,)
∂L/∂A1 = ∂L/∂Z2 · W2ᵀ                # (B, H)
```

### 3.2 Hidden layer (ReLU)

ReLU's derivative is `1[Z1 > 0]`:

```text
∂L/∂Z1 = ∂L/∂A1 ⊙ 1[Z1 > 0]          # (B, H) element-wise
∂L/∂W1 = Xᵀ · ∂L/∂Z1                 # (C·D, H)
∂L/∂b1 = Σ_b ∂L/∂Z1[b, :]           # (H,)
∂L/∂X  = ∂L/∂Z1 · W1ᵀ                # (B, C·D)
```

### 3.3 Embedding layer with duplicate-token accumulation

`X` is the reshape of the looked-up embeddings `L` of shape `(B, C, D)`. Therefore:

```text
∂L/∂L = reshape(∂L/∂X, (B, C, D))
```

Each position `(b, c)` used token ID `ids[b, c]` and contributed gradient `∂L/∂L[b, c, :]` to row `E[ids[b, c]]`. The same token ID can appear:

- more than once inside one context (e.g. repeated `<PAD>` IDs), and
- at many positions across the batch.

Naive assignment `dE[ids] = dL` would overwrite earlier contributions. Instead, TypeBoard scatters and **accumulates**:

```python
d_embedding = np.zeros_like(embedding)
np.add.at(d_embedding, ids, d_looked_up)
```

so every occurrence of token ID `v` adds its gradient to row `d_embedding[v]`. This is one of the most common implementation bugs in from-scratch language models, so it is explicitly tested.

All five gradients are shape-checked and finiteness-checked before being returned. The unit tests additionally compare analytic gradients against numerical finite differences and verify loss decreases on a tiny overfit set.

---

## 4. Adam optimizer (`ai/optimizer.py`)

Adam keeps an exponentially decaying first moment (mean) and second moment (uncentred variance) of the gradient for every parameter. For parameter `θ` with gradient `g_t` at step `t` (steps start at 1 for the first batch):

```text
m_t = β1 · m_{t-1} + (1 − β1) · g_t
v_t = β2 · v_{t-1} + (1 − β2) · g_t²

m̂_t = m_t / (1 − β1^t)          # bias correction
v̂_t = v_t / (1 − β2^t)          # bias correction

θ_t = θ_{t-1} − η · m̂_t / (sqrt(v̂_t) + ε)
```

with defaults `β1 = 0.9`, `β2 = 0.999`, `ε = 1e-8`, `η = 0.001`. Without bias correction the initial moments would be biased toward zero because they start at zero.

Implementation notes:

- `self.m` and `self.v` are initialized to zeros with the same shapes as the parameters; parameter arrays are updated **in place** so the model's parameter dictionary remains valid.
- One `step(gradients)` call increments the global step `t` once and updates every parameter; missing/extra keys, shape mismatches, or non-finite gradients raise `ValueError`.
- Optional features (configured in `TrainingConfig`, defaults off): weight decay (`g ← g + wd · θ`) and global-norm gradient clipping (`clip_norm`, scaling all gradients so their combined L2 norm does not exceed the limit).
- `state_dict()` / `load_state_dict()` allow optimizer state inspection/serialization (tested).
- The bundled run uses weight decay 0 and no clipping.

### 4.1 Training loop (`ai/trainer.py`)

```text
prepare_corpus():
    tokenize sentences -> sentence-level split (seed) -> vocabulary on train only
    -> build train/validation examples

model = NeuralLanguageModel(vocab_size, C, D, H, seed)
optimizer = Adam(model.params, learning_rate, weight_decay, clip_norm)
rng = np.random.default_rng(seed)

for epoch in 1..epochs:
    if should_stop(): break
    running_loss = 0; seen = 0
    for (batch_contexts, batch_targets) in train_dataset.batches(batch_size, shuffle=True, rng):
        loss, grads = model.loss_and_gradients(batch_contexts, batch_targets)
        optimizer.step(grads)                    # parameters updated after every batch
        running_loss += loss * len(batch_contexts); seen += len(batch_contexts)
    train_loss = running_loss / seen
    train_eval = evaluate_model(model, train_dataset, exclude_ids=special_ids)
    val_eval   = evaluate_model(model, validation_dataset, exclude_ids=special_ids)
    record(epoch, train_loss, val_eval.loss, val_eval.top1, val_eval.top3, ...)
    call progress_callback(payload)              # called from the training thread

metrics = final epoch's losses/accuracies + best val loss + counts + duration
```

- Shuffling uses one seeded `np.random.default_rng(seed)` across epochs, so batching is deterministic for a given seed.
- `train_loss` is the average of the mini-batch losses computed *during* the epoch (while parameters were changing). `val_loss`, top-1, and top-3 are measured with `evaluate_model` after the epoch's last update.
- `evaluate_model` runs the model in batches of 256 under a no-update forward pass, computes mean cross-entropy, masks special token IDs before ranking, and returns `loss`, `top1_accuracy`, `top3_accuracy`, `perplexity`, `num_examples`.
- `top-k accuracy` = fraction of examples whose target ID appears in the ranked top-k allowed tokens (`k = 1` or `3`). Bundled model: top-1 24.23%, top-3 40.72%.
- The loop does **not** early-stop; it trains all `epochs` (unless `should_stop()` is true). Metrics record `best_validation_loss` and `best_epoch` for reporting, but the saved weights are those from the **last completed epoch**. With the bundled run, validation loss is lowest at epoch 13 (3.8204) and rises to 4.0213 by epoch 20.
- `progress_callback` payloads are plain dictionaries with `event: "epoch"` (epoch, epochs, progress, losses, accuracies, duration) and a final `event: "done"`. They are invoked on the training thread; the GUI must marshal them to the Tk event loop (`after()` / queue).
- Training is fully deterministic for a fixed seed and corpus. Duration of the bundled run was 5.98 s on CPU.

---

## 5. Knowledge representation, facts, and IF–THEN rules (`expert_system/`)

The abusive-language detector is a **Knowledge-Based Expert System (KBES)**: its behaviour is controlled by editable JSON data plus a fixed, transparent inference algorithm. It is not a trained classifier.

### 5.1 Knowledge base structure (`knowledge_base.py`)

Loaded from `data/knowledge_base.json` into immutable dataclasses:

| Object | Fields |
| --- | --- |
| `Category` | `id`, `label`, `description`, `severity` (1–5), `default_action` (`ALLOW`/`WARN`/`BLOCK`), `terms` (tuple of strings) |
| `Condition` | `fact`, `operator`, `value` |
| `Rule` | `id`, `name`, `priority` (integer), `conditions` (non-empty tuple; implicit AND), `action` (`ALLOW`/`WARN`/`BLOCK`), `explanation` |
| `KnowledgeBase` | schema version (1), name, description, `NormalizationConfig`, categories, rules, source path, raw JSON copy |

Validation is strict and raises `KnowledgeBaseError` with a path-specific message (`categories[1].terms[0]`, `rules[0].conditions[1]`, JSON line/column, …). Examples of rejected inputs: wrong schema version, duplicate category/rule IDs, unknown category reference in a `category_detected contains` condition, non-integer priority, severity outside 1–5, invalid action, empty conditions, non-scalar comparison values, numeric operator on a string, duplicate lexicon term after normalization across categories, unknown normalization keys.

### 5.2 Text normalization and matching (`normalizer.py`, `matcher.py`)

**Expert-system normalizer** (intentionally separate from the ANN tokenizer because moderation must handle obfuscation conservatively):

```text
preprocess_text(text):
    value = NFKC(text).casefold()
    remove all apostrophes (' ‘ ’ ʼ ′)          # "you're" -> "youre"
    collapse whitespace and strip
    apply configured leet_map character-by-character   # 0→o, 1→i, 3→e, 4→a, 5→s, 7→t, @→a, $→s
    collapse separator-obfuscated single-character runs:
        regex (?<!\w)(?:\w[sep]){2,}\w(?!\w) with sep in ".-_*"
        e.g. "s.h.i.t" -> "shit"; ordinary "e-mail" is not collapsed

raw_tokens = findall [^\W_]+ (Unicode word chars, no underscore)
for each raw token:
    primary   = collapse any run of >= collapse_min_run (3) equal chars to 1  # shiiit -> shit
    secondary = collapse the same run to 2 chars                              # helll -> hell
    token_variants = (primary, secondary) if different else (primary,)
tokens = primary forms
```

Why keep a secondary variant? Collapsing `helll` to one character gives `hel`, which would not match `hell`; collapsing to two gives `hell`, which does. Each token position therefore accepts one or two forms, and the primary form is used as the canonical token string.

**Token trie matcher:**

1. Build: for every category and term, normalize the term with the same normalizer (`normalize_term`). Insert its token sequence into a trie: `root --t1--> node --t2--> ... --tk--> node.entries += TermEntry(term, category_id, tokens)`. Empty normalized terms are rejected by KB validation.
2. Search: for each start position `s` in the message tokens, advance a set of active trie nodes over positions `s, s+1, …`; at each position try every allowed form in `token_variants[position]`, collect child nodes, and record all entries ending at the current position. Stop when no active node survives. This finds **whole-token** occurrences of single words and multi-word phrases at any start position.
3. Consolidation: matches with the same `(category_id, normalized_term)` are merged, incrementing `occurrences`; the first `(start, end)` span is kept.
4. Ordering: sort by `(start, -(end - start), normalized_term, category_id)` — earliest position, then longest match first, then lexical tie-breakers.

Because matching is on token boundaries, `ass` never matches `class`/`pass`, `hell` never matches `shell`, and the phrase `i will kill you` needs all four tokens in order. `find_matches(tokens, token_variants)` returns all simultaneous matches (evidence is never discarded).

### 5.3 Facts (`facts.py`)

Facts are observations derived from matches, stored in an ordered `FactStore` with provenance:

| Fact | Value |
| --- | --- |
| `matched_count` | number of distinct matched terms/phrases |
| `matched_terms` | matched original terms (matcher order) |
| `matched_phrases` | subset of matched terms with more than one token |
| `matched_occurrences` | total occurrences summed over matches |
| `has_match` | boolean: at least one match |
| `category_detected` (alias `categories_detected`) | detected category IDs, highest severity first (ties in file order) |
| `category_count` | number of distinct detected categories |
| `primary_category` | first detected category ID or `""` |
| `severity_detected` (alias `max_severity`) | maximum category severity among detected categories, or `0` |

### 5.4 Safe condition evaluation

A rule fires iff **all** of its conditions evaluate to `True` (logical AND). No condition means the rule does not fire (validation forbids empty conditions anyway). Conditions are evaluated by explicit Python code, never `eval`/`exec`/`compile`:

| Operator | Semantics |
| --- | --- |
| `contains` | container (list/tuple/set/dict keys/string) contains expected; list elements compared with case-insensitive/type-aware equality; strings use case-insensitive substring |
| `not_contains` | logical negation of `contains` |
| `==` / `!=` | numeric equality if both numbers, casefolded string equality if both strings, strict bool equality if either bool, else Python equality |
| `>`, `>=`, `<`, `<=` | numeric comparison only; non-numeric values return `False` |
| `in` | `expected` contains `actual` (same containment helper) |
| `not_in` | negation of `in` |

Unknown facts, unsupported operators, missing attributes, or type errors evaluate to `False`; evaluating a condition never raises and can never crash message analysis. Because condition evaluation is explicit, a malicious knowledge-base file cannot inject code.

### 5.5 Inference and conflict resolution (`inference_engine.py`)

For each message the engine executes a fixed pipeline:

```text
1. original = str(message)
2. normalized = normalizer.normalize(original)
3. matches = matcher.find_matches(normalized.tokens, normalized.token_variants)
4. facts = extract_facts(matches, kb, normalized)
5. fired = [rule for rule in kb.rules if evaluate_conditions(rule.conditions, facts)]

6. conflict resolution:
   ordered = sort(fired, key=lambda r: (-r.priority, -ACTION_RANK[r.action], r.id))
   substantive = [r for r in ordered if r.action != "ALLOW"]
   winner = substantive[0] if substantive else (ordered[0] if ordered else None)
   # -> a general ALLOW rule can never override a WARN/BLOCK rule
   rule_decision = winner.action if winner else "ALLOW"

7. severity policy (thresholds warn <= block, both 1..5):
   if severity >= block: policy_decision = BLOCK
   elif severity >= warn and severity > 0: policy_decision = WARN
   else: policy_decision = ALLOW
   final_decision = the action with larger ACTION_RANK(rule_decision), ACTION_RANK(policy_decision)]
   # ACTION_RANK: ALLOW=0 < WARN=1 < BLOCK=2 -> policy may escalate, never downgrade

8. primary evidence:
   if winner is substantive:
       candidate categories = winner's referenced detected categories, else all detected
   else: candidate categories = all detected
   primary_category = first candidate (highest severity)
   primary_match = longest, earliest match in primary_category (or overall if none in category)

9. explanation: winner.explanation + matched evidence list (term, category label, severity)
   + optionally a note that severity thresholds escalated the rule outcome.
10. reasoning path (graph node IDs):
    input -> normalization
    if evidence & category & winner: append term:<primary>, category:<primary>, rule:<winner>
    elif winner exists: append rule:<winner>           # e.g. R900
    else: append inference
    if path[-1] != inference: append inference
    append decision:<final_decision>
```

Worked examples with the bundled KB:

- **`"I will kill you and you are an idiot"`**
  - Matches: `i will kill you` (threat, sev 5), `you are an idiot` and `idiot` (insult, sev 2).
  - Fired: `R001` (BLOCK, 100) and `R004` (WARN, 70).
  - Winner: `R001` → rule decision BLOCK. Severity 5 ⇒ policy decision BLOCK. Final BLOCK.
  - Path: `input → normalization → term:i_will_kill_you → category:threat → rule:R001 → inference → decision:BLOCK`.
- **`"Go to hell"`**
  - Matches: `go to hell` (unsafe_phrase, sev 3) and `hell` (profanity, sev 1) — nested terms both reported.
  - Fired: `R002` (BLOCK, 95), `R005` (WARN, 60). Winner `R002` → BLOCK.
- **`"You are an idiot and full of crap."`**
  - Categories insult + profanity; fired `R006` (priority 80, combined WARN), `R004` (70), `R005` (60). Winner `R006` → WARN.
- **`"Have a wonderful day!"`**
  - No matches, `matched_count = 0`; fired `R900` (ALLOW, priority 1); severity 0 ⇒ policy ALLOW; final ALLOW. Path: `input → normalization → rule:R900 → inference → decision:ALLOW`.
- **Threshold escalation without downgrade**
  - Default thresholds: warn ≥ 1, block ≥ 4. `damn` (profanity, sev 1) fires `R005` → WARN; policy severity 1 < 4 gives WARN (equal, no change).
  - If a user sets block threshold to 2: `you are an idiot` (sev 2) fires `R004` → WARN, but policy gives BLOCK → final BLOCK (escalated).
  - If a user sets warn threshold higher (e.g. warn = 5, block = 5): `damn` still fires `R005` → WARN; policy would be ALLOW but cannot downgrade the rule → final WARN. Lowering thresholds below a rule's action can escalate, never reduce it.

The engine also handles empty/whitespace-only messages (no matches → R900 ALLOW) and very long input (linear-time regular expressions and trie scan) without crashing.

### 5.6 Result and explanation (`result.py`)

`ModerationResult` exposes the required fields (`decision`, `category`, `severity`, `matched_terms`, `matched_phrases`, `fired_rule_ids`, `explanation`, `reasoning_path`) plus UI-friendly detail (`rule_id`, `rule_name`, `rule_decision`, `policy_decision`, `categories`, `category_label`, `normalized_text`, `matches`, `facts`, `fired_rules`, `reasoning_trace`, thresholds). Helpers include `blocked`/`warned`/`allowed`, `primary_match`, `matched_term`, `matched_phrase`, `redacted_terms` (`shit` → `s***` via `redact_term`), `redacted_matched_term`, `reasoning_text` (labels joined with `→`), `summary`, `to_dict()` / `from_dict()`.

---

## 6. Knowledge graph: adjacency lists, BFS, and validation (`knowledge_graph.py`)

### 6.1 Graph representation

The graph is a directed, edge-labelled multigraph stored as two adjacency dictionaries:

```text
nodes:     dict[node_id -> Node(id, type, label, metadata)]
_out_edges: dict[node_id -> list[Edge(source, target, label, metadata)]]
_in_edges:  dict[node_id -> list[Edge]]
_edge_keys: set[(source, target, label)]        # duplicate-edge prevention
```

`add_node` rejects duplicate IDs (`DuplicateNodeError`). `add_edge` verifies both endpoints exist (`MissingNodeError`), rejects an exact duplicate `(source, target, label)` (`DuplicateEdgeError`), and updates both adjacency maps. `neighbors(node_id, direction="out"|"in"|"both")` returns unique neighbouring IDs. `adjacency` returns `{node_id: [outgoing targets]}`.

### 6.2 Generation from the knowledge base (`build_knowledge_graph`)

| Node type | Count (bundled) | ID pattern / label | Metadata |
| --- | --- | --- | --- |
| `input` | 1 | `input` — "Input Message" | description |
| `normalization` | 1 | `normalization` — "Normalization" | description |
| `inference` | 1 | `inference` — "Inference Engine" | description |
| `term` | 49 | `term:<normalized tokens joined by '_'>` — original term/display label | term, normalized_term, category_id, token_length, is_phrase |
| `category` | 5 | `category:<id>` — label | category_id, label, description, severity, default_action, term_count |
| `rule` | 7 | `rule:<id>` — "R001: Threat language block" | rule_id, name, priority, action, explanation, conditions, condition_text, rule_text |
| `decision` | 3 | `decision:ALLOW`, `decision:WARN`, `decision:BLOCK` | action, description |

Directed labelled edges:

| Source → target | Label | Count (bundled) |
| --- | --- | --- |
| `input → normalization` | "normalizes message" | 1 |
| `normalization → inference` | "extracts facts" (`layout_ignore`) | 1 |
| `normalization → term:*` | "may match" (`layout_ignore`) | 49 |
| `term:* → category:<id>` | "belongs to" | 49 |
| `category:<ref> → rule:<id>` | "triggers when '<category>' detected" | 7 (R006 references two categories) |
| `normalization → rule:R900` | "evaluated against extracted facts" (`layout_ignore`) for rules without category conditions | 1 |
| `rule:<id> → inference` | "fires with priority <p>" | 7 |
| `inference → decision:<action>` | "derives <action>" | 3 |
| **Total** | | **118 edges, 67 nodes** |

`graph.validate()` checks: node/edge container types, key/id consistency, non-empty id/type/label/metadata dictionaries, adjacency keys matching nodes, edges pointing to existing nodes, duplicate edge keys, and empty labels. `assert_valid()` raises `GraphValidationError`. `validate_reasoning_path(graph, path)` returns a list of problems (empty when every consecutive pair is a real directed edge and every node exists).

### 6.3 Breadth-first search (BFS)

BFS finds the **shortest path in number of edges** from a start node to a target node in an unweighted directed graph. TypeBoard's implementation uses a `collections.deque` queue, a `visited` set, and a `parent` map to reconstruct the path:

```text
bfs(start, target):
    require_node(start)                      # MissingNodeError if unknown
    if target is not None and target not in nodes: return []
    if target == start: return [start]

    visited = {start}
    order = [start]
    parent = {start: None}
    queue = deque([start])

    while queue:
        current = queue.popleft()
        for edge in out_edges[current]:
            n = edge.target
            if n in visited: continue
            visited.add(n)
            parent[n] = current
            order.append(n)
            if target is not None and n == target:
                return reconstruct(parent, target)   # walk parents backwards, then reverse
            queue.append(n)

    return [] if target is not None else order
```

- `bfs(start, target)` returns the shortest path as a list of node IDs, or `[]` if unreachable/unknown target.
- `bfs(start)` (no target) returns BFS visitation order from `start`.
- `shortest_path(start, target)` returns the path or `None` when unreachable.
- `reachable_from(start)` is `bfs(start, None)`.
- Time and space complexity: `O(V + E)` per run.

Bundled graph results:

- `bfs("input", "decision:BLOCK")` → `['input', 'normalization', 'inference', 'decision:BLOCK']` (shortest edge count, via the direct normalization→inference edge).
- `bfs("input", "term:nonexistent")` → `[]`; `bfs("input")` visits all reachable nodes; `bfs("unknown")` raises `MissingNodeError`.
- The inference engine does **not** rely on BFS to guess its explanation path: it constructs the evidence-specific path directly (input → normalization → term → category → rule → inference → decision) and tests verify that path is valid against the graph and contains the expected chain. BFS is used as the general graph traversal/analysis algorithm required by the specification.

### 6.4 Layered hierarchical layout (`compute_layout`)

The layout is implemented from scratch and is deterministic. It returns a `GraphLayout` mapping `node_id → (x, y)` centre coordinates in pixels, plus `width`, `height`, `layers`, `layer_types`, `node_width`, `node_height`.

**Parameters (defaults):** `node_width = 190`, `node_height = 40`, `horizontal_gap = 72`, `vertical_gap = 18`, `margin = 44`, `barycenter_sweeps = 3`.

**Step 1 — Grouping into layers.**
Nodes are grouped by their `type` into vertical columns following `DEFAULT_LAYER_ORDER = (input, normalization, term, category, rule, inference, decision)`; unknown types follow in insertion order. Empty types are skipped.

**Step 2 — Initial positions.**
With `pitch_x = node_width + horizontal_gap = 262` and `pitch_y = node_height + vertical_gap = 58`, each layer is centred vertically relative to the tallest layer:

```text
top_center = margin + node_height / 2
for each layer with k members, let max_count = max layer size:
    offset = (max_count - k) * pitch_y / 2
    y_i = top_center + offset + i * pitch_y
x(column j) = margin + node_width / 2 + j * pitch_x
```

Thus nodes in the same layer are separated by exactly `pitch_y = 58 > node_height = 40`, so they can never overlap.

**Step 3 — Barycenter sweeps (3).**
The idea of a barycenter heuristic is to place each node near the average vertical position of its neighbours to reduce edge crossings:

```text
for sweep in 0..barycenter_sweeps-1:
    if sweep is even (forward):
        for layer j = 1 .. L-1:
            reposition layer j using incoming edges from earlier layers
    else (backward):
        for layer j = L-2 .. 0:
            reposition layer j using outgoing edges to later layers

reposition layer j (direction):
    for each node u in layer j:
        neighbours = edges connecting u to nodes in strictly earlier (forward)
                     or strictly later (backward) layers, ignoring edges marked layout_ignore
        desired[u] = mean(y of those neighbours) if any, else current y[u]
    if no node in the layer has neighbours: return unchanged
    order layer members by (desired[u], original insertion index)   # deterministic ties
    place in that order enforcing a minimum gap of pitch_y:
        y = desired[u]; if y < previous + pitch_y: y = previous + pitch_y
    recentre the layer around its mean desired position:
        shift = mean(desired) - mean(placed)
        if min(placed) + shift < top_center: shift = top_center - min(placed)
    apply y[u] = placed[u] + shift
```

Edges marked `layout_ignore` (normalization→terms, normalization→inference, normalization→R900) express conceptual membership but would pull every term toward the top; they are excluded from alignment so the `term → category → rule → inference` flow dominates the geometry.

**Step 4 — Final coordinates and bounds.**
`x` is fixed per column; `y` comes from the sweeps. Bounds are

```text
width  = max_x + node_width/2 + margin
height = max_y + node_height/2 + margin
```

For the bundled graph the layout has 7 layers with sizes `[1, 1, 49, 5, 7, 1, 3]` and reported bounds `(1850.0, 2912.0)` pixels. The tallest layer is the 49 term nodes. The Tkinter Canvas renderer draws nodes at these coordinates and provides zoom, fit-to-view, scrolling, selection, and highlight overlays; the layout itself depends only on the graph, so it is deterministic and testable without a display.

---

## 7. Complexity summary

| Operation | Time | Space |
| --- | --- | --- |
| Normalize/tokenize a message of `L` characters/tokens | `O(L)` (regex passes) | `O(L)` |
| Vocabulary lookup | `O(1)` average (dict) | `O(V)` |
| Build training examples from `N` tokens | `O(N · C)` | `O(N · C)` |
| ANN forward pass for batch `B` | `O(B·(C·D·H + H·V))` | `O(B·(C·D + H + V))` |
| ANN backward pass for batch `B` | same order as forward | same plus gradients `O(params)` |
| Adam step | `O(params)` | `O(params)` (two moment arrays) |
| Epoch over `N` examples | `O((N/B)·B·(C·D·H + H·V)) = O(N·(C·D·H + H·V))` | batch-sized, plus parameters |
| Top-k ranking | `O(V log V)` per example (full argsort) | `O(B·V)` |
| Trie match on `T` tokens | `O(T · M)` worst case (`M` = longest phrase length; with variants a small constant factor) | `O(total term tokens)` |
| Rule evaluation | `O(R · K)` for `R` rules with `K` conditions | `O(1)` extra |
| Graph BFS | `O(V_g + E_g)` | `O(V_g)` |
| Layered layout | `O(S · (V_g + E_g log V_g))` for `S` sweeps (sorting inside layers) | `O(V_g + E_g)` |
