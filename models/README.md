# TypeBoard trained model artifacts

This directory holds the locally trained next-word prediction ANN and its
metadata. The bundled files were produced **from this repository's corpus**
using the from-scratch NumPy implementation in `ai/`. The corpus is the
hand-written educational starter corpus plus one user-supplied practice
sentence repeated 30 times in a clearly labelled section (see
`data/corpus.txt`) so the small model can learn that specific word chain.

## Files

| File | Purpose |
| --- | --- |
| `model_weights.txt` | **Canonical weights file.** UTF-8 plain text containing all five parameter arrays (`E`, `W1`, `b1`, `W2`, `b2`) as whitespace-separated decimal numbers in labelled sections. Transportable with no binary dependency. |
| `model_meta.json` | Versioned JSON metadata: dimensions, vocabulary, tokenizer description, hyperparameters, training/validation history, metrics, and corpus provenance. |
| `.gitkeep` | Keeps this directory present in fresh checkouts. |
| `README.md` | This documentation. |

`model_weights.txt` and `model_meta.json` must be kept together as a pair. Both
are written atomically by the trainer; copy both when moving the model to
another machine (for example into the user model directory under
`%LOCALAPPDATA%\TypeBoard\models`).

Legacy `model.npz` weights are still accepted by `ai.load_model(...)` and as a
fallback in `ai.load_model_from_dir(...)`, but new training runs write the
plain-text weights file. To intentionally export a legacy binary archive, pass
a weights path ending in `.npz` to `save_model`/`save_weights`.

## Plain-text weights format (`model_weights.txt`)

```text
# TypeBoard ANN plain-text weights file
# format_version: 1
# array_order: E W1 b1 W2 b2

[E]
shape 325 32
<325 rows of 32 numbers>

[W1]
shape 96 96
...
```

- `shape` lines give the original NumPy shape of each section; 1-D vectors are
  written one value per line.
- Values are written with `%.17g`, enough to round-trip IEEE-754 float64.
- The loader validates the format version, required sections, shapes, numeric
  values, and finiteness, then cross-checks every shape against
  `model_meta.json` dimensions and schema version.
- The file is read-only data: nothing in it is executed during loading.

## Current bundled model

Trained by `python -m ai` using the defaults in `config.json` and the
bundled corpus `data/corpus.txt`.

| Property | Value |
| --- | --- |
| Model version / schema | `1.0.0` / `schema_version = 1` |
| Architecture | `embedding-concat-relu-softmax` (feed-forward ANN, NumPy only) |
| Context length | 3 tokens |
| Embedding dimension | 32 |
| Hidden layer | 96 units, ReLU |
| Parameters | 51,237 |
| Vocabulary size | 325 (including `<PAD>`, `<UNK>`, `<BOS>`) |
| Training / validation examples | 2,491 / 194 word-target examples |
| Corpus sentences | 358 total: 325 training / 33 validation (90/10 sentence-level split, seed 42); all 30 copies of the repeated practice sentence are in training, validation contains only unseen unique sentences |
| Batch size / learning rate / epochs | 64 / 0.001 / 20 |
| Optimizer | Manual Adam with bias correction |
| Final training loss | 1.6219 |
| Final validation loss | 4.0213 |
| Best validation loss | 3.8204 (epoch 13) |
| Validation top-1 / top-3 accuracy | 24.23% / 40.72% |
| Validation perplexity | 55.77 |

These numbers are the real metrics recorded in `model_meta.json` for the
bundled files. They are intentionally modest: the starter corpus is small,
hand-written for education, and **does not provide production-level language
prediction quality**. Validation metrics are measured only on unseen unique
sentences; exact duplicate practice sentences are kept out of validation to
avoid inflated leakage scores. The repeated practice sentence is deliberately
memorized rather than evidence of general language ability. Training on a
larger user-imported plain-text corpus is expected to improve suggestions;
retrain after changing the corpus or the context length.

With the bundled model, typing `Sir` and continuing the practice sentence
predicts every following word as top-1 with high confidence; from an empty
prompt `sir` is third (after `i` and `the`) because those are the most common
sentence openers in the broader corpus.

## Retraining

From the project root:

```bash
python -m ai
```

Optional arguments:

```bash
python -m ai --corpus path/to/corpus.txt --models-dir path/to/models --epochs 25
```

The trainer prints per-epoch training/validation loss and top-1/top-3 accuracy
and writes `model_weights.txt` + `model_meta.json` to `models/` (or
`--models-dir`). Programmatic use:

```python
from ai import Trainer, load_default_training_config, load_model_from_dir

trainer = Trainer(load_default_training_config())
result = trainer.train(save=True, models_dir="models")
print(result.metrics)

predictor = load_model_from_dir("models", top_k=3)
for item in predictor.predict("I will"):
    print(item.word, item.probability)
```

## Corpus provenance and limitations

- `data/corpus.txt` is an original, hand-written educational starter corpus
  created for this project (no downloaded or copyrighted text), plus a
  user-supplied practice sentence repeated under its own labelled section.
  Its header comments describe its provenance and scope.
- Predictions are only as broad as the corpus vocabulary. Unknown words map to
  `<UNK>`, and suggestions are filtered to vocabulary word tokens (never
  `<PAD>`, `<UNK>`, `<BOS>`, or punctuation).
- The model is trained locally on CPU; no personal text is collected or
  transmitted by the trainer or predictor.
