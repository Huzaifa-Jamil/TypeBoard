# TypeBoard

**TypeBoard: An Intelligent Text Input System with Next-Word Prediction and Abusive Language Detection**

TypeBoard is an offline Windows desktop simulation of an intelligent keyboard. It combines a custom on-screen QWERTY keyboard, a from-scratch feed-forward Artificial Neural Network (ANN) for next-word prediction, and a JSON-driven Knowledge-Based Expert System (KBES) with an IF–THEN rule engine, explanation path, and knowledge-graph visualisation.

> **Educational prototype.** TypeBoard was built for a university AI laboratory / semester project. It is **not** a production-grade language model or moderation system. Its bundled corpus is small and hand-written, its lexicon is a modest editable seed list, and the system does not truly understand context, sarcasm, quotation, reclaimed language, or languages other than English.

---

## 1. Features at a glance

| Area | What TypeBoard provides |
| --- | --- |
| Smart keyboard | Composable text area, on-screen QWERTY keys (letters, Space, Backspace, Enter, basic punctuation), physical keyboard input, top-3 next-word suggestions, Clear/Undo/Check Message/Send controls. |
| Next-word ANN | Feed-forward neural language model implemented from scratch with NumPy: context token IDs → learned embeddings → concatenated embeddings → hidden ReLU layer → softmax over the vocabulary. Manual backpropagation, manual Adam optimizer, deterministic splits, top-k ranking. |
| Model persistence | Canonical **plain-text** weights file `models/model_weights.txt` (UTF-8, transportable) plus `models/model_meta.json` (versioned metadata, vocabulary, hyperparameters, history, metrics). |
| Abusive-language KBES | Human-editable `data/knowledge_base.json` with categories, lexicon terms/phrases, explicit IF–THEN rules, priorities, actions, and explanations. Whole-word/phrase trie matcher, safe condition evaluator (no `eval()`), deterministic conflict resolution, reasoning path, redaction helper. |
| Knowledge graph | Real directed graph generated from the loaded JSON (adjacency lists, 67 nodes / 118 edges for the bundled knowledge base), custom BFS, custom layered layout with barycenter alignment, and a Tkinter Canvas renderer with zoom/fit/selection/highlighting. |
| Data | Bundled starter corpus (`data/corpus.txt`), curated seed dictionary (`data/dictionary.txt`), and seed knowledge base (`data/knowledge_base.json`). |
| Persistence & paths | Bundled read-only defaults are separated from writable per-user files under `%LOCALAPPDATA%\TypeBoard` (override with `TYPEBOARD_USER_DIR`). Works from source and when frozen with PyInstaller (`sys._MEIPASS`). |
| Local-first | No internet connection, accounts, API keys, telemetry, or network calls at runtime. User messages are never logged or transmitted. |
| Packaging | Reproducible `TypeBoard.spec` (one-file windowed exe) and `tools/build_windows.py` (one-file + portable folder), plus `tools/build_windows.bat`. |
| Testing | Offline `unittest` suite (13 modules, 248 tests, including GUI smoke and packaging checks), data/model consistency validator, and model evaluation tool. |

---

## 2. Screens and how to use the app

The main window (Tkinter/ttk) is organised into five functional tabs. A status area shows loading errors and training progress without exposing Python tracebacks.

### 2.1 Smart Keyboard

1. Type in the composition area using the **on-screen QWERTY keyboard** or your physical keyboard while the text area is focused.
2. The **top three next-word predictions** refresh after text changes. Predictions are produced by the loaded ANN, filtered so that special tokens (`<PAD>`, `<UNK>`, `<BOS>`) and punctuation are never suggested.
3. Clicking a suggestion inserts the word with correct spacing and punctuation handling.
4. Use **Clear**, **Undo** (when available), **Check Message**, and **Send / Accept Message**.
   - **Check Message** runs the expert system and displays the decision (`ALLOW`, `WARN`, or `BLOCK`), category, severity, matched phrase/term (with a redacted display option), fired rule ID, and a human-readable explanation.
   - A **BLOCK** decision is never accepted as safe. Moderation never prevents you from editing or deleting your own text.
5. Example predictions from the bundled model:

   | Context typed | Top-3 predictions (probability) |
   | --- | --- |
   | *(empty)* | `i` 0.2189, `the` 0.2110, `sir` 0.1052 |
   | `Sir` | `rasool` 0.9919, `me` 0.0012, `do` 0.0005 |
   | `Sir rasool` | `baksh` 0.9987, `you` 0.0003, `a` 0.0003 |
   | `I will` | `be` 0.1708, `see` 0.1356, `send` 0.1235 |
   | `Thank you` | `for` 0.4706, `have` 0.0696, `please` 0.0343 |
   | `Please send me the` | `latest` 0.2772, `weekend` 0.0501, `movie` 0.0426 |

### 2.2 Knowledge Base Graph

- Renders the **actual graph built from the loaded knowledge-base JSON** on a Tkinter Canvas: input, normalization, lexicon terms/phrases, categories, IF–THEN rules, inference, and `ALLOW`/`WARN`/`BLOCK` decision nodes, with directed labelled edges.
- Controls: **Fit to View**, zoom in/out, scrolling for graphs larger than the viewport, and node selection to show node details/metadata.
- After a message is analysed, the nodes and edges on its reasoning path are highlighted and the explanation path is shown, for example:

  `Input Message → Normalization → Matched 'i will kill you' → Threat → R001 (Threat language block) → Inference → BLOCK`

- Node types are distinguished by shape and label as well as colour (a legend is provided), and the graph is rebuilt whenever the knowledge base is reloaded.

### 2.3 Expert System / Rule Explorer

- Shows categories, lexicon terms, and IF–THEN rules in readable tables/panels.
- Clearly separates three things: **facts** (what was observed), **rules** (IF–THEN statements evaluated over facts), and the final **decision**.
- Shows which rule fired for the most recent message and why (priority, conditions, action, explanation, fired rule list, facts, matched terms, and reasoning path).
- **Reload** re-reads your editable copy after you edit the JSON. A malformed edit never crashes the app and never discards the previously working knowledge base; you see a helpful validation error with the JSON line/column or field path. **Restore Defaults** copies the bundled seed back into your user file and reloads it.

### 2.4 ANN Training and Evaluation

- Displays whether a trained model is loaded, plus vocabulary size, context length, epochs, training/validation loss, top-1 accuracy, top-3 accuracy, and perplexity from `model_meta.json`.
- **Train / Re-train** runs training in a **worker thread** so the GUI stays responsive. Epoch progress (loss and accuracy) is marshalled safely to Tkinter via `after()` / a thread-safe queue. The newly saved model is reloaded as the active predictor when training finishes.
- Current **bundled model status**: trained and loadable (`models/model_weights.txt` + `models/model_meta.json`). If model files are missing or corrupt, the app shows a friendly message and offers training instead of crashing.
- **Import Training Text** (documented workflow below) copies a user-supplied UTF-8 plain-text corpus into the writable user directory so it can be selected for retraining.

### 2.5 Settings / About

- Adjust **context length** (safe range 1–8, default 3), **top-k suggestion count** (1–10, default 3), and **moderation severity thresholds** (`warn_min_severity`, `block_min_severity`, each 1–5, default 1 and 4, with `warn ≤ block`).
- Settings are saved to `%LOCALAPPDATA%\TypeBoard\settings.json`. Invalid or corrupt settings files fall back to safe defaults instead of crashing.
- Explains that all text processing is local, and shows the project name, version (`1.0.0`), educational-prototype limitations, and instructions for safely editing local data files.
- Changing `context_length` affects the hyperparameters used for the *next* training run; retrain the model after changing it. The bundled model itself was trained with context length 3.

---

## 3. System requirements

| Item | Requirement |
| --- | --- |
| Operating system | Windows 10 or Windows 11, 64-bit (primary target). The Python code and tests also run on other platforms, but the build scripts produce Windows executables. |
| CPU | Any x86-64 CPU; training and inference are CPU-only. No GPU is required or used. |
| Python (source run / build) | Python 3.9+ for the build script; **Python 3.11 or 3.12 recommended** (developed and tested with Python 3.11.9). Tkinter must be available (included with the python.org Windows installer). |
| Runtime Python packages | NumPy (`numpy>=1.24,<3`) only. |
| Build-only package | PyInstaller (`pyinstaller>=6.0`), installed via `requirements.txt`; not needed to run from source. |
| Disk / network | Small (< 10 MB source + data + model); no internet connection is needed at runtime. `pip install` needs internet or a local wheel cache only when dependencies are not already installed. |
| Git | Not required. TypeBoard never runs Git commands and does not need a repository. |

---

## 4. Install and run from source

From the project root (`TypeBoard/`):

```powershell
python -m pip install -r requirements.txt
python main.py
```

`requirements.txt` contains `numpy>=1.24,<3` for runtime and `pyinstaller>=6.0` for building the executable. If you only want to run from source, installing just NumPy is sufficient:

```powershell
python -m pip install "numpy>=1.24,<3"
python main.py
```

The bundled `models/model_weights.txt` and `models/model_meta.json` are already present, so no training is required for a first run.

Optional environment variables:

| Variable | Effect |
| --- | --- |
| `TYPEBOARD_USER_DIR` | Overrides the per-user writable data directory (useful for portable runs and tests). |
| `PYTHON` | Used by `tools\build_windows.bat` to choose the Python interpreter, e.g. `set PYTHON=py -3.11`. |

---

## 5. Project layout

```text
TypeBoard/
├── main.py                      # GUI entry point (run from source)
├── app/                         # Desktop application layer
│   ├── application.py, theme.py, widgets/   # Tkinter UI, tabs, canvas renderer
│   ├── paths.py, settings.py                # User/bundle path resolution, settings
│   ├── logging_setup.py                     # Local file logging (no message content)
│   ├── model_service.py                     # Defensive model load/predict/train/import facade
│   └── knowledge_service.py                 # KB load/reload/fallback/analyse/graph facade
├── ai/                          # From-scratch ANN package (NumPy only)
├── expert_system/               # Normalizer, trie matcher, KB, facts, engine, result, graph
├── data/                        # corpus.txt, dictionary.txt, knowledge_base.json
├── models/                      # model_weights.txt, model_meta.json, README.md
├── tests/                       # Offline unittest modules
├── tools/                       # train_model.py, evaluate_model.py, validate_data.py, build_windows.py/.bat
├── docs/                        # ARCHITECTURE, ALGORITHMS, VIVA_NOTES, TEST_REPORT
├── config.json                  # Default hyperparameters and settings ranges
├── requirements.txt
└── TypeBoard.spec               # PyInstaller one-file windowed spec
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for component responsibilities, data-flow diagrams, path handling, and the threading model.

---

## 6. Bundled data and its provenance

| File | Role | Current content |
| --- | --- | --- |
| `data/corpus.txt` | Sentence corpus used to train/evaluate the ANN. A dictionary is not a language model; the ANN learns from sentences. | Hand-written educational sentences plus one user-supplied practice sentence repeated 30 times under its own labelled section. 358 sentences, 3,484 tokens. |
| `data/dictionary.txt` | Curated seed list of common English words for vocabulary display/unknown-word reference and future autocomplete. Not used as training sentences. | 563 unique normalized single words. |
| `data/knowledge_base.json` | The single source of truth for the abusive-language expert system. | Schema version 1, 5 categories, 49 terms/phrases, 7 rules. |
| `models/model_weights.txt` | Trained ANN weights in a transportable UTF-8 plain-text format. | Sections `E`, `W1`, `b1`, `W2`, `b2` (51,237 parameters). |
| `models/model_meta.json` | Versioned model metadata. | Dimensions, special tokens, tokenizer description, vocabulary, token counts, hyperparameters, metrics, history, corpus provenance. |

Corpus notes:

- The corpus contains only original hand-written educational sentences plus the clearly marked repeated practice sentence; no copyrighted text or downloaded corpus is bundled.
- The repeated practice sentence is intentionally included so the tiny model can learn that word chain. Validation contains only unseen unique sentences, so its accuracy is not inflated by those repeats.
- Unknown words are mapped to `<UNK>`; targets that would be `<UNK>` or non-word tokens are skipped when building training examples, so the model is trained to predict words only.

You can edit `data/` files, but the app reads your **user copies** under `%LOCALAPPDATA%\TypeBoard\data\` (created on first launch). To change the data seen by the app, edit the user copy (or use the app's restore/import controls). When running the training tool from the command line you can also pass any corpus path directly.

---

## 7. Next-word prediction ANN

### 7.1 Architecture

```text
context token IDs (B, 3)
  → learned embedding lookup E[ids]            (B, 3, 32)
  → concatenate embeddings                      (B, 96)
  → Dense + ReLU hidden layer                   (B, 96)
  → Dense output logits + softmax               (B, V=325)
  → next-token probability distribution
```

- Implemented entirely in our own code with NumPy used only for arrays and numerical operations (`ai/neural_network.py`, `ai/optimizer.py`, `ai/trainer.py`, `ai/metrics.py`, `ai/predictor.py`, `ai/tokenizer.py`, `ai/vocabulary.py`, `ai/dataset.py`).
- No TensorFlow, Keras, PyTorch, scikit-learn, transformers, pretrained embeddings, or pretrained language models are used.
- Manual forward pass, numerically stable softmax/log-softmax, mean categorical cross-entropy, analytic backpropagation (including embedding gradient accumulation with `np.add.at` for repeated token IDs), and a manual Adam optimizer with bias correction.
- Sentence-level train/validation split with fixed seed 42 and vocabulary built only from training sentences to avoid validation leakage. Exact duplicate sentences that appear in both splits are moved to training when unique unseen validation sentences remain.

### 7.2 Bundled model metrics

Real metrics from `models/model_meta.json` (`python tools/evaluate_model.py` recomputes and matches them):

| Metric | Value |
| --- | --- |
| Architecture / version / schema | `embedding-concat-relu-softmax` / `1.0.0` / `1` |
| Context length / embedding / hidden | 3 / 32 / 96 (ReLU) |
| Parameters | 51,237 |
| Vocabulary size | 325 (including `<PAD>`, `<UNK>`, `<BOS>`) |
| Training / validation examples | 2,491 / 194 (358 sentences: 325 train / 33 validation) |
| Batch size / learning rate / epochs | 64 / 0.001 / 20 |
| Optimizer | Manual Adam (β₁ = 0.9, β₂ = 0.999, ε = 1e-8) |
| Final training loss | 1.6219 |
| Final validation loss | 4.0213 |
| Best validation loss | 3.8204 (epoch 13) |
| Validation top-1 accuracy | 24.23% |
| Validation top-3 accuracy | 40.72% |
| Validation perplexity (exp of final val loss) | 55.77 |
| Training duration (recorded run) | 5.98 s on CPU |

These numbers are modest by design: the corpus is tiny and the validation split contains only unseen unique sentences. Training loss keeps falling after epoch 13 while validation loss rises (overfitting); the shipped model is the final epoch-20 model, not the best-validation checkpoint. The repeated practice sentence (`Sir rasool baksh ...`) is learned almost perfectly because it appears 30 times in training, which is memorisation, not general language understanding.

### 7.3 Train / retrain

From the project root:

```powershell
# Train with config.json defaults and save models/model_weights.txt + model_meta.json
python -m ai

# Equivalent tool with extra options
python tools/train_model.py
python tools/train_model.py --corpus path\to\corpus.txt --models-dir path\to\models --epochs 25 --quiet
```

- `tools/train_model.py` accepts `--corpus PATH`, `--models-dir PATH`, `--config PATH`, `--epochs N`, and `--quiet`.
- Training prints per-epoch training/validation loss and top-1/top-3 accuracy, then a summary.
- `config.json` holds the hyperparameters (`model.context_length`, `embedding_dim`, `hidden_dim`, `batch_size`, `learning_rate`, `epochs`, `min_frequency`, `validation_fraction`, `seed`).
- Weights are written as **plain text** (`model_weights.txt`, one `[SECTION]` + `shape ...` block per array, 17 significant digits, validated on load) plus `model_meta.json`. Both files are written atomically and must be kept together. Legacy `.npz` weights are still accepted for backward compatibility.
- From the GUI, use **ANN Training and Evaluation → Train / Re-train**; training runs in a worker thread and reloads the new user model when done.
- Retrain after changing the corpus, `context_length`, or other model hyperparameters. Changing context length in Settings affects the next training run; the bundled model remains context length 3 until retrained.

### 7.4 Evaluate the saved model

```powershell
python tools/evaluate_model.py
python tools/evaluate_model.py --models-dir models --corpus data/corpus.txt
```

The tool loads `model_weights.txt` + `model_meta.json`, rebuilds the deterministic validation split from the corpus with the same rules as the trainer, evaluates the saved model with top-k ranking that excludes special tokens, and prints computed metrics side by side with the metadata values. It returns a non-zero exit code with a clear message if the model or corpus is missing, corrupt, or incompatible.

### 7.5 Import a larger training corpus (documented workflow)

TypeBoard ships with a small starter corpus. To train on your own plain-text corpus:

1. Prepare a UTF-8 `.txt` file with one or more sentences per line. Lines starting with `#` are comments and are ignored. Sentence-ending punctuation (`.`, `!`, `?`) splits sentences.
2. Import it through the app's **Import Training Text** control. `app.model_service.ModelService.import_corpus(source_path)` validates that the file is UTF-8 text with usable content, sanitises the filename, copies it into `%LOCALAPPDATA%\TypeBoard\corpus\imported\`, and returns the stored path. Select it in the ANN Training tab before retraining.
3. Or do it from Python / command line:

   ```powershell
   python tools/train_model.py --corpus path\to\my_corpus.txt --models-dir path\to\output_models
   ```

   If you train into your user model directory (`%LOCALAPPDATA%\TypeBoard\models`), the app prefers that model on next launch; otherwise use the **Import Training Text** control and retrain from the GUI.

Larger, more varied text is expected to improve predictions; no downloaded corpus is required.

---

## 8. Abusive-language expert system

### 8.1 How a message is analysed

The expert system (`expert_system/`) is a genuine rule-based system driven by `knowledge_base.json`, not a machine-learning classifier and not scattered `if word in text` checks in the GUI:

1. **Input** — the original message is preserved for display.
2. **Normalization** (`normalizer.py`) — Unicode NFKC, case folding, apostrophe removal (`you're` → `youre`), whitespace collapsing, configured leet-speak character map (`sh1t` → `shit`), configured separator-obfuscation collapsing for single-character runs (`s.h.i.t` → `shit`), tokenization on Unicode word characters, and optional collapsing of long repeated character runs (`shiiit` → `shit`, with a retained secondary form so `helll` also matches `hell`).
3. **Matching** (`matcher.py`) — a hand-built token **trie** matches configured words and multi-word phrases only on whole token boundaries. `"ass"` matches the word `ass` but never `class`, `pass`, `shell`, or `gentleman`. All matches and occurrence counts are retained.
4. **Fact extraction** (`facts.py`) — derives facts such as `matched_count`, `matched_terms`, `matched_phrases`, `matched_occurrences`, `has_match`, `category_detected`, `category_count`, `primary_category`, `severity_detected`, `max_severity`. Categories are ordered by severity.
5. **Rule evaluation** — every explicit IF–THEN rule whose conditions all hold is collected. Conditions are evaluated by a small safe evaluator (`contains`, `not_contains`, `==`, `!=`, `>`, `>=`, `<`, `<=`, `in`, `not_in`); no Python `eval()` or arbitrary expression execution is ever used, and unknown facts/operators or type mismatches simply evaluate to `False`.
6. **Conflict resolution** — fired rules are sorted by `(-priority, -ACTION_RANK, rule_id)` where `ALLOW < WARN < BLOCK`. The highest-priority **substantive** (non-`ALLOW`) rule wins; a general `ALLOW` rule can never override a specific `WARN`/`BLOCK` rule.
7. **Severity policy** — `warn_min_severity` and `block_min_severity` (defaults 1 and 4, valid 1–5 with warn ≤ block) produce a policy decision from the highest detected category severity. The final decision is the more protective of the rule decision and the policy decision: policy may escalate (`WARN → BLOCK`) but can never downgrade a rule's `BLOCK` (or `WARN`).
8. **Explanation & reasoning path** — the result includes decision, primary category, severity, matched terms/phrases, fired rule IDs (ordered), the selected rule, explanation text, normalized text, extracted facts, and an ordered reasoning path of graph node IDs that is validated against the graph.

Public API: `expert_system.analyze_message(message)` or `InferenceEngine(...).analyze_message(message) -> ModerationResult`.

### 8.2 Bundled seed categories and rules

The seed knowledge base is deliberately small and educational. It contains **no identity-based slurs** by default; the schema is extensible so a reviewer can add entries.

| Category | Severity | Default action | Terms | Example triggers |
| --- | --- | --- | --- | --- |
| `profanity` | 1 | WARN | 8 | `damn`, `hell`, `shit`, … |
| `insult` | 2 | WARN | 16 | `idiot`, `stupid`, `shut up`, `you are an idiot`, … |
| `unsafe_phrase` | 3 | BLOCK | 6 | `kill yourself`, `go die`, `go to hell`, … |
| `harassment` | 4 | BLOCK | 9 | `nobody likes you`, `you are pathetic`, … |
| `threat` | 5 | BLOCK | 10 | `i will kill you`, `i am going to kill you`, … |

| Rule | Priority | IF (all conditions ANDed) | THEN | Notes |
| --- | --- | --- | --- | --- |
| `R001` | 100 | `category_detected contains 'threat'` | BLOCK | Threat language block |
| `R002` | 95 | `category_detected contains 'unsafe_phrase'` | BLOCK | Unsafe abusive phrase block |
| `R003` | 90 | `category_detected contains 'harassment'` | BLOCK | Targeted harassment block |
| `R006` | 80 | `category_detected contains 'insult'` **and** `category_detected contains 'profanity'` | WARN | Combined insult + profanity warning |
| `R004` | 70 | `category_detected contains 'insult'` | WARN | Personal insult warning |
| `R005` | 60 | `category_detected contains 'profanity'` | WARN | Profanity warning |
| `R900` | 1 | `matched_count == 0` | ALLOW | Default allow (never overrides a substantive rule) |

Worked examples with the bundled KB:

| Message | Decision | Primary category | Selected rule | Fired rules |
| --- | --- | --- | --- | --- |
| `Have a wonderful day!` | ALLOW | — | R900 | R900 |
| `What the hell is this?` | WARN | profanity (1) | R005 | R005 |
| `sh1t` / `s.h.i.t` | WARN | profanity (1) | R005 | R005 |
| `You are an idiot` | WARN | insult (2) | R004 | R004 |
| `You are an idiot and full of crap.` | WARN | insult (2) | R006 | R006, R004, R005 |
| `I will kill you` | BLOCK | threat (5) | R001 | R001 |
| `I will kill you and you are an idiot` | BLOCK | threat (5) | R001 | R001, R004 |
| `Nobody likes you` | BLOCK | harassment (4) | R003 | R003 |
| `Go to hell` | BLOCK | unsafe_phrase (3) | R002 | R002, R005 |

### 8.3 Editing the JSON knowledge base safely

1. Run TypeBoard once (or let `app.paths.ensure_user_directories` run) so the bundled defaults are copied to `%LOCALAPPDATA%\TypeBoard\data\knowledge_base.json`.
2. Close the file in any editor that might lock it, then edit the **user copy** (do not edit inside the one-file `.exe` or its temporary extraction directory).
3. Save as UTF-8 JSON and click **Reload** in the Expert System tab (or use `KnowledgeService.reload()`).
4. Validation is strict and reports helpful errors. On any error during reload, the previously working knowledge base, matcher, engine, graph, and layout stay active and an error banner is shown. On first load, if the user file is broken, the service falls back to the read-only bundled default with a warning. **Restore Defaults** copies the bundled file over the user copy and reloads.

What validation checks include: schema version 1; unique non-empty category IDs; severity 1–5; default action in `ALLOW`/`WARN`/`BLOCK`; non-empty normalized terms with no duplicate normalized term across categories; unique rule IDs; integer priorities; valid actions; non-empty explanations; valid fact/operator/value types; category references in `category_detected`/`categories_detected` conditions must exist; allowed normalization settings only.

Top-level JSON shape:

```json
{
  "schema_version": 1,
  "name": "TypeBoard Starter Knowledge Base",
  "description": "…",
  "normalization": {
    "leet_map": {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"},
    "collapse_repeated_chars": true,
    "collapse_min_run": 3,
    "strip_separator_obfuscation": true,
    "separator_chars": ".-_*"
  },
  "categories": [
    {"id": "profanity", "label": "Profanity", "description": "…", "severity": 1, "default_action": "WARN", "terms": ["damn", "hell"]}
  ],
  "rules": [
    {"id": "R001", "name": "Threat language block", "priority": 100,
     "conditions": [{"fact": "category_detected", "operator": "contains", "value": "threat"}],
     "action": "BLOCK", "explanation": "…"}
  ]
}
```

Supported facts: `category_detected`, `categories_detected` (alias), `category_count`, `primary_category`, `matched_count`, `matched_terms`, `matched_phrases`, `matched_occurrences`, `severity_detected`, `max_severity` (alias), `has_match`. Supported operators: `contains`, `not_contains`, `==`, `!=`, `>`, `>=`, `<`, `<=`, `in`, `not_in`.

**Redaction.** `ModerationResult` keeps both raw matched terms and `redacted_terms` / `redacted_matched_term` (`shit` → `s***`) so the GUI can display a safer masked phrase without altering the original message.

---

## 9. Knowledge graph

The **Knowledge Base Graph** tab visualises a real `KnowledgeGraph` object (`expert_system/knowledge_graph.py`) built from the loaded KB JSON — never a pasted image:

- **Nodes** have stable IDs, types, labels, and metadata. Bundled counts: input 1, normalization 1, term 49, category 5, rule 7, inference 1, decision 3 = **67 nodes**.
- **Edges** are directed and labelled (`may match`, `belongs to`, `triggers when '…' detected`, `fires with priority N`, `derives ALLOW/WARN/BLOCK`, etc.) = **118 edges**. Categories/rules/terms change automatically when the KB is edited and reloaded.
- **Graph structure**: nodes dict plus outgoing and incoming adjacency lists, duplicate-node and duplicate-edge detection, endpoint checks, and `validate()`.
- **Traversal**: our own breadth-first search (`bfs(start, target)` returns the shortest directed path or `[]` when unreachable; `bfs(start)` returns BFS visitation order). `neighbors()`, `shortest_path()`, `reachable_from()` are included. `validate_reasoning_path(graph, path)` checks every node and directed edge in an engine reasoning path.
- **Layout**: our own deterministic layered hierarchical layout (`compute_layout`): seven columns in the order input → normalization → term → category → rule → inference → decision, fixed node pitch so nodes in a layer never overlap, and barycenter sweeps that align nodes with their neighbours in adjacent layers. Bundled layout bounds are 1,850 × 2,912 px.
- **Canvas navigation**: zoom, fit-to-view, scrolling, node selection/details, and reasoning-path highlighting are rendered with Tkinter Canvas primitives — no NetworkX or Graphviz.

Example reasoning path for `"I will kill you"` (validated against graph edges):

```text
input → normalization → term:i_will_kill_you → category:threat → rule:R001 → inference → decision:BLOCK
```

BFS returns `['input', 'normalization', 'inference', 'decision:BLOCK']` for `input → decision:BLOCK`, because the graph also has an edge `normalization → inference` (the inference stage evaluates facts even without a lexicon match). The engine's explicit reasoning path above is the longer evidence-specific path and is valid under `validate_reasoning_path`.

---

## 10. Tests and data validation

All checks are offline and use Python's `unittest`:

```powershell
# Full test suite
python -m unittest discover -s tests

# The two QA suites added for data validation and paths/settings
python -m unittest tests.test_data_validation tests.test_app_paths_settings -v

# Static-consistency check of config, corpus, dictionary, knowledge base, graph, model files
python tools/validate_data.py

# Recompute held-out model metrics and compare with model_meta.json
python tools/evaluate_model.py
```

**248 unit tests pass** and `validate_data.py` reports **62 checks passed, 0 failed**. See [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md) for exact commands, per-module counts, environment details, metrics, the small expert-system labeled-set evaluation, graph/BFS results, and the executable smoke verification results.

---

## 11. Building the Windows executable

Build on 64-bit Windows with Python 3.11 or 3.12 and Tkinter available. From the project root:

### Quick path (recommended)

```bat
tools\build_windows.bat
```

The batch wrapper checks Python, installs `requirements.txt` (NumPy + PyInstaller) if needed, trains the ANN if model files are missing, runs `tools\validate_data.py`, runs the unit test suite, then calls `tools\build_windows.py --skip-validation --skip-tests` to build and publish the executables. Set `PYTHON` first to use a specific interpreter:

```bat
set PYTHON=py -3.11
tools\build_windows.bat
```

### Direct Python build

```powershell
python -m pip install -r requirements.txt
python tools\build_windows.py
```

`tools/build_windows.py` performs seven steps:

1. Verify Windows, 64-bit Python, Python ≥ 3.9 (warns outside 3.10–3.12), and required project files (`main.py`, `TypeBoard.spec`, `config.json`, data files).
2. Ensure `numpy` and `PyInstaller` are importable (runs `pip install -r requirements.txt` if missing; `--no-install` forbids that).
3. Train the model into `models/` if `model_weights.txt` or `model_meta.json` is missing (or when `--force-train` is given).
4. Run `tools/validate_data.py`.
5. Run `python -m unittest discover -s tests`.
6. Build the **one-file windowed** executable from `TypeBoard.spec` using isolated build directories under `build/` (so `build/TypeBoard.spec` written by the onedir CLI build cannot overwrite the project spec).
7. Build the **one-folder ("portable")** windowed distribution with PyInstaller's CLI (`--onedir --windowed --name TypeBoard`, same bundled `data/`, `models/`, `config.json`), then publish:

```text
release/
├── TypeBoard.exe                 # standalone one-file windowed executable
└── TypeBoard_Portable/
    ├── TypeBoard.exe             # portable folder entry point
    └── _internal/...             # PyInstaller 6 runtime files (Tcl/Tk, NumPy, data, models, config)
```

Options: `--skip-tests`, `--skip-validation`, `--force-train`, `--no-install`, `--clean` (delete `build/` first). The script never runs Git. PyInstaller is invoked as `sys.executable -m PyInstaller`, so the same interpreter that runs the script builds the executable.

Bundled resources inside the executable: `data/` (corpus, dictionary, knowledge base), `models/` (model metadata + plain-text weights), and `config.json`. Writable user files are **not** bundled; at runtime they live under `%LOCALAPPDATA%\TypeBoard` (or `TYPEBOARD_USER_DIR`). The one-file executable extracts to PyInstaller's temporary directory and never writes there; `app.paths.bundle_dir()` reads bundled files from `sys._MEIPASS` when frozen.

**Verification status.** See [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md) for whether the executable was actually built and smoke-tested in this workspace, plus the manual smoke-test checklist for both executables.

---

## 12. Offline, privacy, and user data

- **No network**: TypeBoard makes no runtime network requests, calls no APIs, and needs no accounts or keys. Pip is only invoked by the build scripts when build/runtime dependencies are missing, and only during development/build.
- **No telemetry / no message collection**: user-typed messages are processed in memory locally. The log file records operational events (model loaded, KB reload failed, training failed) without message content.
- **User data** (`%LOCALAPPDATA%\TypeBoard\` by default; override with `TYPEBOARD_USER_DIR`):

  | Path | Purpose |
  | --- | --- |
  | `settings.json` | User-adjustable settings (`context_length`, `top_k`, `warn_min_severity`, `block_min_severity`). |
  | `data\corpus.txt`, `data\dictionary.txt`, `data\knowledge_base.json` | Writable copies of bundled defaults, created on first launch only if absent; never overwritten automatically. |
  | `corpus\imported\` | User-imported UTF-8 corpora, copied with sanitised filenames. |
  | `models\` | Models retrained from the app (model lookup checks user models first, then bundled models). |
  | `logs\typeboard.log` | Local diagnostic log. |

- **Bundle** (read-only): source project root, or `sys._MEIPASS` when frozen. Bundled `data/`, `models/`, and `config.json` are never modified.
- **Corrupt or missing files** are handled gracefully: settings fall back to safe defaults, a missing/corrupt user knowledge base falls back to the bundled default on first load, a malformed KB edit preserves the previous working state, and missing/corrupt models produce a friendly message with a retrain option. Invalid model directories are skipped in favour of the next candidate (with a warning).

---

## 13. Limitations and future improvements

**Known limitations**

- **Small, hand-written corpus.** The ANN has a 325-token vocabulary and 51,237 parameters. Its held-out top-1/top-3 accuracy (24.23% / 40.72%) reflects the tiny corpus and cannot generalise broadly. It only predicts words it has seen in training (unknown words become `<UNK>`) and only within a 3-token context window. The repeated practice sentence is memorised, not understood.
- **Feed-forward context model.** The architecture is a fixed-window feed-forward network, not a recurrent or transformer model, so it cannot capture long-range dependencies.
- **Rule-based moderation cannot understand meaning.** Quotation, sarcasm, jokes, reclaimed language, negation, context, and multilingual text are not understood. Only configured terms/phrases and a limited set of obfuscations (leet characters, repeated letters, simple single-character separators) are detected. Rearranged or unlisted variants will be missed.
- **Conservative obfuscation handling.** The leet map operates character-by-character and repeated-character collapsing can occasionally map an unusual elongated word onto a configured term. The seed list intentionally avoids ambiguous short substrings; whole-token matching prevents `ass` matching inside `class`, but Unicode confusables/homoglyphs are not handled beyond NFKC.
- **Seed lexicon is not production moderation.** It is modest, contains no identity-based slurs by default, and has only 5 categories and 7 rules. Real moderation requires a reviewed taxonomy, policy governance, and appeal processes.
- **Threshold policy is severity-based only.** Policy thresholds can escalate or leave rule outcomes unchanged but never downgrade a rule; this is intentional for safety, not a general policy language.
- **No saved chat history or system-wide keyboard hook.** TypeBoard is a desktop keyboard simulator, not a Windows IME/keyboard driver.
- **Model checkpoint choice.** The trainer saves the final-epoch model (epoch 20), not the best-validation checkpoint (epoch 13), so the shipped validation loss (4.0213) is higher than the best observed (3.8204). Early stopping / checkpoint selection would be a straightforward improvement.
- **Tkinter UI scope.** The interface uses standard Tkinter/ttk widgets for reliable packaging; graph layout is static after reload (no drag-and-drop editing on the canvas).

**Planned or sensible future improvements**

- Larger, openly licensed corpora and a bigger vocabulary; comparison with recurrent or attention-based models (still from scratch or via a clearly documented framework choice).
- Early stopping / best-checkpoint saving and optional validation-based model selection.
- Optional frequency/recency-aware suggestion ranking and punctuation-aware spacing heuristics.
- More normalisation options (Unicode confusable skeleton, optional zero-width character removal) with tests documenting false-positive trade-offs.
- Richer knowledge representation: synonym groups, negation-aware phrase rules, context/quote flags, and per-category severity settings in the UI.
- Interactive graph editing, search/highlight by node label, and export of reasoning traces.
- Automated GUI tests and packaged-exe smoke tests in CI (Windows runner), plus code signing for redistributed executables.

---

## 14. Documentation index

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — component responsibilities, data-flow diagrams, paths, persistence, threading, error handling, build architecture.
- [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md) — beginner-friendly mathematical explanations and pseudocode for tokenization, vocabulary, dataset construction, the ANN forward/backward pass, Adam, top-k, knowledge representation, inference, BFS, and layout.
- [`docs/VIVA_NOTES.md`](docs/VIVA_NOTES.md) — likely viva questions with concise, accurate answers and a demo script.
- [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md) — environment, commands, test results, training metrics, example predictions, expert-system small labeled-set metrics, graph/BFS results, manual smoke checklist, and unverified items.
- [`models/README.md`](models/README.md) — model artifact formats, plain-text weights format, and current metrics.
