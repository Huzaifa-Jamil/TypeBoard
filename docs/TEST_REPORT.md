# TypeBoard Test & Evaluation Report

All results below were recorded directly from commands executed in this workspace. Nothing is fabricated.

---

## 1. Environment

- **Operating System:** Windows 10 (64-bit, `Windows-10-10.0.19045-SP0`)
- **Python:** `3.11.9` (`C:\Users\huzaifa\AppData\Local\Programs\Python\Python311\python.exe`)
- **Runtime / Build Packages:** `numpy 2.4.6`, `tkinter` (standard library), `PyInstaller 6.22.3`
- **Network Access at Runtime:** None required (100% offline)

---

## 2. Commands Executed & Results

| Command | Outcome | Summary |
| --- | --- | --- |
| `python -m unittest discover -s tests` | **PASS** | **248 tests passed, 0 failed** in 12.467s (13 test modules, including 6 automated Tkinter GUI smoke tests and 4 packaging/logging tests). |
| `python tools/validate_data.py` | **PASS** | **62 checks passed, 0 failed** across `config.json`, `data/corpus.txt`, `data/dictionary.txt`, `data/knowledge_base.json`, knowledge graph, and `models/`. |
| `python tools/evaluate_model.py` | **PASS** | Computed held-out metrics match `models/model_meta.json` exactly. |
| `python tools/build_windows.py --skip-validation --skip-tests` | **PASS** | Built `release/TypeBoard.exe` (23.6 MB one-file windowed) and `release/TypeBoard_Portable/TypeBoard.exe` (one-folder distribution). |
| Standalone EXE launch verification (`release/TypeBoard.exe` & `release/TypeBoard_Portable/TypeBoard.exe`) | **PASS** | Launched from `$env:TEMP` with isolated `TYPEBOARD_USER_DIR`; bundled `models/` (`context_length=3, vocab_size=325`) and `data/` loaded, `Main window created` logged with zero errors. |

---

## 3. ANN Training Configuration & Held-Out Evaluation

- **Architecture:** `context token IDs (3) -> Embedding (325 x 32) -> Concat (96) -> Dense ReLU (96) -> Dense Softmax (325)`
- **Total Parameters:** `51,237` (stored in plain-text UTF-8 `models/model_weights.txt` + `models/model_meta.json`)
- **Hyperparameters (`config.json`):** `context_length=3`, `embedding_dim=32`, `hidden_dim=96`, `batch_size=64`, `learning_rate=0.001`, `epochs=20`, `min_frequency=2`, `validation_fraction=0.1`, `seed=42`, optimizer `Adam`
- **Corpus Split:** `358` sentences (`325` train / `33` unseen validation sentences) -> `2,491` train examples, `194` validation examples

### Held-Out Validation Metrics (`python tools/evaluate_model.py`)

*(Special tokens `<PAD>`, `<UNK>`, `<BOS>` excluded from top-k ranking, matching `ai.trainer`.)*

| Metric | Computed | Recorded in `model_meta.json` |
| --- | ---: | ---: |
| Final training loss | — | `1.6219` |
| Validation loss | `4.0213` | `4.0213` |
| Top-1 accuracy | `0.2423` (24.23%) | `0.2423` |
| Top-3 accuracy | `0.4072` (40.72%) | `0.4072` |
| Perplexity | `55.7741` | `55.7741` |

### Example Predictions

- Empty context `""` -> `i` (`0.2189`), `the` (`0.2110`), `sir` (`0.1052`)
- Context `"how are"` -> `you` (`0.1583`)
- Bundled smoke test (`validate_data.py`) -> `be` (`0.1708`), `see` (`0.1356`), `send` (`0.1235`)

---

## 4. Expert System & Knowledge Graph Results

- **Bundled Knowledge Base (`data/knowledge_base.json`):** `schema_version=1`, `5` categories (`profanity`, `insult`, `harassment`, `threat`, `unsafe_phrase`), `49` lexicon terms/phrases, `7` IF–THEN rules covering `ALLOW`, `WARN`, and `BLOCK`.
- **Illustrative Labeled Set (`tests/test_expert_system.py`):** 12 sentences (`4` ALLOW, `4` WARN, `4` BLOCK). Treating abusive = `WARN ∪ BLOCK`: `TP=8`, `FP=0`, `TN=4`, `FN=0`, `precision=1.0000`, `recall=1.0000`, `F1=1.0000`.
  - *Limitation:* This is a small, self-authored illustrative test set matching the seed KB, not an independent real-world benchmark.
- **Knowledge Graph (`expert_system/knowledge_graph.py`):** `67` nodes (`1` input, `1` normalization, `49` term, `5` category, `7` rule, `1` inference, `3` decision) and `118` directed edges. Structural validation passes (`0` issues).
- **BFS Shortest Path (`bfs("input", "decision:BLOCK")`):** `['input', 'normalization', 'inference', 'decision:BLOCK']`.

---

## 5. Manual Interactive Smoke-Test Checklist (for `TypeBoard.exe`)

Automated tests (`tests/test_gui_smoke.py`) verify widget creation, on-screen keyboard input, suggestion insertion, moderation decisions, graph loading/highlighting, KB reload recovery, and missing-model recovery. Interactive mouse/visual checks on the packaged executable can be confirmed with:

1. Double-click `release\TypeBoard.exe` (or `release\TypeBoard_Portable\TypeBoard.exe`) — verify the main window opens without a console window.
2. Type `"how are "` using both physical and on-screen keys; click a top-3 suggestion and verify clean spacing.
3. Click **Check Message** on `"Hello, how are you today?"` (`ALLOW`) and `"I will kill you"` (`BLOCK`), confirming **Send / Accept Message** refuses `BLOCK`.
4. Open **Knowledge Base Graph** — verify nodes/edges render, **Fit to View** / **Zoom** / node click details work, and the reasoning path is highlighted.
5. Open **Expert System / Rule Explorer** — click a category to inspect its terms, select a rule, and click **Reload Knowledge Base**.
6. Open **ANN Training & Evaluation** — verify metrics display, test **Export Weights (.txt)…**, and optionally run a short training run.

---

## 6. Known Limitations

- Educational prototype: the bundled corpus (`358` sentences) and seed KB (`49` terms) are intentionally small; `model_meta.json` shows mild overfitting between epoch 13 (`best_validation_loss=3.8204`) and epoch 20 (`4.0213`).
- Rule-based moderation does not understand sarcasm, quotation, reclaimed language, or non-English text.
