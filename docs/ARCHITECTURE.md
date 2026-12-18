# TypeBoard Architecture

> **Note:** TypeBoard is an offline desktop **educational prototype**, not a production-grade moderation or language-prediction system. All processing runs locally on CPU with no internet access, accounts, or external AI APIs.

---

## 1. High-Level Architecture

TypeBoard separates the **Tkinter GUI**, **application services**, **from-scratch NumPy ANN**, **JSON-driven Knowledge-Based Expert System (KBES)**, and **Knowledge Graph + Canvas renderer** into independent layers:

```mermaid
flowchart TD
    User["User (Physical / On-Screen Keyboard)"] --> GUI["app/application.py (TypeBoardApp)"]

    subgraph Widgets["app/widgets/"]
        KBW["keyboard.py (QWERTY Keys)"]
        PP["prediction_panel.py (Top-k Suggestions)"]
        SP["status_panel.py (Moderation Result)"]
        GC["graph_canvas.py (Tkinter Canvas Graph)"]
    end

    GUI --> KBW
    GUI --> PP
    GUI --> SP
    GUI --> GC

    GUI --> MS["app/model_service.py (ModelService)"]
    GUI --> KS["app/knowledge_service.py (KnowledgeService)"]
    GUI --> CFG["app/paths.py & app/settings.py"]

    MS --> AI["ai/ (Tokenizer, Vocab, Dataset, ANN, Adam, Trainer, Predictor, Metrics)"]
    KS --> ES["expert_system/ (Normalizer, Matcher, KB, Facts, InferenceEngine, Result)"]
    KS --> KG["expert_system/knowledge_graph.py (Adjacency List, BFS, Layered Layout)"]

    AI --> Models["models/ (model_weights.txt + model_meta.json)"]
    AI --> Corpus["data/corpus.txt & data/dictionary.txt"]
    ES --> KBJSON["data/knowledge_base.json"]
```

---

## 2. Component Responsibilities

| Component | Responsibility |
| --- | --- |
| `main.py` | Entry point: resolves bundle/user paths, ensures user directories, configures logging, loads settings, and launches `TypeBoardApp` with a friendly startup error guard. |
| `app/paths.py` | Centralizes read-only bundle resolution (`sys._MEIPASS` when frozen via PyInstaller, repo root from source) vs. writable per-user storage (`%LOCALAPPDATA%\TypeBoard` or `TYPEBOARD_USER_DIR`). |
| `app/settings.py` | Loads `config.json` defaults, validates/persists `settings.json` (context length, `top_k`, severity thresholds) in UTF-8. |
| `app/logging_setup.py` | Configures UTF-8 file logging under the user log directory without logging user-typed message text. |
| `app/theme.py` | Shared color palette, typography helpers, and `clam` ttk theme styling. |
| `app/application.py` | Main 5-tab Tkinter window (`Smart Keyboard`, `Knowledge Base Graph`, `Expert System / Rule Explorer`, `ANN Training & Evaluation`, `Settings / About`), debounced prediction, worker-thread training queue polling via `after()`, and KB reload coordination. |
| `app/widgets/keyboard.py` | On-screen QWERTY keyboard with Shift, Backspace, Enter, Space, and punctuation keys. |
| `app/widgets/prediction_panel.py` | Displays top-k next-word suggestions and inserts selected words at the cursor with spacing/punctuation handling. |
| `app/widgets/status_panel.py` | Renders redacted moderation decisions (`ALLOW`/`WARN`/`BLOCK`), matched phrases, fired rule IDs, explanations, and reasoning paths. |
| `app/widgets/graph_canvas.py` | Draws the knowledge graph on a scrollable, zoomable Tkinter Canvas with node selection and reasoning-path highlighting (no NetworkX/Graphviz). |
| `app/model_service.py` | Thread-safe service managing model loading, safe prediction, background training, corpus import, and portable `.txt` weights export/import. |
| `app/knowledge_service.py` | Service managing KB loading, atomic reload/fallback on malformed JSON, threshold updates, graph construction, and message analysis. |
| `ai/` | Hand-implemented NLP + ANN pipeline using NumPy + stdlib only: `tokenizer.py`, `vocabulary.py`, `dataset.py`, `neural_network.py`, `optimizer.py` (Adam), `trainer.py`, `predictor.py`, `metrics.py`. |
| `expert_system/` | Rule-based moderation engine: `normalizer.py`, `matcher.py` (token trie), `knowledge_base.py`, `facts.py`, `inference_engine.py`, `result.py`, `knowledge_graph.py`. |
| `data/` | Bundled read-only defaults: `corpus.txt`, `dictionary.txt`, `knowledge_base.json`. |
| `models/` | Pre-trained portable plain-text weights (`model_weights.txt`) and JSON metadata (`model_meta.json`). |
| `tools/` | CLI utilities: `train_model.py`, `evaluate_model.py`, `validate_data.py`, `build_windows.py`, `build_windows.bat`. |
| `tests/` | Offline `unittest` suite covering ANN math, KBES, graph/BFS, services, path/settings handling, GUI smoke checks, and packaging validation. |

---

## 3. Data Flows

### 3.1 Next-Word Prediction & Background Training

```mermaid
flowchart LR
    Text["Composition Cursor Context"] --> Tok["Tokenizer (NFKC + casefold + sentence split)"]
    Tok --> Win["Context Window (<BOS> / <PAD> + token IDs)"]
    Win --> Emb["Embedding Lookup E[ids]"]
    Emb --> Cat["Concatenate (C * D)"]
    Cat --> Hid["Dense + ReLU (W1, b1)"]
    Hid --> Out["Dense + Softmax (W2, b2)"]
    Out --> Rank["Filter Special/Punct Tokens -> Top-k"]
```

- **Training thread safety:** Clicking **Train Model** launches `TypeBoardTrainWorker` (`threading.Thread`), which runs `ModelService.train(..., reload_on_finish=False)` and pushes `("progress", ...)` / `("done", ...)` / `("error", ...)` events into a `queue.Queue`. The Tkinter main thread polls this queue via `after()` and reloads the saved model (`model_weights.txt` + `model_meta.json`) on the main thread when complete.

### 3.2 Abusive-Language Detection & Knowledge Graph

```mermaid
flowchart LR
    Msg["Input Message"] --> Norm["Normalizer (NFKC, casefold, conservative leet/sep)"]
    Norm --> Match["Trie Matcher (Whole-word & multi-word phrases)"]
    Match --> Facts["Fact Extractor (matched_terms, categories, severity)"]
    Facts --> Rules["Safe Condition Evaluator + Priority Sort"]
    Rules --> Policy["Decision Policy (ALLOW / WARN / BLOCK)"]
    Policy --> Path["Reasoning Path -> Highlighted on GraphCanvas"]
```

- **Dynamic graph generation:** `build_knowledge_graph(kb)` constructs an adjacency-list graph directly from `knowledge_base.json` (`input -> normalization -> term -> category -> rule -> inference -> decision`), computes a layered hierarchical layout with barycenter sweeps, and supports BFS pathfinding. Reloading the JSON atomically rebuilds the engine, graph, and canvas.

---

## 4. Source vs. Frozen Path Separation

| Data Type | From Source (`python main.py`) | Frozen (`TypeBoard.exe`) |
| --- | --- | --- |
| Read-only defaults (`data/`, `models/`, `config.json`) | Project root directory | `sys._MEIPASS` extraction directory |
| Writable user data (settings, edited `knowledge_base.json`, imported corpora, retrained/imported models, logs) | `%LOCALAPPDATA%\TypeBoard` (or `TYPEBOARD_USER_DIR`) | `%LOCALAPPDATA%\TypeBoard` (or `TYPEBOARD_USER_DIR`) |

On first launch, `ensure_user_directories()` creates the user directory tree and copies editable defaults without overwriting existing user files and without ever writing into `sys._MEIPASS`.
