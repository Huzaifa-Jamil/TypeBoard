# TypeBoard — OpenCode Master Implementation Prompt

> **Purpose:** Give this entire prompt to OpenCode from an empty project folder. OpenCode must build, test, document, and package the complete project locally. It must not require a Git repository.

---

## 1. Your role and mission

Act as a senior Python desktop-application engineer, machine-learning engineer, and software tester. Your task is to **actually implement** the complete semester project described below in the current workspace. Do not merely create a plan, tutorial, pseudocode, or a few example files. Create all required source files, data files, tests, documentation, and a working Windows executable.

The project is:

**TypeBoard: An Intelligent Text Input System with Next-Word Prediction and Abusive Language Detection**

The application is an offline desktop simulation of an intelligent keyboard. It must provide:

1. A custom on-screen QWERTY keyboard and text-composition area.
2. Next-word prediction using a feed-forward Artificial Neural Network (ANN) implemented from kersa library and ANN OR ANY YTHON EASY RUNABLE LIBRARY
3. Abusive-language detection using a Knowledge-Based Expert System (KBES), including a knowledge base, IF–THEN rules, an inference engine, explanations, and a graph representation/visualization of the knowledge base.
4. A local dictionary and text corpus to support vocabulary and ANN training.
5. A Windows executable (`.exe`) that can run without a Python installation on the target Windows computer.

Work autonomously. Do not ask me to make routine technical decisions. Use the defaults in this prompt, inspect the local environment, make sensible decisions, and continue until the acceptance criteria are met. If something genuinely cannot be completed because of an environment limitation, implement the best local alternative, document the exact limitation, and still complete every other part.

## 2. Absolute constraints

### 2.1 No Git repository or Git operations

- Do not run `git init`, `git clone`, `git add`, `git commit`, `git push`, or any other Git command.
- Do not require a GitHub account, remote repository, or Git history.
- Do not create a `.git` directory.
- Work directly in the current folder. If it is empty, create a folder named `TypeBoard` inside it. If the current folder is already clearly the TypeBoard project folder, use it directly.
- Do not delete or overwrite unrelated pre-existing files. Inspect the directory first.

### 2.2 Algorithms must be implemented by u

This is an AI laboratory/semester project. WE NEED ONLY TO IMPLERMENT THE KNOWLEDGE BASES SYSTEM BY US

**Allowed:** Python standard library; NumPy for basic array storage and numerical matrix operations; Tkinter/ttk for the desktop UI; PyInstaller for packaging; `unittest` for tests. kersa library and ANN OR ANY YTHON EASY RUNABLE LIBRARY

**Not allowed for the core algorithms:** TensorFlow, Keras, PyTorch, scikit-learn, transformers, NLTK prediction pipelines, spaCy, text-generation APIs, hosted AI APIs, or ready-made expert-system/rule-engine libraries. Do not load a pre-trained language model or pre-trained embeddings. Do not use NetworkX or Graphviz to implement or draw the knowledge graph.

Implement these ourselves:

- Text normalization and tokenization.
- Vocabulary construction and token-to-ID conversion.
- ANN forward pass, softmax, loss, backpropagation, gradient updates, and prediction ranking.
- The optimizer (implement Adam or mini-batch SGD ourselves; Adam is preferred).
- Expert-system fact extraction, rule matching, rule priority, inference, and explanation generation.
- Knowledge-graph data structure and traversal.
- Graph layout and drawing on a Tkinter Canvas.
- Evaluation metrics such as top-1 accuracy, top-3 accuracy, precision, recall, and F1 where applicable.

NumPy may perform operations such as matrix multiplication, array indexing, exponentials, and sums. However, **we must write the ANN architecture and all training/backpropagation/optimization logic ourselves**. Do not call a library's model-fitting or neural-network function.

### 2.3 Local-first and offline operation

- The finished application must work without an internet connection.
- Do not make runtime API calls or send user text to a server.
- No accounts, API keys, cloud inference, database server, or backend are required.
- Optional dataset downloads are allowed only during development and only when network access is available. The project must still build and run using its bundled local data if downloads fail.
- Clearly disclose in the UI and README that the project is an educational prototype, not a production-grade moderation or language-prediction system.
- ALSO MAKE a file pr the weights where updated weights will be stired at end oof cycle and we can transpot these weights file anyehere it must be a txt based file

### 2.4 Target platform

- Primary target: Windows 10/11, 64-bit.
- Use the Python version available in the environment if compatible. Prefer Python 3.11 or 3.12 for packaging compatibility. If the machine has Python 3.14 or another version, check whether NumPy and PyInstaller are compatible before proceeding; do not silently assume.
- The known target laptop is modest: Intel Core i7-6600U, 16 GB RAM, and an older 2 GB AMD GPU. Do not require GPU acceleration. CPU-only training and inference must be practical.
- Prefer **Tkinter/ttk** over Kivy for this implementation because Tkinter is included with standard Python and is easier to package reliably as a Windows `.exe`. Make the interface polished with a modern layout, clear spacing, a restrained color palette, and reusable UI components.

## 3. Project scope and user experience

This is a **desktop keyboard simulator**, not a system-wide Windows input method editor. Do not spend time building a Windows IME, keyboard driver, or system hook. The user types into the application's own composition area using either the on-screen keyboard or the physical keyboard.

### Main application layout

Create a main window with a title/header and the following functional sections, using tabs or a clean navigation sidebar:

1. **Smart Keyboard**
   - A large message/text composition area.
   - An on-screen QWERTY keyboard with letter keys, Space, Backspace, Enter, and basic punctuation.
   - Physical keyboard input must also work when the text area is focused.
   - Show the top three next-word predictions near the composition area.
   - Clicking a suggestion inserts it correctly, preserving spacing and punctuation.
   - Suggestions refresh after text changes without freezing the UI.
   - Include Clear, Undo if practical, Check Message, and Send/Accept Message controls.
   - When Check/Send is clicked, run the expert system. A blocked message must not be accepted as safe. Display the decision, category, severity, matched phrase (with safe redaction if needed), applied rule ID, and a human-readable explanation.
   - Allow benign messages. Do not make the moderation logic prevent the user from editing or deleting their own text.

2. **Knowledge Base Graph**
   - Render the actual graph generated from the loaded knowledge-base JSON. This must not be a decorative hard-coded picture.
   - Show category, term/phrase, rule, inference, and decision nodes, with directed edges representing relationships.
   - Implement graph data structures and graph traversal ourselves using adjacency lists or dictionaries.
   - Implement the graph layout ourselves and draw it using Tkinter Canvas. Do not use NetworkX or Graphviz.
   - Include useful controls such as Fit to View, zoom in/out, and selecting a node to show its details. Scrolling should work for a graph larger than the viewport.
   - Show an explanation path for a detected message, for example: `Input Message → Normalization → Matched Phrase → Category → Rule R… → BLOCK`.

3. **Expert System / Rule Explorer**
   - Display categories, knowledge-base entries, and IF–THEN rules in readable tables or panels.
   - Show which rule fired for the most recent message and why.
   - Provide a way to reload the knowledge base after an authorized local JSON edit. Do not let malformed JSON crash the app; show a helpful validation error.
   - Show a clear distinction between a *fact*, a *rule*, and a final *decision*.

4. **ANN Training and Evaluation**
   - Show whether a trained model is loaded.
   - Show vocabulary size, context length, epochs, training/validation loss, top-1 accuracy, top-3 accuracy, and (if practical) perplexity.
   - Provide a Train/Re-train button with progress information. Training must not freeze the GUI; use a worker thread and safely update Tkinter through `after()` or a thread-safe queue.
   - Provide a clear message if the model file is missing and an option to train it.
   - ALSO MAKE a file pr the weights where updated weights will be stired at end oof cycle and we can transpot these weights file anyehere it must be a txt based file

5. **Settings / About**
   - Let the user set the context length within a safe supported range, top-k suggestion count (default 3), and moderation action thresholds if implemented.
   - Explain that all text processing is local.
   - Show project name, version, limitations, and how to edit local data files safely.

## 4. ANN: exact design to implement from libraties

### 4.1 Model objective

Predict the next word from a short sequence of preceding words. Use a compact feed-forward neural language model suitable for CPU-only training.

Use these default hyperparameters, but put configurable values in a clear configuration file:

- Context length: 3 previous tokens.
- Embedding dimension: 32 (may increase to 48 if training remains fast).
- Hidden layer: 64 or 96 units.
- Hidden activation: ReLU.
- Output: softmax over the vocabulary.
- Loss: categorical cross-entropy.
- Optimizer: Adam implemented manually.
- Batch size: 32 or 64.
- Learning rate: start around 0.001.
- Epochs: start around 15–30, configurable.
- Fixed random seed for reproducible initialization and data split.
 ALSO MAKE a file pr the weights where updated weights will be stired at end oof cycle and we can transpot these weights file anyehere it must be a txt based file
 also use the pyton liubrarir for implemanting the ann and for trannimg on cpu

The network structure should be similar to:

`context token IDs → learned embeddings → concatenate embeddings → Dense(ReLU) → Dense(Softmax) → next-token probabilities`

### 4.2 Data preparation

Implement our own text preprocessing:

- Unicode normalization (NFKC), lowercase/case-folding where suitable, whitespace normalization, and consistent tokenization.
- Keep punctuation handling consistent. The ANN should predict words; avoid returning strange punctuation tokens as word suggestions unless deliberately supported.
- Add special tokens such as `<PAD>`, `<UNK>`, and `<BOS>`.
- Build a vocabulary using word counts and a minimum-frequency threshold. Preserve a deterministic vocabulary ordering.
- Convert each sentence into input context windows and a next-token target.
- Split training and validation data deterministically. Avoid validation leakage.
- Handle unknown words and short messages gracefully.

### 4.3 Training implementation

Implement and comment the mathematical steps in source code:

1. Initialize embedding matrix and dense-layer weights with sensible random initialization.
2. Forward pass: look up context embeddings, concatenate, compute hidden affine transformation, apply ReLU, compute output logits, and apply numerically stable softmax.
3. Compute cross-entropy loss with a small epsilon / stable log-softmax approach.
4. Backpropagate gradients through softmax, output layer, ReLU, hidden layer, and embedding lookups.
5. Accumulate embedding gradients correctly when a token ID appears more than once in a batch/context.
6. Update parameters using our own Adam implementation, including first and second moments and bias correction.
7. Shuffle training examples deterministically per epoch.
8. Track training and validation loss and top-1/top-3 accuracy.
9. Save the trained weights, vocabulary, hyperparameters, and model version locally. Prefer a NumPy `.txt` weights file plus a JSON metadata file. Validate dimensions and version when loading.
10. Implement inference: preprocess recent text, convert to context IDs, run a forward pass, rank predictions, filter special tokens, and return top-k suggestions with probabilities.

Add shape checks, finite-value checks (no NaN/Inf), and useful error messages. Keep the implementation readable and educational; add comments explaining dimensions and gradients.

### 4.4 Data quality and realistic expectations

A dictionary is not a language model. A word list can support vocabulary lookup/autocomplete, but the ANN needs sentences to learn context.

Bundle both:

- `data/dictionary.txt`: a practical seed dictionary of common English words. Build this from any suitable local word list already installed, if one exists and can be used. Otherwise create a useful curated starter list of common words. The application must not require an external dictionary package at runtime. Document the source/provenance of any downloaded or system-derived list.
- `data/corpus.txt`: a bundled, clearly identified starter corpus of natural everyday English sentences. Include enough varied sentences to demonstrate the complete training pipeline. Do not claim that a small hand-written corpus provides production-level prediction quality.

Also implement an **Import Training Text** function or documented workflow so the user can add a larger plain-text corpus later. If internet access is available during development, you may optionally obtain a suitable public-domain/openly licensed English text corpus, but:

- Check and document its source and license/usage terms.
- Do not make the download mandatory.
- Keep the bundled starter corpus as a fallback.
- Do not falsely claim that a corpus is public domain or freely reusable without evidence.

Use the dictionary to help with vocabulary display and unknown-word management; use the sentence corpus to train the ANN.

## 5. Expert System: knowledge base and inference engine

This part must be a genuine rule-based expert system, not an ML classifier and not a list of `if word in text` checks scattered throughout the GUI.

### 5.1 Knowledge representation

Create a human-editable JSON knowledge base, for example:

`data/knowledge_base.json`

It should contain:

- A schema/version field.
- Categories such as profanity, personal insults, targeted harassment, threats, and unsafe abusive phrases.
- Category IDs, readable labels, descriptions, default severity/action, and lists of terms or phrases.
- Explicit IF–THEN rules with IDs, priorities, conditions, actions, explanation text, and category references.
- Optional normalization/variation rules for common obfuscations, configured conservatively.

Keep the starter lexicon modest, clearly labeled as an educational seed list, and editable. Include common profanity/insult examples and threat phrases where appropriate. Do not generate an enormous or indiscriminate slur list. Do not include identity-based slurs in the default seed list; make the data structure extensible so an instructor/user can add reviewed entries. Avoid ambiguous single substrings that would incorrectly flag ordinary words.

Do not put the whole knowledge base in Python source code. Load it from JSON and validate it at startup.

### 5.2 Text normalization and matching

Implement a dedicated normalizer and matcher:

- Unicode NFKC normalization and case folding.
- Normalize repeated whitespace.
- Handle common punctuation boundaries.
- Support exact whole-word matching so a short term does not trigger inside an unrelated longer word.
- Support multi-word phrases.
- Optionally detect a limited set of common obfuscations (for example, repeated letters or simple separator insertion) without turning every similar-looking word into a match.
- Preserve the original message for the UI; keep the normalized representation for matching.
- Include tests for false positives such as harmless words that contain letter sequences resembling a prohibited term.
- Make all rules and lexicon entries explainable and editable.

Do not use a simplistic raw substring scan. Build a reusable matcher. A trie or another clearly implemented dictionary/phrase-matching structure is acceptable; implement it yourself if used.

### 5.3 Facts, rules, inference, and decisions

Separate the engine into these stages:

1. **Input:** original user message.
2. **Normalization:** normalized tokens and phrases.
3. **Fact extraction:** facts such as `matched_term`, `matched_phrase`, `category_detected`, and `severity_detected`.
4. **Rule evaluation:** evaluate configured conditions using a small, safe condition evaluator. Never use Python `eval()` or execute arbitrary JSON expressions.
5. **Inference:** apply rule priorities and derive the final result.
6. **Decision:** `ALLOW`, `WARN`, or `BLOCK` according to the knowledge base and configured severity policy.
7. **Explanation:** return matched evidence, category, fired rule ID, reason, and reasoning path.

Create a clean interface similar to:

`analyze_message(message: str) -> ModerationResult`

The result should include at least:

- `decision` (`ALLOW`, `WARN`, or `BLOCK`)
- `category` (or `None`)
- `severity`
- `matched_terms` / `matched_phrases`
- `fired_rule_ids`
- `explanation`
- `reasoning_path` (ordered graph node IDs)

Rule priority and conflict handling must be deterministic. For example, a matching high-severity threat rule should take precedence over a general allow rule. The engine should not allow a general allow rule to override a specific block rule.

Use a default policy that blocks clearly high-severity abusive/threat content, warns on lower-severity configurable profanity where appropriate, and allows normal text. Make the behavior visible and adjustable in settings/knowledge-base data. Avoid pretending the system understands every context; document limitations such as quotation, sarcasm, reclaimed language, and multilingual text.

### 5.4 Tests for the expert system

Create tests for at least:

- A normal harmless sentence → ALLOW.
- An exact configured prohibited word → appropriate WARN/BLOCK.
- A configured multi-word phrase → appropriate action.
- Different capitalization → same detection.
- Punctuation around a prohibited word → detection.
- A harmless word containing a similar substring → ALLOW.
- A common obfuscation included in configured rules → detection.
- A term not in the knowledge base → no unsupported match.
- Multiple matches → highest-priority deterministic decision, while retaining all useful evidence.
- Invalid/malformed knowledge-base JSON → understandable error, not application crash.
- Editing/reloading the knowledge base updates graph and engine.

Report precision, recall, and F1 using a small labeled test set. Make the limits of the small test set explicit.

## 6. Knowledge graph: actual graph, algorithms, and visualization

The phrase “knowledge-base graph” must refer to an actual data structure generated from the expert system's JSON, not an image pasted into the UI.

Create a graph module with:

- Node objects with stable IDs, types, labels, and metadata.
- Directed edges with source, target, and relationship labels.
- An adjacency-list representation.
- `add_node`, `add_edge`, `neighbors`, and graph-validation methods.
- Breadth-first search (BFS) to find an explanation path from the input/normalization side to a matched term/category/rule/decision node.
- Duplicate-node and missing-edge validation.

Generate nodes for at least:

- System input / normalization.
- Knowledge categories.
- Lexicon terms and phrases (or grouped term nodes if the list is large).
- IF–THEN rules.
- Inference stage.
- ALLOW, WARN, and BLOCK decision outcomes.

Create a layered, readable layout algorithm yourself. A simple hierarchical layout is sufficient: input/normalization, terms/categories, rules, inference, decisions. Avoid overlap as much as practical; use scrollable Canvas, zoom, and fit-to-view. Color and shape should communicate node types, but do not rely on color alone: include labels and a legend.

When a message is analyzed, highlight the actual nodes and edges involved in the reasoning path and show the selected rule's explanation. The graph must be rebuilt or refreshed after the JSON knowledge base is reloaded.

Do not import a graph image or use a graph-rendering library.

## 7. Suggested source-code structure

Use a clean modular structure. Adjust names only when a strong reason exists, and document any changes.

```text
TypeBoard/
├── main.py
├── app/
│   ├── __init__.py
│   ├── application.py
│   ├── theme.py
│   └── widgets/
│       ├── __init__.py
│       ├── keyboard.py
│       ├── prediction_panel.py
│       ├── graph_canvas.py
│       └── status_panel.py
├── ai/
│   ├── __init__.py
│   ├── tokenizer.py
│   ├── vocabulary.py
│   ├── dataset.py
│   ├── neural_network.py
│   ├── optimizer.py
│   ├── trainer.py
│   ├── predictor.py
│   └── metrics.py
├── expert_system/
│   ├── __init__.py
│   ├── normalizer.py
│   ├── matcher.py
│   ├── knowledge_base.py
│   ├── facts.py
│   ├── inference_engine.py
│   ├── result.py
│   └── knowledge_graph.py
├── data/
│   ├── corpus.txt
│   ├── dictionary.txt
│   └── knowledge_base.json
├── models/
│   ├── .gitkeep
│   └── README.md
├── tests/
│   ├── test_tokenizer.py
│   ├── test_vocabulary.py
│   ├── test_neural_network.py
│   ├── test_expert_system.py
│   ├── test_knowledge_graph.py
│   └── test_data_validation.py
├── tools/
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── build_windows.py
├── docs/
│   ├── ARCHITECTURE.md
│   ├── ALGORITHMS.md
│   ├── TEST_REPORT.md
│   └── VIVA_NOTES.md
├── requirements.txt
├── config.json
├── README.md
└── TypeBoard.spec
```

You may use a simpler structure if that makes the project more reliable, but preserve separation between GUI, ANN, expert system, graph, data, and tests. Do not create empty placeholder modules. Every module must contain working code or be omitted.

## 8. User-data and file-path handling

The application must work both from source and when frozen into a PyInstaller executable.

- Centralize resource-path resolution. Handle PyInstaller's bundled resource directory (`sys._MEIPASS`) safely.
- Keep read-only bundled defaults (corpus, dictionary, default knowledge base, model metadata/weights) separate from writable user data.
- Store mutable settings, imported corpus files, logs, and user-modified knowledge-base copies under a per-user directory such as `%LOCALAPPDATA%\TypeBoard`.
- On first launch, create the user data directory and copy default editable files there if they do not exist.
- Do not attempt to write inside the one-file executable's temporary extraction directory.
- Use UTF-8 explicitly for text and JSON.
- Handle missing/corrupt model files by showing a friendly message and offering training, not by crashing.

## 9. UI quality and accessibility

- Use a cohesive, professional desktop layout; avoid a default-looking pile of widgets.
- Provide labels, tooltips/help text where useful, clear status messages, and readable font sizes.
- Keep the text editor usable with keyboard shortcuts such as Ctrl+A, Ctrl+C, Ctrl+V, Ctrl+Z where supported.
- Support window resizing and sensible minimum dimensions.
- Never freeze the UI during model training or expensive graph rebuilding.
- Handle empty input and very long input without crashing.
- Avoid showing raw Python tracebacks to normal users. Log technical details to a local log file and show a simple error message.
- Do not collect or transmit personal messages.

## 10. Testing and evaluation requirements

Use Python's `unittest` or another lightweight test runner. Tests must not depend on internet access.

### ANN tests

- Tokenizer handles punctuation, whitespace, capitalization, and Unicode consistently.
- Vocabulary reserves special tokens and maps unknown words to `<UNK>`.
- Dataset produces correct context/target pairs for small known examples.
- ANN forward pass returns the expected output shape.
- Softmax probabilities are finite and sum to approximately 1.
- Cross-entropy is finite.
- Backpropagation produces finite gradients with correct shapes.
- A tiny synthetic training set can be overfit enough to show that loss decreases; this is a key smoke test.
- Save/load round-trip preserves predictions within a reasonable numerical tolerance.
- Top-k prediction returns valid vocabulary words and never returns special tokens.

### Expert-system and graph tests

Use the cases in Section 5.4 and Section 6. Verify BFS returns a valid path for a known match and handles unreachable nodes safely.

### GUI smoke checks

- Application launches from source.
- Tabs/panels load.
- On-screen keys insert text.
- Physical typing updates predictions.
- Selecting a prediction inserts it correctly.
- Check Message produces an expert-system decision.
- Graph view loads actual JSON-derived nodes and edges.
- Reloading the knowledge base refreshes the rule explorer and graph.
- Missing model data produces a recoverable state.

Automate GUI tests where practical. If automation is not practical in the environment, provide a reproducible manual smoke-test checklist and actually perform all non-GUI automated tests.

### Evaluation report

Create `docs/TEST_REPORT.md` with:

- Environment and Python version used.
- Commands executed.
- Number of tests passed/failed.
- ANN training configuration and final training/validation loss.
- Top-1 and top-3 accuracy on the held-out split.
- A few example contexts with top predictions.
- Expert-system test-set confusion counts and precision/recall/F1 where meaningful.
- Graph node/edge counts and BFS test result.
- Known limitations and anything that could not be verified.

Never fabricate test results or metrics. If a test could not be run, label it “not run” and explain why.

## 11. Packaging a real Windows binary

A binary is a required deliverable, not an optional future task.

Use PyInstaller to produce:

1. A folder-based distribution for easier debugging.
2. A standalone, windowed one-file executable named `TypeBoard.exe`.

The expected final locations should be similar to:

```text
release/
├── TypeBoard.exe
└── TypeBoard_Portable/
    ├── TypeBoard.exe
    └── (any required runtime files, if using folder mode)
```

Requirements:

- Add bundled `data/` defaults and the trained ANN model files to the executable.
- Include required NumPy dependencies and Tkinter support.
- Use a PyInstaller spec file so packaging is reproducible.
- Do not build a console window for the normal GUI executable; keep a separate console/debug build only if useful.
- Use correct Windows `--add-data` syntax or spec-file datas handling.
- Build on Windows for a Windows executable. Do not claim that a Linux-built executable is a Windows binary.
- Test that the `.exe` starts, displays the main window, loads the model and knowledge base, predicts words, checks a message, and opens the graph view.
- If this environment is not Windows and cannot produce a valid Windows `.exe`, still create the complete PyInstaller spec/build script and attempt the best possible package supported here. Clearly report that the Windows executable must be built on Windows; do not falsely label a non-Windows binary as `.exe`.
- Create `tools/build_windows.bat` that installs build requirements if needed, trains or validates the model, runs tests, then builds the executable.
- Include clear commands in README for building on Windows.

If possible, create both one-file and one-folder outputs. Keep the final executable and distributable files under `release/`.

## 12. Documentation deliverables

Write a practical `README.md` covering:

- Project purpose and features.
- Screens/sections and how to use the app.
- System requirements.
- Install and run from source.
- How to train/retrain the ANN.
- How the expert system works and how to edit the JSON knowledge base.
- How the knowledge graph is built and navigated.
- How to run tests.
- How to build the Windows executable.
- Offline/privacy behavior.
- Limitations and future improvements.

Write `docs/ARCHITECTURE.md` with component responsibilities and a data-flow diagram in Mermaid or plain text.

Write `docs/ALGORITHMS.md` explaining the algorithms in beginner-friendly academic language, including equations/pseudocode for:

- Tokenization and vocabulary.
- Embedding lookup and feed-forward ANN.
- ReLU and softmax.
- Cross-entropy loss.
- Backpropagation and Adam updates.
- Top-k prediction.
- Knowledge representation (facts and IF–THEN rules).
- Inference and conflict resolution.
- Graph adjacency list and BFS.
- Graph layout approach.

Write `docs/VIVA_NOTES.md` with likely viva questions and concise, accurate answers. It must clearly explain why next-word prediction uses an ANN and abusive-language detection uses a knowledge-based expert system, and distinguish rule-based reasoning from machine learning.

Do not claim the project uses deep learning libraries or pretrained models; it does not.

## 13. Development workflow: execute, do not stop at planning

Follow this workflow in order, but keep working through all stages unless a hard blocker prevents it:

1. **Inspect:** list current directory contents, inspect Python version, OS, and package availability. Do not run Git.
2. **Set up:** create the project directory and virtual environment if practical. Write a minimal requirements file.
3. **Implement data layer:** corpus, dictionary, tokenizer, vocabulary, and validated JSON knowledge base.
4. **Implement ANN:** architecture, forward pass, loss, backprop, optimizer, trainer, inference, save/load, and metrics. Add tests as each component is completed.
5. **Implement expert system:** normalization, matcher, facts, rules, inference, results, and explanation. Add tests.
6. **Implement graph:** graph structure, BFS, graph generation from JSON, layout, and Tkinter Canvas renderer. Add tests.
7. **Implement GUI:** integrate keyboard, predictions, expert-system result, graph, model training, and settings.
8. **Train local model:** train from bundled corpus, save weights/metadata, evaluate on held-out data, and ensure the app can load it.
9. **Verify:** run unit tests, fix failures, run source-launch smoke tests, and inspect logs.
10. **Package:** produce the Windows distribution and executable where the host OS permits. Test the executable where possible.
11. **Document:** complete README, architecture, algorithms, test report, and viva notes.
12. **Final audit:** inspect the project tree; remove accidental temporary files and unused placeholders; ensure all relative paths work; verify no Git repository was created.

Do not stop after step 1 or after producing a project plan. Do not leave TODOs for essential features. Do not replace required components with stubs. When a dependency or build step fails, diagnose and try a sensible fix rather than abandoning the task.

## 14. Definition of done / acceptance checklist

The project is complete only when all applicable items below are satisfied:

- [ ] A working desktop application launches from `python main.py`.
- [ ] The on-screen keyboard works and physical keyboard input works.
- [ ] The next-word model is a real ANN coded in our own source, not a library model or a hard-coded suggestion table.
- [ ] ANN forward pass, softmax, loss, backpropagation, optimizer, and top-k ranking are implemented and tested.
- [ ] A local corpus is bundled and can train the ANN without internet access.
- [ ] A local dictionary is bundled and its role is clearly separated from the sentence corpus.
- [ ] A trained model can be saved, loaded, and used for local inference.
- [ ] Top-1/top-3 evaluation is calculated from held-out data and reported honestly.
- [ ] Abusive-language detection is a genuine JSON-driven expert system with facts, IF–THEN rules, rule priority, and explanations.
- [ ] Phrase matching, normalization, word boundaries, and false-positive tests work.
- [ ] The expert knowledge base is represented as a real graph data structure.
- [ ] BFS or another clearly implemented traversal generates explanation paths.
- [ ] The graph is drawn by our own Tkinter Canvas renderer and reflects the actual JSON knowledge base.
- [ ] The app can display the matched rule and the reasoning path.
- [ ] Unit tests run offline and pass, or any failures are explicitly documented.
- [ ] README, architecture, algorithms, test report, and viva notes are present.
- [ ] A repeatable Windows build script and PyInstaller spec are present.
- [ ] A real Windows `.exe` is in `release/` if the current environment supports Windows packaging; otherwise the exact cross-platform limitation and Windows build instructions are documented.
- [ ] The app does not require Git, network access, cloud APIs, or an account to run.
- [ ] No essential feature is represented by pseudocode, a placeholder, or a nonfunctional button.

## 15. Final response expected from you

When finished, provide a concise but complete handoff that includes:

1. What was implemented.
2. The final project directory/tree.
3. Exact command to run from source.
4. Exact command/script to build the Windows executable.
5. The path to the generated `.exe` (only if it was genuinely built and verified to exist).
6. Test results and ANN metrics, without fabricating anything.
7. Any limitations or steps that could not be completed in the current environment.

**Begin by inspecting the current workspace and environment. Then implement the project fully. Do not use Git.**
