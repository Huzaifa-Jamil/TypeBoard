# TypeBoard Viva Notes

Concise, accurate questions and answers for a viva / project defence. Keep the one-line answers in mind; the explanations are there to help you elaborate. All numbers below come from the files in this workspace (`config.json`, `models/model_meta.json`, `data/knowledge_base.json`, `data/corpus.txt`, and the test/validation runs recorded in `docs/TEST_REPORT.md`).

---

## 1. The 30-second pitch

> TypeBoard is an offline desktop simulation of an intelligent keyboard. It has two AI components: a feed-forward Artificial Neural Network written from scratch with NumPy that predicts the next word from the previous three words, and a Knowledge-Based Expert System driven by an editable JSON file that detects abusive language using whole-word/phrase trie matching, extracted facts, bounded IF–THEN rules, deterministic conflict resolution, and explanations. The same JSON is converted into a real directed graph with our own adjacency lists, BFS, layered layout, and a Tkinter Canvas visualisation. User-editable data and settings live in `%LOCALAPPDATA%\TypeBoard`, separate from read-only bundled defaults, and PyInstaller scripts package everything as a windowed Windows executable.

---

## 2. Why ANN for next-word prediction and an expert system for abuse detection?

**Q: Why not use the expert system for next-word prediction?**
A: Next-word prediction needs statistics over thousands of word co-occurrences. Writing a rule for every possible three-word context is impossible. A neural network learns those regularities automatically from a sentence corpus: it adjusts its weights so that the probability of the observed next word increases.

**Q: Why not use machine learning for abusive-language detection?**
A: The moderation policy is explicit, small, and must be explainable and editable. With the KBES:
- Every decision traces to a configured term/category and an explicit rule ID (e.g. `R001`) and a JSON explanation.
- A teacher/user can add or remove a word or change a priority by editing JSON — no retraining, no labelled dataset.
- There is no hidden statistical bias: behaviour is deterministic and auditable.
- Malformed edits are validated and rejected; no crash.
An ML classifier would need a labelled abuse dataset, would be a black box, and would be harder to justify in a semester AI lab. That does **not** mean ML is never appropriate: for production moderation at scale, ML (with human review) can generalise better to unseen phrasing; our KBES is deliberately transparent and modest.

**Q: Distinguish rule-based reasoning from machine learning.**
A: Rule-based reasoning manipulates explicit symbolic knowledge: facts are extracted, rules' conditions are evaluated logically, and conclusions follow by a fixed inference procedure. The behaviour can be read directly from the JSON. Machine learning fits numerical parameters from data by optimising a loss; the knowledge is implicit in the weights and learned from examples rather than written by a human. TypeBoard uses both, each where it fits: ANN (learning) for next-word probabilities, KBES (symbolic reasoning) for moderation.

---

## 3. ANN questions

**Q: Draw/describe the ANN architecture.**
A: `context token IDs (B, C)` → embedding lookup `E[ids]` `(B, C, D)` → concatenate the `C` embeddings `(B, C·D)` → hidden affine `X·W1 + b1` `(B, H)` → ReLU → output affine `A1·W2 + b2` `(B, V)` → softmax `(B, V)`. Bundled values: `C=3`, `D=32`, `H=96`, `V=325`; input width `C·D = 96`; parameters `E` 10,400 + `W1` 9,216 + `b1` 96 + `W2` 31,200 + `b2` 325 = **51,237**.

**Q: Why concatenate embeddings instead of averaging them?**
A: Position matters: `"dog bites man"` and `"man bites dog"` contain the same words. Concatenation keeps each position separate (each slot is multiplied by different weights in `W1`), whereas averaging would mix positions and lose order information.

**Q: What are embeddings?**
A: `E` is a learned lookup table with one vector per vocabulary token. Rows are initialized randomly and are updated by backpropagation; tokens used in similar contexts tend to move closer together. They are learned from scratch — no pretrained embeddings are loaded.

**Q: Why ReLU?**
A: It is a simple non-linear activation `max(0, z)` with a cheap derivative (`1` where `z > 0`, else `0`). Without a non-linearity, stacking linear layers would collapse into a single linear transformation. Weights use He initialization `N(0, sqrt(2/input_dim))` suited to ReLU.

**Q: How does softmax avoid overflow?**
A: We subtract the row maximum before exponentiating: `exp(z_i - max z) / Σ_j exp(z_j - max z)`. The result is mathematically identical but all exponentials are `≤ 1`. The same shift is used in `log_softmax` for the cross-entropy loss.

**Q: What loss do you use and why?**
A: Mean categorical cross-entropy, `L = -(1/B) Σ log p[b, y_b]` computed from stable log-softmax. For a probability distribution it penalises low probability assigned to the true next word; it is convex in the logits and its gradient with softmax simplifies to `(p − y)/B`.

**Q: Explain backpropagation in one minute.**
A: Starting from the loss:
1. `dZ2 = (P − Y)/B` for softmax + cross-entropy.
2. `dW2 = A1ᵀ dZ2`, `db2 = Σ dZ2`, `dA1 = dZ2 W2ᵀ`.
3. ReLU: `dZ1 = dA1 ⊙ 1[Z1 > 0]`.
4. `dW1 = Xᵀ dZ1`, `db1 = Σ dZ1`, `dX = dZ1 W1ᵀ`.
5. Reshape `dX` to `(B, C, D)` and scatter-add into `dE` using `np.add.at`.
All shapes and finiteness are validated; tests also compare to numerical finite differences.

**Q: Why `np.add.at` for embedding gradients?**
A: The same token ID can appear several times in a context/batch (for example multiple `<PAD>` tokens, or a repeated word). `dE[ids] += ...` with NumPy fancy indexing can silently drop duplicate updates; `np.add.at(dE, ids, dL)` correctly accumulates every occurrence. It is a classic bug source in from-scratch models, so it is explicitly tested.

**Q: How does Adam work and why use it?**
A: Adam maintains an exponential moving average of the gradient (`m`, first moment) and of squared gradients (`v`, second moment), applies bias correction `m̂ = m/(1 − β1^t)`, `v̂ = v/(1 − β2^t)`, and updates `θ ← θ − η m̂ / (sqrt(v̂) + ε)`. It adapts per-parameter step sizes and usually converges faster and more stably than plain SGD on small language models. Defaults: `β1=0.9`, `β2=0.999`, `ε=1e-8`, `η=0.001`. We implemented it manually and tested the first step, zero gradient, clipping, and state round-trip.

**Q: Is this deep learning? Did you use Keras/TensorFlow/PyTorch?**
A: It is a shallow feed-forward neural network (one hidden layer) implemented from scratch using NumPy only — no deep learning framework, no pretrained model, no ready-made model-fitting function. The original prompt allows an easy Python ANN library or Keras-style approach, but we deliberately implemented the forward pass, softmax, loss, backprop, and Adam ourselves with NumPy so every step is transparent and defensible in a viva. The project does use the term "ANN" rather than "deep learning".

**Q: Walk through one training epoch.**
A: Shuffle the 2,491 training examples deterministically with the seeded RNG; split into batches of 64 (39 batches per epoch); for each batch compute loss + gradients, then `optimizer.step` updates all parameters; accumulate the batch loss for the epoch's average; after all batches run a forward-only evaluation on the full training and validation sets to log loss/top-1/top-3; call `progress_callback`. Repeat 20 epochs (780 optimizer steps).

**Q: What are the actual results?**
A: 358 sentences split 325 train / 33 validation sentences → 2,491 train and 194 validation word-target examples. Final epoch 20: train loss 1.6219, validation loss 4.0213, top-1 24.23%, top-3 40.72%, perplexity 55.77. Best validation loss was 3.8204 at epoch 13; the shipped model is the final epoch-20 model, so there is some overfitting (train top-1 61.70% vs validation top-1 24.23%). These numbers are modest because the corpus is small and hand-written.

**Q: Why is top-1 only 24%? Is the model broken?**
A: No. A 325-word vocabulary with a tiny hand-written corpus has many plausible continuations. For comparison, random guessing gives ~0.3% top-1. Top-3 ~41% is reasonable for a 3-word feed-forward model on this data. The repeated practice sentence is learned with near-certainty (e.g. after `Sir rasool` → `baksh` 0.9987), because it appears 30 times; that demonstrates the model can fit, but it is memorisation and not general language understanding. A larger corpus is needed for broad quality.

**Q: What is perplexity?**
A: `exp(cross-entropy)`. It estimates the effective number of equally likely words the model is uncertain between; lower is better. Here `exp(4.0213) = 55.77`.

**Q: How did you avoid validation leakage?**
A: Two measures:
1. **Sentence-level split** before building examples, so overlapping context windows from the same sentence never appear in both sets. Seed 42 fixes which sentences are chosen.
2. The **vocabulary is built only from training sentences**, so validation words cannot enter the vocabulary.
3. Exact duplicate sentences (the practice sentence repeated 30 times) that landed in the sampled validation set were moved to training when unique unseen validation sentences existed. Of 36 initially sampled validation sentences, 3 were duplicate practice copies; validation ended with 33 unique sentences, all 30 practice copies in training.
This gives honest validation metrics. Without it, validation top-1 would look artificially high.

**Q: Why left-pad short contexts with `<PAD>` and prepend `<BOS>`?**
A: Every input must have exactly `C = 3` token positions. Left-padding keeps real words adjacent to the prediction position: `[<PAD>, <BOS>, "sir"]` for the word after `Sir`, `[<PAD>, <PAD>, <BOS>]` for the first word. `<BOS>` tells the model a sentence starts here; `<PAD>` means "no token". Right-padding would put empty slots between the context and the target, confusing position weights.

**Q: What are `<PAD>`, `<UNK>`, `<BOS>` and their IDs?**
A: `<PAD>=0` padding, `<UNK>=1` unknown/out-of-vocabulary token, `<BOS>=2` beginning-of-sentence. Ordinary tokens follow in deterministic order: descending frequency, then ascending text for ties. `min_frequency = 2` in training means words seen only once become `<UNK>`; bundled vocabulary has 325 entries (3 special + 319 words + 3 punctuation).

**Q: Does the model predict punctuation?**
A: No. While punctuation tokens exist in the vocabulary (they are counted in training sentences and kept in contexts), `build_examples` skips non-word targets by default, and `NextWordPredictor` ranks only `vocabulary.word_tokens` so special tokens and punctuation are never returned as suggestions. Unknown targets (`<UNK>`) are also skipped during training. Note that the accuracy metric used during training/evaluation masks the three special token IDs; it does not need to mask punctuation separately because punctuation never appears as a target.

**Q: How does inference work for raw typed text?**
A: Tokenize with the same tokenizer; map tokens to IDs (`<UNK>` for unknown); if fewer than `C` tokens, prepend `<BOS>` and left-pad with `<PAD>` to `C`; if at least `C`, keep the last `C`; run one forward pass; mask non-word IDs; sort by descending probability with token ID as tie-breaker; return top-k. Example: after `"I will"` the window is `[<BOS>, i, will]` and predictions are `be` 0.1708, `see` 0.1356, `send` 0.1235. After empty input (`[<PAD>, <PAD>, <BOS>]`) predictions are `i` 0.2189, `the` 0.2110, `sir` 0.1052.

**Q: Why is training reproducible?**
A: Fixed seed 42 controls initialization (`np.random.default_rng(42)`), the sentence shuffle (`random.Random(42)`), and per-epoch batch shuffling (`np.random.default_rng(42)` in the trainer). Sorting orders use deterministic tie-breakers. A test verifies that two training runs with the same seed produce the same model.

**Q: Can the trained model be moved to another machine? How are weights stored?**
A: Yes. Canonical weights are the plain-text UTF-8 file `models/model_weights.txt`: one `[SECTION]` block per array (`E`, `W1`, `b1`, `W2`, `b2`), a `shape ...` line, then whitespace-separated numbers written with 17 significant digits (enough to round-trip IEEE-754 float64). `model_meta.json` stores schema version 1, architecture name, dimensions, vocabulary, special tokens, hyperparameters, metrics, and history. Both files must be copied together. Loading validates format version, section set, shapes, numeric values, finiteness, schema version, architecture, and vocabulary consistency; legacy `.npz` files are still accepted. There is no `pickle`, so no code is executed when loading weights.

**Q: What happens if the model files are missing or corrupt?**
A: `load_model` raises `ModelLoadError` with a friendly message; `ModelService.load()` never raises to the GUI, tries user models then bundled models, records a warning if a fallback succeeded, and exposes `error` so the UI can offer training. The Training tab has a Train/Re-train button. `models/` is bundled into the executable as read-only defaults.

---

## 4. Expert-system questions

**Q: How do you know this is a real expert system and not `if word in text` checks in the GUI?**
A: All moderation knowledge lives in `data/knowledge_base.json`: categories, terms, explicit rules with conditions/priorities/actions/explanations. The GUI only calls `KnowledgeService.analyze()` / `InferenceEngine.analyze_message()`. The pipeline is separated into dedicated modules: normalizer, trie matcher, facts extraction, safe condition evaluator, inference/conflict resolution, result/explanation, and graph. No moderation words or `if "..." in message` logic appear in the GUI code.

**Q: What is the difference between a fact, a rule, and a decision?**
A: A **fact** is an observation derived from the message and matcher (e.g. `matched_count = 2`, `category_detected = ['threat', 'insult']`, `severity_detected = 5`). A **rule** is an explicit IF–THEN statement in JSON evaluated over facts (e.g. `IF category_detected contains 'threat' THEN BLOCK`, priority 100, rule `R001`). A **decision** is the final `ALLOW`/`WARN`/`BLOCK` outcome after conflict resolution and severity policy. The Rule Explorer shows all three separately.

**Q: Why a trie instead of substring search?**
A: Substring search flags harmless words containing a prohibited sequence (`class`, `pass`, `shell`, `gentleman`). Our token trie matches whole tokens only: `ass` matches the token `ass`, never `class`. It also naturally supports multi-word phrases (`i will kill you`), handles multiple matches and overlaps in one pass, and shares prefixes for efficiency. The normalizer tokenizes both the message and configured terms with the same function, so boundaries agree.

**Q: How do you handle capitalization, punctuation, and obfuscation?**
A: Normalization first: NFKC + casefold; remove apostrophes so `you're pathetic` matches `youre pathetic` consistently; collapse whitespace; apply configured leet map (`sh1t` → `shit`); collapse separator-obfuscated single-character runs (`s.h.i.t` → `shit`); tokenize on Unicode word characters; collapse long repeated character runs (`shiiit` → `shit`) with a second collapse-to-two form kept so elongated words like `helll` still match `hell`. Punctuation never attaches to tokens so `"I will kill you!!!"` matches. The normalizer is configured in JSON and can be disabled/tuned; it is deliberately conservative.

**Q: What obfuscations are NOT caught?**
A: Things outside the configured leet map (e.g. creative homoglyphs/Unicode confusables, leet letters not listed), separators other than `.-_*` or separated multi-word phrases, inserted spaces inside a word (`k i l l` might be collapsed only if separators are among configured chars; spaces are not), phonetic spellings, reversed text, emoji substitution, dialect/multilingual variants, and any phrasing not listed. This is a documented limitation of a small rule-based system.

**Q: Give an example of normalization handling Roman Urdu/English mix or capitalization.**
A: Case and punctuation are handled for any script (`DAMN!` → `damn`). However the seed lexicon is English-only and does not contain Roman Urdu terms; `"tum pagal ho"` produces no match (ALLOW) unless a user adds `pagal`/phrases to their knowledge base, which is the intended extension path.

**Q: How is conflict resolution deterministic when several rules fire?**
A: All fired rules are ordered by `(-priority, -ACTION_RANK, rule_id)` with `ALLOW=0 < WARN=1 < BLOCK=2`. Among them, rules with an action other than `ALLOW` are preferred, and the first of those wins. Thus a general `ALLOW` rule such as `R900` (`matched_count == 0`) can never override a specific `WARN`/`BLOCK` rule even if someone gives it a very high priority. Remaining ties break by rule ID, so order is total and reproducible. All fired rules and evidence are retained in the result even though one rule is selected for the explanation.

**Q: Example: `"I will kill you and you are an idiot"` — what happens?**
A: Matches: `i will kill you` (threat, severity 5) and `you are an idiot` + `idiot` (insult, severity 2). Fired: `R001` (priority 100, BLOCK) and `R004` (priority 70, WARN). Sorted, `R001` wins. Severity 5 also exceeds the block threshold 4, so the policy decision is BLOCK. Final decision BLOCK, primary category `threat`, selected rule `R001`. Explanation cites the rule plus both matched evidence entries. Reasoning path: `input → normalization → term:i_will_kill_you → category:threat → rule:R001 → inference → decision:BLOCK`. The insult evidence is still retained in `matched_terms`, `matches`, `facts`, and `fired_rule_ids`.

**Q: Can user thresholds change a decision? How exactly?**
A: Yes, within limits. Thresholds `warn_min_severity` and `block_min_severity` are 1–5 with `warn ≤ block` (defaults 1 and 4). The policy decision is BLOCK if `severity ≥ block`, else WARN if `severity ≥ warn` and `severity > 0`, else ALLOW. Final decision = the more severe of the selected rule's action and the policy decision. So thresholds can **escalate** (e.g. setting block threshold to 2 makes a severity-2 insult rule WARN become BLOCK) but can **never downgrade** a rule's action (a rule BLOCK stays BLOCK even if the block threshold is raised above the category severity; a rule WARN stays WARN if warn threshold is raised above it). This safety property is tested.

**Q: Why does `"Go to hell"` match two terms and which rule fires?**
A: `go to hell` is an `unsafe_phrase` (severity 3, rule R002 priority 95) and `hell` is separately configured as `profanity` (severity 1, rule R005 priority 60). Both matches are reported. Fired rules are `['R002', 'R005']`; R002 wins → BLOCK. The evidence shows both the phrase and the nested word.

**Q: How do you parse rules safely without `eval()`?**
A: `evaluate_condition` compares `condition.fact` against the `FactStore`, supports a fixed whitelist of operators (`contains`, `not_contains`, `==`, `!=`, `>`, `>=`, `<`, `<=`, `in`, `not_in`), and performs explicit typed Python comparisons. Anything unknown, missing, or mismatched returns `False`. The KB loader validates facts/operators/value types and category references up front. So JSON can never execute code and a bad rule cannot crash analysis.

**Q: What happens if the JSON knowledge base is malformed or the user makes a typo?**
A: On first load, `KnowledgeService.load()` catches the validation error, logs it, attempts to load the read-only bundled default, and if that succeeds installs it with `is_fallback = True` and a clear `error` message telling the user to fix the file or Restore Defaults. On reload after a good state exists, an invalid edit is rejected and the previously loaded KB, engine, graph, and layout remain active; a clear error with JSON line/column or field path is shown. Errors never propagate as tracebacks into Tkinter. Tests cover malformed JSON, wrong schema, invalid category/rule fields, duplicate terms after normalization, and restore-defaults.

**Q: How would a user add a new word or rule?**
A: Open `%LOCALAPPDATA%\TypeBoard\data\knowledge_base.json`, add the term to the appropriate category's `terms` (or add a new category/rule with unique IDs, valid condition facts/operators, priority, action, explanation), save UTF-8, and click Reload in the Expert System tab. The matcher, engine, graph, and layout rebuild together. If the JSON is invalid, nothing is lost and the error is shown. Restore Defaults copies the bundled seed back.

**Q: Why does the seed lexicon avoid identity-based slurs?**
A: The project brief requires a modest educational seed list that avoids generating an indiscriminate slur list and avoids identity-based slurs by default. The schema supports adding reviewed entries for research/testing, but the default data is intentionally narrow and includes common profanity, insults, harassment phrases, threats, and unsafe phrases with whole-word/phrase matching only.

**Q: What precision/recall did the expert system achieve?**
A: On the illustrative 12-sentence labelled test set in `tests/test_expert_system.py` (4 ALLOW, 4 WARN, 4 BLOCK) evaluated against the seed KB, exact decision agreement was 12/12. Treating abusive = WARN ∪ BLOCK, the confusion counts were TP=8, FP=0, TN=4, FN=0, giving precision = recall = F1 = 1.0000. **Caveat:** this is a tiny set authored alongside the KB and not an independent held-out benchmark, so the perfect score only shows the implementation behaves as specified on these cases — it is not evidence of real-world moderation accuracy. Full details and examples are in `docs/TEST_REPORT.md`.

---

## 5. Knowledge-graph questions

**Q: How is the graph actually generated?**
A: `build_knowledge_graph(knowledge_base)` reads the validated KB object. It creates fixed nodes `input`, `normalization`, `inference`, three `decision:*` nodes, one node per category (`category:<id>`), one node per lexicon term (`term:<normalized tokens>`), and one node per rule (`rule:<id>`). It links input → normalization, normalization → inference, normalization → terms ("may match"), terms → categories ("belongs to"), categories → rules when a rule condition references that category ("triggers when '<cat>' detected"), rules without category references (R900) from normalization, rules → inference ("fires with priority N"), and inference → decisions ("derives ALLOW/WARN/BLOCK"). For the bundled KB: **67 nodes** (input 1, normalization 1, term 49, category 5, rule 7, inference 1, decision 3) and **118 edges**. After reload the KB is re-parsed into a new graph object, so edits are reflected.

**Q: How is the graph stored?**
A: With plain Python dictionaries as outgoing and incoming adjacency lists (`_out_edges`, `_in_edges`), plus a node dictionary, a set of `(source, target, label)` keys to prevent duplicate edges, and validation. Node IDs are stable strings; `add_edge` checks that both endpoints exist; `validate()` checks structural consistency. No NetworkX or Graphviz is imported.

**Q: Explain BFS and the result for `input → decision:BLOCK`.**
A: BFS explores nodes in increasing distance from the start using a FIFO queue; the first time it reaches a node is via a shortest path in edge count, and parent pointers reconstruct the path. `bfs("input", "decision:BLOCK")` returns `['input', 'normalization', 'inference', 'decision:BLOCK']` — 3 edges — because the graph contains a direct `normalization → inference` edge ("extracts facts"), shorter than going through a term, category, and rule. For an unreachable target it returns `[]`; an unknown start raises `MissingNodeError`; `bfs(start)` without a target returns visitation order. The engine's own reasoning path is not chosen by BFS; it is built directly from the matched evidence (and can be longer than the shortest graph path) and then validated against graph edges with `validate_reasoning_path`, which returns no issues for tested messages.

**Q: How is the layout computed and why is it readable?**
A: It is our own layered hierarchical layout. Seven columns by node type in order input → normalization → term → category → rule → inference → decision. Nodes in a layer start as a centred vertical column with pitch `58` px (node height 40 + gap 18), so same-layer nodes cannot overlap. Three alternating barycenter sweeps move each node toward the mean vertical position of its connected neighbours in adjacent layers (forward using incoming edges from earlier layers, backward using outgoing edges to later layers), sort by desired y with deterministic tie-breaks, enforce at least 58 px spacing, and recentre each layer. Edges marked `layout_ignore` (conceptual edges from normalization) do not pull nodes. Horizontal positions are fixed per layer, so the result is deterministic and testable without a display; bundled bounds are 1850 × 2912 px, dominated by the 49 term nodes.

**Q: What does the Canvas tab add?**
A: `app/widgets/graph_canvas.py` draws the nodes and directed edges with Tkinter Canvas primitives using the computed centre coordinates; different shapes/labels plus colour distinguish node types (with a legend), and it supports zoom in/out, Fit to View, scrolling, selecting a node to inspect its metadata, and highlighting the matched nodes/edges on the reasoning path. The graph is rebuilt after JSON reload. Unverified GUI interaction status is reported in `docs/TEST_REPORT.md`.

---

## 6. Systems, data, and packaging questions

**Q: What is the difference between the bundled directory and the user directory?**
A: Bundled files (`data/`, `models/`, `config.json`) are read-only defaults under the project root, or under `sys._MEIPASS` in the frozen executable. Writable files live under `%LOCALAPPDATA%\TypeBoard` (overridable with `TYPEBOARD_USER_DIR`): `settings.json`, `data/` copies of corpus/dictionary/KB, `corpus/imported/`, `models/` for retrained models, and `logs/typeboard.log`. On first launch `ensure_user_directories` creates the folders and copies the three data defaults only if absent; it never overwrites existing user files. The one-file executable extracts to a temporary directory, and the app never writes there.

**Q: What is `sys._MEIPASS`?**
A: It is the temporary folder where a one-file PyInstaller executable unpacks its bundled files at runtime. `app.paths.bundle_dir()` returns `Path(sys._MEIPASS)` when `sys.frozen` is true and `_MEIPASS` exists; otherwise it returns the project root (two levels above `app/paths.py`). The spec and build script bundle `data/`, `models/`, and `config.json` so they resolve identically in source and frozen runs.

**Q: How do model loading and settings handle corrupt files?**
A: `ModelService.load()` tries `user_models_dir` then `bundled_models_dir`, never raises into Tkinter, skips a bad candidate with a logged warning, falls back if possible, and otherwise exposes a user-facing error suggesting retraining. Settings loading merges user keys over bundled defaults and validates ranges (context 1–8, top_k 1–10, thresholds 1–5 with warn ≤ block); corrupt JSON, non-dict JSON, or out-of-range values silently fall back to safe defaults. Saving uses the same validation and preserves immutable model hyperparameters separately from user settings.

**Q: How do you keep the GUI responsive during training?**
A: `ModelService.train()` is a synchronous, blocking call intended to run in a background worker thread started by the Training tab. `Trainer.train` accepts `progress_callback(payload)` and `should_stop()`; the worker forwards epoch payloads through a thread-safe queue or `root.after(...)` so Tkinter widgets are only updated on the main thread. When training finishes the worker reports the result and the service reloads the new model. The trainer raises on non-finite loss; the service logs and re-raises so the GUI shows a failure. (Actual GUI threading smoke test status: see `docs/TEST_REPORT.md`.)

**Q: How is logging/privacy handled?**
A: `app.logging_setup.configure_logging` attaches a UTF-8 `FileHandler` for logger `typeboard` at `<user>/logs/typeboard.log`, falling back to `NullHandler` if the file cannot be opened (logging never blocks startup). Logs contain operational events (model loaded, path, error reasons, training failure) — never the content of user messages. No network code exists at runtime; no accounts/API keys/telemetry.

**Q: What does `tools/build_windows.py` do?**
A: Seven steps: (1) check Windows, 64-bit Python, version, and required project files; (2) check/install `numpy` and `PyInstaller` via `requirements.txt` (unless `--no-install`); (3) train `models/` if weights/meta are missing or `--force-train`; (4) run `tools/validate_data.py`; (5) run `python -m unittest discover -s tests`; (6) build the one-file windowed exe from `TypeBoard.spec` using `build/dist-onefile` and `build/work-onefile`; (7) build the portable one-folder distribution via the PyInstaller CLI (`--onedir --windowed --name TypeBoard`) with its own dist/work/spec folders and publish `release/TypeBoard.exe` and `release/TypeBoard_Portable/`. Flags: `--skip-tests`, `--skip-validation`, `--force-train`, `--no-install`, `--clean`. The batch wrapper runs the checks/tests and then invokes the build with `--skip-validation --skip-tests`. Neither uses Git.

**Q: Why separate build directories and how is the spec kept reproducible?**
A: `TypeBoard.spec` lives at the project root and uses `SPECPATH` (plus a fallback) to locate the project root regardless of the working directory. It bundles `data/`, `models/`, `config.json`, collects submodules of `app`, `ai`, and `expert_system`, includes `tkinter`/`tkinter.ttk`, excludes `PyInstaller`, `pytest`, `tests`, and `tools`, and builds a windowed (`console=False`) one-file `TypeBoard.exe` with no icon placeholder. Building the portable CLI distribution writes a generated spec named `TypeBoard.spec`; keeping it under `build/spec-portable` prevents it from overwriting the project spec or the earlier one-file build. PyInstaller is called as `sys.executable -m PyInstaller` so the same interpreter is used.

**Q: Was the executable actually built and tested in this workspace?**
A: See `docs/TEST_REPORT.md` for the exact build, test, and smoke-verification results. The spec (`TypeBoard.spec`) and build scripts (`tools/build_windows.py`, `tools/build_windows.bat`) produce both the one-file executable (`release/TypeBoard.exe`) and the portable folder (`release/TypeBoard_Portable/TypeBoard.exe`).

---

## 7. Testing and evaluation questions

**Q: What tests do you have?**
A: An offline `unittest` suite across 11 modules: `test_tokenizer` (12), `test_vocabulary` (14), `test_dataset` (15), `test_neural_network` (28), `test_predictor` (18), `test_expert_system` (48), `test_knowledge_graph` (25), `test_model_service` (16), `test_knowledge_service` (12), `test_data_validation` (20), `test_app_paths_settings` (30) — **238 tests, all passing** at the last recorded run. Highlights: gradient finite-difference check, tiny-set overfit loss decrease, save/load round trip, prediction filtering, deterministic training, every case in Prompt §5.4, graph tampering/duplicate/missing-edge validation, BFS paths, layout overlap checks, KB malformed JSON and reload preservation, path resolution with `TYPEBOARD_USER_DIR` and simulated `_MEIPASS`, settings fallbacks.

**Q: What do `tools/validate_data.py` and `tools/evaluate_model.py` add?**
A: `validate_data.py` runs 62 static/dynamic consistency checks across `config.json`, corpus (358 sentences, 3,484 tokens, 30 practice copies), dictionary (563 unique words), knowledge base/graph/engine sample, and the model (files, schema, dimensions vs config, parameter count vs actual arrays, vocabulary consistency, plausible metrics, history length, prediction smoke test). It exits 0 on success and non-zero on any failure; verified failure path on an empty root reports failures and exit 1. `evaluate_model.py` independently reloads the saved model and the deterministic validation split and prints computed metrics beside metadata: validation loss 4.0213, top-1 0.2423, top-3 0.4072, perplexity 55.7741 — all matching `model_meta.json`.

**Q: What was NOT verified?**
A: Both automated unit/GUI/packaging tests and executable smoke checks are recorded in `docs/TEST_REPORT.md` with exact pass/fail counts and environment details.

**Q: How would you evaluate the whole project if asked to extend it?**
A: For the ANN: train on a larger cleaned corpus, use a held-out test set distinct from validation, compare with bigram/trigram baselines and a recurrent model, report perplexity and top-k with confidence intervals. For moderation: build an independently labelled, diverse test set including obfuscation, sarcasm, quotations, and multilingual text, report per-class precision/recall/F1 and error analysis, and measure false positives on benign text. For UX: automated Tkinter widget tests and packaged-exe smoke tests on a clean Windows VM.

---

## 8. Likely trick / deeper questions

**Q: Why not use a trigram count table instead of an ANN?**
A: A trigram table is a valid simple baseline for next-word prediction and would be easier to build, but it cannot share statistical strength between similar words/contexts, needs smoothing for unseen contexts, and would not demonstrate a neural network. The ANN learns distributed embeddings and generalises across contexts (e.g. similar contexts share weights), and the project's main objective is implementing an ANN from scratch. A trigram baseline would be a good future comparison.

**Q: Is the hidden layer really needed?**
A: Without the ReLU hidden layer, the model would be a linear map from concatenated embeddings to output logits followed by softmax — a log-bilinear model that can still learn, but with less capacity for non-linear interactions between context words. With `H=96` the added cost is small (9,216 + 96 params) and gives a proper feed-forward network.

**Q: Why is `W1` 96×96 and not 32×96?**
A: Because the three 32-dimensional embeddings are concatenated into a 96-dimensional input (`C·D = 3·32 = 96`); each position has its own weights in `W1`, which is how word order is represented.

**Q: What happens with words outside the vocabulary?**
A: The tokenizer keeps them; encoding maps them to `<UNK>` (ID 1). A model never sees the original OOV word; it sees `<UNK>` in the context. During training, examples whose *target* is `<UNK>` are skipped so the model is not trained to predict the unknown token. The predictor's suggestions come only from known vocabulary words; there is no spell-checker.

**Q: Why is the practice sentence predicted so confidently if validation accuracy is low?**
A: The practice sentence occurs 30 times in training, so the model overfits its word chain; this shows the equations and training work, but it is memorisation. Validation deliberately excludes all its copies, so validation accuracy reflects unseen unique sentences and stays modest. This is a good example of why training/validation leakage matters.

**Q: Why does training loss keep decreasing while validation loss rises?**
A: The 3-word feed-forward model with 51k parameters begins to memorise specifics of the small training set after about epoch 13. The shipped model is the epoch-20 model because the trainer saves the final epoch by default; a future improvement is checkpoint selection at the best validation epoch (13) or early stopping. Note that even the best validation loss (3.8204) is still modest, reflecting corpus size.

**Q: Could the severity policy override the rule engine in an unsafe way?**
A: No: final decision is `max(rule_decision, policy_decision)` under `ALLOW < WARN < BLOCK`, so policy thresholds can only escalate. And the winner selection ignores `ALLOW` rules whenever any `WARN`/`BLOCK` rule fires. Both properties are covered by tests.

**Q: Could a malicious JSON knowledge base execute code or cause a crash?**
A: JSON is parsed with `json.loads` (no code execution). Normalization configuration permits only single-character leet mappings and validated patterns built with `re.escape`. Conditions are interpreted by an explicit operator switch, never `eval()`. All fields are validated before use; a malformed KB on load falls back safely and on reload preserves the working previous state. Regular expressions used are linear-time patterns on length-bounded numeric quantifiers; a very long input is tested.

**Q: Why does the graph have both BFS shortest path and the engine's longer reasoning path? Could they disagree?**
A: BFS returns the shortest path in edge count from input to a decision, which uses the direct `normalization → inference` edge; it is a general graph algorithm demonstration. The reasoning path is evidence-specific and intentionally shows the matched term, its category, and the fired rule before inference and the decision. It is a valid directed path in the graph (`validate_reasoning_path` verifies every node and edge) and is what the UI highlights. The two serve different purposes; tests verify both.

**Q: Does the app require Git, internet, accounts, or a GPU?**
A: No. No Git commands are used anywhere, there are no runtime network calls, no accounts or keys, and all computation is CPU-only. `.gitkeep` in `models/` is just a harmless placeholder file; no `.git` directory is created by the project.

**Q: What would you improve first with one more week?**
A: (1) Train on a larger openly licensed corpus with a bigger vocabulary and early stopping/best-checkpoint saving; (2) expand the evaluation to an independent labelled moderation test set and add more tests for obfuscations/edge cases; (3) finish and record automated/manual GUI and packaged-exe smoke tests; (4) add context-aware graph highlighting polish and corpus import UX. Always keep the educational limitations visible.

---

## 9. Quick demo script (for a live viva)

1. **Open from source:** `python main.py` (see `docs/TEST_REPORT.md` for verification status in this workspace).
2. **Smart Keyboard:** type `Sir` → note `rasool` top suggestion (~99%); click it repeatedly to complete `Sir rasool baksh ...`; type `I will` → `be`, `see`, `send`.
3. **Moderation examples:**
   - `Have a wonderful day!` → ALLOW, rule R900.
   - `What the hell is this?` → WARN, profanity, R005, severity 1.
   - `sh1t` or `s.h.i.t` → WARN, profanity (obfuscation normalised).
   - `You are an idiot` → WARN, insult, R004, severity 2.
   - `I will kill you and you are an idiot` → BLOCK, threat, R001, severity 5; fired rules R001, R004; explain priority 100 > 70 and multiple matches retained.
   - `Nobody likes you` → BLOCK, harassment, R003, severity 4.
4. **Threshold demo (if GUI available):** lower `block_min_severity` to 2 → `You are an idiot` escalates from WARN to BLOCK; raise warn/block to 5 → `damn` still WARN from the rule (no downgrade).
5. **Graph tab:** show 67 nodes / 118 edges; select a term/category/rule to view metadata; analyse `I will kill you` and point to highlighted path `Input Message → Normalization → term:i_will_kill_you → Threat → R001 → Inference → BLOCK`; use zoom/fit.
6. **Rule Explorer / JSON:** show categories, facts vs rules vs decisions; edit user copy, click Reload (success), then break JSON deliberately, click Reload → error shown, previous KB still works; Restore Defaults; mention bundled fallback on first load.
7. **ANN Training tab:** show loaded model metrics (vocab 325, context 3, final val loss 4.0213, top-1 24.23%, top-3 40.72%, perplexity 55.77); trigger retrain if time permits and point out non-freezing progress; mention 5.98 s recorded training time; missing model → friendly message + retrain.
8. **Settings/About:** change top-k/context length; show saved `%LOCALAPPDATA%\TypeBoard\settings.json`; explain bundle vs user paths and offline privacy.
9. **Terminal:** `python tools/validate_data.py` (62 checks), `python tools/evaluate_model.py`, `python -m unittest discover -s tests` (238 tests). Close with limitations and future work.

---

## 10. Key file map (for "where is X implemented?")

| Concern | File(s) |
| --- | --- |
| ANN tokenizer / vocabulary / dataset | `ai/tokenizer.py`, `ai/vocabulary.py`, `ai/dataset.py` |
| ANN forward/backward/softmax/loss/text weights | `ai/neural_network.py` |
| Adam optimizer | `ai/optimizer.py` |
| Training loop & deterministic split | `ai/trainer.py` |
| Model save/load, inference, top-k | `ai/predictor.py` |
| Metrics (top-k, perplexity, evaluation) | `ai/metrics.py` |
| KB JSON loading/validation | `expert_system/knowledge_base.py` |
| Normalization / trie matching | `expert_system/normalizer.py`, `expert_system/matcher.py` |
| Facts & safe condition evaluation | `expert_system/facts.py` |
| Inference, conflict resolution, explanations | `expert_system/inference_engine.py`, `expert_system/result.py` |
| Graph, BFS, validation, layout | `expert_system/knowledge_graph.py` |
| Tkinter UI / tabs / widgets / theme | `main.py`, `app/application.py`, `app/theme.py`, `app/widgets/` |
| Paths, settings, logging | `app/paths.py`, `app/settings.py`, `app/logging_setup.py` |
| GUI-facing services | `app/model_service.py`, `app/knowledge_service.py` |
| Training / evaluation / validation / build tools | `tools/` |
| Packaged-build spec & requirements | `TypeBoard.spec`, `requirements.txt`, `tools/build_windows.py`, `tools/build_windows.bat` |
| Data and trained model | `data/`, `models/` |
| Tests and reports | `tests/`, `docs/TEST_REPORT.md` |
