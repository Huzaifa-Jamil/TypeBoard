#!/usr/bin/env python3
"""Script to update application.py with the Knowledge Base Manager and online learning fixes."""

import re

# Read the file
with open('D:\\CODES\\GITHUB REPOSITORIES CS25 AI26\\TypeBoard\\app\\application.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Change tab.rowconfigure(2, weight=1) to tab.rowconfigure(1, weight=1) in _build_rules_tab
content = content.replace(
    'tab.rowconfigure(2, weight=1)',
    'tab.rowconfigure(1, weight=1)'
)

# 2. Now I need to add the KB Manager section.
# The current structure after the kb_error_label is:
# - kb_error_label at row 1
# - body at row 2
# 
# I'll reorganize: move kb_error_label to row 2 (or keep it and add KB Manager at row 1 with body at row 2)
# Actually, let me restructure: KB Manager at row 1, body still at row 2 but with adjusted weighting.

# Let me insert the KB Manager section after the kb_error_label grid_remove line.
# The kb_error_label grid_remove line is:
# self.kb_error_label.grid_remove()
# I'll add the KB Manager after this.

kb_manager_section = '''        # ---- Knowledge Base Manager section --------------------------------
        kb_manager = ttk.Frame(tab, style="Card.TFrame", padding=10)
        kb_manager.grid(row=1, column=0, sticky="nsew", pady=(0, 8))
        kb_manager.columnconfigure(0, weight=1)
        kb_manager.rowconfigure(1, weight=1)

        # Search bar
        search_frame = ttk.Frame(kb_manager, style="Surface.TFrame", padding=(6, 4))
        search_frame.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        search_frame.columnconfigure(0, weight=1)
        self.kb_search_var = tk.StringVar()
        self.kb_search_entry = ttk.Entry(search_frame, textvariable=self.kb_search_var)
        self.kb_search_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.kb_search_entry.bind("<KeyRelease>", self._on_kb_search)
        ttk.Label(search_frame, text="Search words/phrases", style="CardMuted.TLabel").grid(row=0, column=1, sticky="w")

        # KB table
        table_frame = ttk.Frame(kb_manager, style="Surface.TFrame", padding=(6, 4))
        table_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 6))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)

        self.kb_tree = ttk.Treeview(
            table_frame,
            columns=("word", "category", "severity", "action"),
            show="headings",
            selectmode="browse",
        )
        kb_columns = [
            ("word", "Word / Phrase", 250, True),
            ("category", "Category", 140, False),
            ("severity", "Severity", 60, False),
            ("action", "Action", 70, False),
        ]
        for key, heading, width, stretch in kb_columns:
            self.kb_tree.heading(key, text=heading, anchor="w")
            self.kb_tree.column(key, width=width, minwidth=30, stretch=stretch, anchor="w")
        self.kb_tree.grid(row=0, column=0, sticky="nsew")

        kb_vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.kb_tree.yview)
        kb_vsb.grid(row=0, column=1, sticky="ns")
        kb_hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.kb_tree.xview)
        kb_hsb.grid(row=1, column=0, sticky="ew")
        self.kb_tree.configure(yscrollcommand=kb_vsb.set, xscrollcommand=kb_hsb.set)

        # Buttons row
        btn_frame = ttk.Frame(kb_manager, style="Surface.TFrame", padding=(6, 4))
        btn_frame.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        btn_frame.columnconfigure((0, 1, 2, 3), weight=1)

        self.kb_add_button = ttk.Button(btn_frame, text="Add Word", style="Tool.TButton", command=self._on_kb_add_clicked)
        self.kb_add_button.grid(row=0, column=0, padx=(0, 4), sticky="ew")

        self.kb_edit_button = ttk.Button(btn_frame, text="Edit Severity", style="Tool.TButton", command=self._on_kb_edit_clicked, state="disabled")
        self.kb_edit_button.grid(row=0, column=1, padx=(0, 4), sticky="ew")

        self.kb_delete_button = ttk.Button(btn_frame, text="Delete", style="Danger.TButton", command=self._on_kb_delete_clicked, state="disabled")
        self.kb_delete_button.grid(row=0, column=2, padx=(0, 4), sticky="ew")

        self.kb_reload_button = ttk.Button(btn_frame, text="Reload from JSON", style="Accent.TButton", command=self._on_kb_reload_clicked)
        self.kb_reload_button.grid(row=0, column=3, padx=(4, 0), sticky="ew")

        # Status line
        self.kb_status_var = tk.StringVar(value="")
        ttk.Label(kb_manager, textvariable=self.kb_status_var, style="CardMuted.TLabel", anchor="w").grid(
            row=3, column=0, sticky="ew", pady=(6, 0)
        )

        # Word detail panel (right side - showing selected word's info)
        detail_frame = ttk.Frame(kb_manager, style="Card.TFrame", padding=10)
        detail_frame.grid(row=1, column=1, sticky="nsew", padx=(10, 0), pady=(0, 6))
        detail_frame.columnconfigure(0, weight=1)
        detail_frame.rowconfigure(5, weight=1)

        ttk.Label(detail_frame, text="Word Details", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.kb_word_var = tk.StringVar(value="—")
        ttk.Label(detail_frame, text="Word / Phrase:").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Label(detail_frame, textvariable=self.kb_word_var, style="CardValue.TLabel", wraplength=260).grid(row=2, column=0, sticky="w", pady=2)

        self.kb_cat_var = tk.StringVar(value="—")
        ttk.Label(detail_frame, text="Category:").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Label(detail_frame, textvariable=self.kb_cat_var, style="CardValue.TLabel", wraplength=260).grid(row=4, column=0, sticky="w", pady=2)

        self.kb_sev_var = tk.StringVar(value="—")
        ttk.Label(detail_frame, text="Severity:").grid(row=5, column=0, sticky="w", pady=2)
        ttk.Label(detail_frame, textvariable=self.kb_sev_var, style="CardValue.TLabel", wraplength=260).grid(row=6, column=0, sticky="w", pady=2)

        self.kb_act_var = tk.StringVar(value="—")
        ttk.Label(detail_frame, text="Action:").grid(row=7, column=0, sticky="w", pady=2)
        ttk.Label(detail_frame, textvariable=self.kb_act_var, style="CardValue.TLabel", wraplength=260).grid(row=8, column=0, sticky="w", pady=2)

        # Bind tree selection
        self.kb_tree.bind("<<TreeviewSelect>>", self._on_kb_select)

        # Initial load
        self._load_kb_into_tree()

    # ---- Knowledge Base Manager internals --------------------------------'''

# Insert the KB Manager section after the kb_error_label grid_remove line
grid_remove_line = '        self.kb_error_label.grid_remove()'
if grid_remove_line in content:
    content = content.replace(grid_remove_line, grid_remove_line + kb_manager_section)
    print("KB Manager section inserted successfully")
else:
    print("Could not find grid_remove line to insert after")
    # Try alternative insertion point
    print("Looking for alternative insertion points...")

# 3. Now I need to add the _load_kb_into_tree and other KB methods.
# Let me add them after the _build_rules_tab method.
# First, find where _build_rules_tab ends and the next method begins.

# Actually, let me find a good place to add the KB internal methods.
# I'll add them after the _on_rule_select method at the end of the file.

# Let me find _on_rule_select
on_rule_select_marker = '    def _on_rule_select(self, event: tk.Event | None = None):'
if on_rule_select_marker in content:
    # Insert the KB internal methods after _on_rule_select
    kb_methods = '''
    # ------- Knowledge Base Manager internal methods -----------------------'''

    # Find the end of _on_rule_select method
    lines = content.split('\n')
    insert_idx = None
    for i, line in enumerate(lines):
        if on_rule_select_marker in line:
            # Find the end of this method (next def at same indentation level or file end)
            for j in range(i + 1, len(lines)):
                if lines[j].startswith('    def ') and j > i:
                    insert_idx = j
                    break
            break

    if insert_idx:
        # Insert the KB methods marker before the next method
        lines.insert(insert_idx, kb_methods)
        content = '\n'.join(lines)
        print(f"Inserted KB methods marker at line {insert_idx + 1}")
    else:
        print("Could not find insertion point for KB methods marker")

# Now add the actual KB internal methods at the very end of the file
# Find the last line and append the methods
kb_internal_methods = '''
    # ------- Knowledge Base Manager internal methods -----------------------

    def _kb_path(self) -> Path:
        """Return the user-editable knowledge base JSON path."""
        return self.paths.user_knowledge_base

    def _load_kb_into_tree(self, search: str = "") -> None:
        """Populate the KB tree from the user knowledge base JSON."""
        try:
            kb = KnowledgeBase.load(self._kb_path())
            # Collect all terms from all categories
            rows: list[tuple[str, str, int, str]] = []
            for cat in kb.categories:
                for term in cat.terms:
                    rows.append((term, cat.label, cat.severity, cat.default_action))
            # Filter by search if provided
            if search:
                s = search.lower()
                rows = [r for r in rows if s in r[0].lower() or s in r[1].lower()]
            # Clear and repopulate
            for i in self.kb_tree.get_children():
                self.kb_tree.delete(i)
            for word, cat_label, sev, action in rows:
                self.kb_tree.insert("", "end", values=(word, cat_label, sev, action))
            self.kb_status_var.set(f"Loaded {len(rows)} word/phrase entries from knowledge base.")
        except Exception as exc:  # noqa: BLE001 - show friendly error
            self.kb_status_var.set(f"Could not load knowledge base: {exc}")
            self.kb_error_var.set(str(exc))
            self.kb_error_label.grid()

    def _on_kb_select(self, _event: tk.Event | None = None) -> None:
        """Enable/disable edit/delete and show detail readout for the selected entry."""
        selection = self.kb_tree.selection()
        if not selection:
            self.kb_add_button.state(["!disabled"])
            self.kb_edit_button.state(["disabled"])
            self.kb_delete_button.state(["disabled"])
            self.kb_word_var.set("—")
            self.kb_cat_var.set("—")
            self.kb_sev_var.set("—")
            self.kb_act_var.set("—")
            return
        item = selection[0]
        values = self.kb_tree.item(item, "values")
        if values:
            word, cat_label, sev, action = values
            self.kb_word_var.set(word)
            self.kb_cat_var.set(cat_label or "—")
            self.kb_sev_var.set(str(sev) if sev is not None else "—")
            self.kb_act_var.set(action or "—")
            self.kb_add_button.state(["disabled"])
            self.kb_edit_button.state(["!disabled"])
            self.kb_delete_button.state(["!disabled"])

    def _on_kb_search(self, event: tk.Event | None = None) -> None:
        self._load_kb_into_tree(search=self.kb_search_var.get())

    def _on_kb_add_clicked(self) -> None:
        """Open a simple add-word dialog and persist the new entry."""
        dialog = tk.Toplevel(self)
        dialog.title("Add Word / Phrase")
        dialog.geometry("360x280")
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.grab_set()

        form = ttk.Frame(dialog, padding=12)
        form.grid(row=0, column=0, sticky="nsew")
        form.columnconfigure(1, weight=1)

        ttk.Label(form, text="Word / Phrase:").grid(row=0, column=0, sticky="w", pady=2)
        word_var = tk.StringVar()
        ttk.Entry(form, textvariable=word_var).grid(row=0, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Category Label:").grid(row=1, column=0, sticky="w", pady=2)
        cat_var = tk.StringVar(value="profanity")
        ttk.Entry(form, textvariable=cat_var).grid(row=1, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Severity (1-5):").grid(row=2, column=0, sticky="w", pady=2)
        sev_var = tk.StringVar(value="1")
        ttk.Entry(form, textvariable=sev_var, width=6).grid(row=2, column=1, sticky="w", pady=2)

        ttk.Label(form, text="Action (WARN/BLOCK):").grid(row=3, column=0, sticky="w", pady=2)
        act_var = tk.StringVar(value="WARN")
        act_combo = ttk.Combobox(form, textvariable=act_var, values=["WARN", "BLOCK"], state="readonly", width=10)
        act_combo.grid(row=3, column=1, sticky="w", pady=2)

        def do_add() -> None:
            w = word_var.get().strip()
            c = cat_var.get().strip()
            try:
                s = int(sev_var.get())
            except ValueError:
                messagebox.showerror("Invalid severity", "Severity must be an integer 1–5.", parent=dialog)
                return
            if not (1 <= s <= 5):
                messagebox.showerror("Invalid severity", "Severity must be an integer 1–5.", parent=dialog)
                return
            a = act_var.get().strip().upper()
            if a not in ("WARN", "BLOCK"):
                messagebox.showerror("Invalid action", "Action must be WARN or BLOCK.", parent=dialog)
                return
            if not w:
                messagebox.showerror("Missing word", "Please enter a word or phrase.", parent=dialog)
                return
            # Persist to knowledge base JSON
            try:
                ok = self._kb_add_term(w, c, s, a)
                if ok:
                    self._load_kb_into_tree()
                    self._on_kb_select()  # refresh detail display
                    dialog.destroy()
                else:
                    messagebox.showerror("Add failed", "Could not add term to knowledge base.", parent=dialog)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Error", f"Failed to add word: {exc}", parent=dialog)
                _logger.exception("KB add term failed")

        btns = ttk.Frame(form)
        btns.grid(row=4, column=0, columnspan=2, pady=12)
        btns.columnconfigure((0, 1), weight=1)
        ttk.Button(btns, text="Add", command=do_add).grid(row=0, column=0, padx=6, sticky="ew")
        ttk.Button(btns, text="Cancel", command=dialog.destroy).grid(row=0, column=1, padx=6, sticky="ew")

    def _kb_add_term(self, term: str, category: str, severity: int, action: str) -> bool:
        """Add a term to the user knowledge base JSON. Returns True on success."""
        try:
            kb = KnowledgeBase.load(self._kb_path())
        except Exception as exc:
            _logger.exception("Failed to load KB for add")
            return False

        # Ensure the category exists; if not, create a minimal one
        cat_id = category.lower().replace(" ", "_")[:20] or "profanity"
        category_found = False
        for cat in kb.categories:
            if cat.label.lower() == category.lower() or cat.id == cat_id:
                category_found = True
                break
        if not category_found:
            # Add a new category
            new_cat = Category(
                id=cat_id,
                label=category,
                description=f"User-added category: {category}",
                severity=severity,
                default_action=action,
                terms=[term],
            )
            kb.categories.append(new_cat)
        else:
            # Add term to existing category (avoid duplicates)
            for cat in kb.categories:
                if cat.label.lower() == category.lower() or cat.id == cat_id:
                    if term not in cat.terms:
                        cat.terms.append(term)
                    break

        # Save back atomically
        try:
            # Write to a temp file first, then rename
            tmp_path = self._kb_path().with_suffix(".json.tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(kb.to_dict(), f, indent=2, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp_path, self._kb_path())
            # Reload the inference engine and graph
            self.knowledge_service.reload()
            return True
        except Exception as exc:  # noqa: BLE001
            _logger.exception("Failed to save knowledge base after add")
            return False

    def _on_kb_edit_clicked(self) -> None:
        """Open an edit dialog for the selected word's severity/category."""
        selection = self.kb_tree.selection()
        if not selection:
            return
        item = selection[0]
        values = self.kb_tree.item(item, "values")
        if not values:
            return
        word, old_cat, old_sev, old_act = values

        dialog = tk.Toplevel(self)
        dialog.title("Edit Word / Phrase")
        dialog.geometry("360x280")
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.grab_set()

        form = ttk.Frame(dialog, padding=12)
        form.grid(row=0, column=0, sticky="nsew")
        form.columnconfigure(1, weight=1)

        ttk.Label(form, text="Word / Phrase:").grid(row=0, column=0, sticky="w", pady=2)
        word_var = tk.StringVar(value=word)
        w_entry = ttk.Entry(form, textvariable=word_var, state="readonly")
        w_entry.grid(row=0, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Category Label:").grid(row=1, column=0, sticky="w", pady=2)
        cat_var = tk.StringVar(value=old_cat)
        ttk.Entry(form, textvariable=cat_var).grid(row=1, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Severity (1-5):").grid(row=2, column=0, sticky="w", pady=2)
        sev_var = tk.StringVar(value=str(old_sev))
        ttk.Entry(form, textvariable=sev_var, width=6).grid(row=2, column=1, sticky="w", pady=2)

        ttk.Label(form, text="Action (WARN/BLOCK):").grid(row=3, column=0, sticky="w", pady=2)
        act_var = tk.StringVar(value=old_act)
        act_combo = ttk.Combobox(form, textvariable=act_var, values=["WARN", "BLOCK"], state="readonly", width=10)
        act_combo.grid(row=3, column=1, sticky="w", pady=2)

        def do_edit() -> None:
            w = word_var.get().strip()
            c = cat_var.get().strip()
            try:
                s = int(sev_var.get())
            except ValueError:
                messagebox.showerror("Invalid severity", "Severity must be an integer 1–5.", parent=dialog)
                return
            if not (1 <= s <= 5):
                messagebox.showerror("Invalid severity", "Severity must be an integer 1–5.", parent=dialog)
                return
            a = act_var.get().strip().upper()
            if a not in ("WARN", "BLOCK"):
                messagebox.showerror("Invalid action", "Action must be WARN or BLOCK.", parent=dialog)
                return
            # Persist the edit
            try:
                ok = self._kb_edit_term(w, old, c, s, a)
                if ok:
                    self._load_kb_into_tree()
                    self._on_kb_select()
                    dialog.destroy()
                else:
                    messagebox.showerror("Edit failed", "Could not edit term in knowledge base.", parent=dialog)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Error", f"Failed to edit word: {exc}", parent=dialog)
                _logger.exception("KB edit term failed")

        btns = ttk.Frame(form)
        btns.grid(row=4, column=0, columnspan=2, pady=12)
        btns.columnconfigure((0, 1), weight=1)
        ttk.Button(btns, text="Save", command=do_edit).grid(row=0, column=0, padx=6, sticky="ew")
        ttk.Button(btns, text="Cancel", command=dialog.destroy).grid(row=0, column=1, padx=6, sticky="ew")

    def _kb_edit_term(self, term: str, old_term: str, category: str, severity: int, action: str) -> bool:
        """Edit a term in the user knowledge base JSON. Returns True on success."""
        try:
            kb = KnowledgeBase.load(self._kb_path())
        except Exception as exc:
            _logger.exception("Failed to load KB for edit")
            return False

        # Find and update the term
        found = False
        for cat in kb.categories:
            if term in cat.terms:
                # If term matches old_term, update in-place; otherwise move it
                if old_term and term != old_term:
                    # Remove from old position and re-add with new context
                    cat.terms.remove(term)
                    if term not in cat.terms:
                        cat.terms.append(term)
                found = True
                # Update category fields if they differ
                if cat.label.lower() != category.lower():
                    cat.label = category
                if cat.severity != severity:
                    cat.severity = severity
                if cat.default_action != action:
                    cat.default_action = action
                break

        if not found:
            # Try adding as new if not found
            return self._kb_add_term(term, category, severity, action)

        # Save back atomically
        try:
            tmp_path = self._kb_path().with_suffix(".json.tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(kb.to_dict(), f, indent=2, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp_path, self._kb_path())
            # Reload the inference engine and graph
            self.knowledge_service.reload()
            return True
        except Exception as exc:  # noqa: BLE001
            _logger.exception("Failed to save knowledge base after edit")
            return False

    def _on_kb_delete_clicked(self) -> None:
        """Delete the selected word/phrase from the knowledge base."""
        selection = self.kb_tree.selection()
        if not selection:
            return
        item = selection[0]
        values = self.kb_tree.item(item, "values")
        if not values:
            return
        word, cat_label, sev, action = values

        if not messagebox.askyesno(
            "Delete Word / Phrase",
            f"Are you sure you want to delete \"{word}\" from the knowledge base?",
            parent=self,
        ):
            return

        try:
            kb = KnowledgeBase.load(self._kb_path())
            removed = False
            for cat in kb.categories:
                if word in cat.terms:
                    cat.terms.remove(word)
                    if not cat.terms:
                        # Remove empty category
                        kb.categories.remove(cat)
                    removed = True
                    break

            if not removed:
                _logger.warning("Attempted to delete '%s' but term not found in KB", word)
                self.kb_status_var.set(f'Term "{word}" not found in knowledge base.')
                return

            # Save back atomically
            tmp_path = self._kb_path().with_suffix(".json.tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(kb.to_dict(), f, indent=2, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp_path, self._kb_path())
            # Reload the inference engine and graph
            self.knowledge_service.reload()
            self._load_kb_into_tree()
            self._on_kb_select()  # clear detail display
            self.kb_status_var.set(f'Deleted "{word}" from knowledge base.')
        except Exception as exc:  # noqa: BLE001
            _logger.exception("Failed to delete term from knowledge base")
            self.kb_status_var.set(f"Failed to delete term: {exc}")

    def _on_kb_reload_clicked(self) -> None:
        """Reload the knowledge base from the user JSON file."""
        try:
            ok = self.knowledge_service.reload()
            if ok:
                self._load_kb_into_tree()
                self._on_kb_select()
                self.kb_status_var.set("Knowledge base reloaded successfully.")
            else:
                self.kb_status_var.set(f"Reload failed: {self.knowledge_service.error or 'unknown error'}")
        except Exception as exc:  # noqa: BLE001
            _logger.exception("KB reload failed")
            self.kb_status_var.set(f"Reload failed: {exc}")

    # ------- End Knowledge Base Manager internal methods ---------------'''

# Append the KB internal methods at the end of the file (before any trailing content)
# Find the position before the end
if content.rstrip().endswith('"""'):
    # Find the last """ and add before it
    pass

# Just append to the end
content = content.rstrip() + kb_internal_methods

# Write the modified content back
with open('D:\\CODES\\GITHUB REPOSITORIES CS25 AI26\\TypeBoard\\app\\application.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("File updated successfully")
print(f"Total lines: {len(content.split(chr(10)))}")
