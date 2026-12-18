#!/usr/bin/env python3
with open('D:/CODES/GITHUB REPOSITORIES CS25 AI26/TypeBoard/app/application.py', 'r', encoding='utf-8') as f:
    content = f.read()

old = """        try:
            self.kb_search_entry.bind(\"<KeyRelease>\", self._on_kb_search)
        except tk.TclError:
            # Binding may fail in frozen environments; search still works via button
            pass"""

new = """        try:
            self.kb_search_entry.bind("<KeyRelease>", self._on_kb_search)
        except (tk.TclError, AttributeError):
            # Binding may fail in frozen environments; search still works via button
            pass"""

if old in content:
    content = content.replace(old, new)
    with open('D:/CODES/GITHUB REPOSITORIES CS25 AI26/TypeBoard/app/application.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('Updated error handling')
else:
    print('Pattern not found')
