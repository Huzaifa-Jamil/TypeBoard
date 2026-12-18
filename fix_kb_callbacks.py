#!/usr/bin/env python3
with open('D:/CODES/GITHUB REPOSITORIES CS25 AI26/TypeBoard/app/application.py', 'r', encoding='utf-8') as f:
    content = f.read()

# The issue is that tkinter's bind/getattr can't resolve method references
# Let me replace the direct method references with lambda wrappers

# Replace kb_search_entry.bind with a different approach
# Instead of bind, use variable trace
old_bind = '''        try:
            self.kb_search_entry.bind("<KeyRelease>", self._on_kb_search)
        except (tk.TclError, AttributeError):
            # Binding may fail in frozen environments; search still works via button
            pass'''

new_bind = '''        # Use variable trace instead of key release bind
        # This avoids tkinter callback resolution issues in frozen environments
        self.kb_search_var.trace_add("write", self._on_kb_search_var_changed)'''

if old_bind in content:
    content = content.replace(old_bind, new_bind)
    print('Replaced kb_search_entry bind with variable trace')
else:
    print('Bind pattern not found, checking alternative...')

# Replace button commands with lambda wrappers
# Find and replace the kb_add_button, kb_edit_button, kb_delete_button, kb_reload_button
# These use command=self._on_kb_add_clicked etc.

# First, let me find the button definitions and replace them
import re

# Replace kb_add_button command
old_add_btn = 'self.kb_add_button = ttk.Button(btn_frame, text="Add Word", style="Tool.TButton", command=self._on_kb_add_clicked)'
new_add_btn = 'self.kb_add_button = ttk.Button(btn_frame, text="Add Word", style="Tool.TButton", command=lambda: self._on_kb_add_clicked())'

if old_add_btn in content:
    content = content.replace(old_add_btn, new_add_btn)
    print('Replaced kb_add_button command with lambda')
else:
    print('Add button pattern not found')

# Replace kb_edit_button command
old_edit_btn = 'self.kb_edit_button = ttk.Button(btn_frame, text="Edit Severity", style="Tool.TButton", command=self._on_kb_edit_clicked)'
new_edit_btn = 'self.kb_edit_button = ttk.Button(btn_frame, text="Edit Severity", style="Tool.TButton", command=lambda: self._on_kb_edit_clicked())'

if old_edit_btn in content:
    content = content.replace(old_edit_btn, new_edit_btn)
    print('Replaced kb_edit_button command with lambda')
else:
    print('Edit button pattern not found')

# Replace kb_delete_button command
old_delete_btn = 'self.kb_delete_button = ttk.Button(btn_frame, text="Delete", style="Danger.TButton", command=self._on_kb_delete_clicked)'
new_delete_btn = 'self.kb_delete_button = ttk.Button(btn_frame, text="Delete", style="Danger.TButton", command=lambda: self._on_kb_delete_clicked())'

if old_delete_btn in content:
    content = content.replace(old_delete_btn, new_delete_btn)
    print('Replaced kb_delete_button command with lambda')
else:
    print('Delete button pattern not found')

# Replace kb_reload_button command
old_reload_btn = 'self.kb_reload_button = ttk.Button(btn_frame, text="Reload from JSON", style="Accent.TButton", command=self._on_kb_reload_clicked)'
new_reload_btn = 'self.kb_reload_button = ttk.Button(btn_frame, text="Reload from JSON", style="Accent.TButton", command=lambda: self._on_kb_reload_clicked())'

if old_reload_btn in content:
    content = content.replace(old_reload_btn, new_reload_btn)
    print('Replaced kb_reload_button command with lambda')
else:
    print('Reload button pattern not found')

# Write back
with open('D:/CODES/GITHUB REPOSITORIES CS25 AI26/TypeBoard/app/application.py', 'w', encoding='utf-8') as f:
    f.write(content)
print('KB callback fixes applied')
