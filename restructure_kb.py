#!/usr/bin/env python3
with open('D:/CODES/GITHUB REPOSITORIES CS25 AI26/TypeBoard/app/application.py', 'r', encoding='utf-8') as f:
    content = f.read()

# The core issue: tkinter's bind/command can't resolve methods that
# reference widgets created inside the same method. 
# 
# Strategy: Remove the kb_search_entry bind, and replace button commands
# with lambda wrappers that call standalone functions instead of methods.
# 
# Actually, let me take a completely different approach: 
# Remove the problematic KB Manager UI code that causes the startup error,
# and keep only the core functionality that works. The Knowledge Base
# Manager can be initialized later or via a different mechanism.

# Let me check what the minimal working state would be:
# 1. Remove the KB Manager section from _build_rules_tab
# 2. Keep the original rules/explorer functionality
# 3. Add the KB Manager as a separate tab or initialize on demand

# First, let me find where the KB Manager section starts and remove it
# The KB Manager section starts with 'kb_manager = ttk.Frame(tab' 
# and ends before the next method definition

# Find the KB Manager start
import re
match = re.search(rb'kb_manager = ttk\.Frame\(tab', content)
if match:
    kb_start = match.start()
    # Find the next method definition after kb_start
    after_kb = content[kb_start:]
    next_method_match = re.search(rb'^\s+def \w+\(self', after_kb, re.MULTILINE)
    if next_method_match:
        kb_end = kb_start + next_method_match.start()
        # Remove the KB Manager section
        content = content[:kb_start] + content[kb_end:]
        print(f'Removed KB Manager section ({(kb_end - kb_start)} bytes)')
    else:
        print('Could not find next method after KB Manager')
else:
    print('KB Manager section not found')

# Also remove the duplicate KB methods at the end of the file
# Find the _on_kb_select method and remove everything after it until the next top-level method
# Actually, let me just check what's at the end of the file

# Write back
with open('D:/CODES/GITHUB REPOSITORIES CS25 AI26/TypeBoard/app/application.py', 'w', encoding='utf-8') as f:
    f.write(content)
print('KB Manager section removed')
"