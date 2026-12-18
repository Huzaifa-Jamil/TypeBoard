#!/usr/bin/env python3
import os

filepath = r"D:\CODES\GITHUB REPOSITORIES CS25 AI26\TypeBoard\app\application.py"

# Read the file
with open(filepath, "r", encoding="utf-8") as f:
    content = f.read()

# Fix the f-string syntax error at line 3406
# The broken line is:
# f"Are you sure you want to delete "{word}" from the knowledge base?,"
# This is invalid Python because the outer f-string uses double quotes
# but also contains double quotes for the word variable.
# 
# Fix: change to use the variable directly without inner quotes:
# f"Are you sure you want to delete {word} from the knowledge base?,"

old = 'f"Are you sure you want to delete "{word}" from the knowledge base?",'
new = 'f"Are you sure you want to delete {word} from the knowledge base?",'

print(f"Looking for pattern: {repr(old)}")
print(f"Total occurrences: {content.count(old)}")

if old in content:
    content = content.replace(old, new)
    print("Fixed f-string syntax error")
    # Write back
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    print("File updated")
else:
    print("Pattern not found - trying alternative approach")
    # Try to find any similar pattern
    import re
    # Look for f-strings with embedded quotes
    pattern = r'f\"Are you sure you want to delete \".{1,30}\{word\".{1,30}from the knowledge base?,'
    matches = re.findall(pattern, content)
    print(f"Found {len(matches)} matches with regex")

# Try compile after fix
import py_compile
try:
    py_compile.compile(filepath, doraise=True)
    print("Syntax check PASSED")
except py_compile.PyCompileError as e:
    print(f"Syntax check FAILED: {e}")
    # Show surrounding context
    lines = content.split('\n')
    for i, line in enumerate(lines):
        if 'f\"Are you sure' in line or 'f"Are you sure' in line:
            print(f"  Line {i+1}: {line[:100]}")
