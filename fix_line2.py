#!/usr/bin/env python3
import os

filepath = r"D:\CODES\GITHUB REPOSITORIES CS25 AI26\TypeBoard\app\application.py"

# Read the file
with open(filepath, "r", encoding="utf-8") as f:
    lines = f.readlines()

# Find and fix all broken f.write("\n) patterns
# Pattern: line with f.write(" followed by line with ")\n
for i in range(len(lines)):
    if i + 1 < len(lines):
        current = lines[i].rstrip()
        next_line = lines[i+1].rstrip()
        # Check if current has f.write(" and next has ")\n
        if 'f.write("' in current and next_line == '")':
            # Fix: replace current line with f.write("\n") and remove the ")" from next
            lines[i] = '                f.write("\\n")\n'
            # Fix next line: remove the ")\n - just keep the rest after ")"
            # The next line is just ")" so we'll make it empty or keep it as comment
            lines[i+1] = ""
            print(f"Fixed broken f.write at line {i+1}")
            # Skip the next line since we've already processed it
            # i += 1  # Don't increment i here since the for loop does that

# Write back
with open(filepath, "w", encoding="utf-8") as f:
    f.writelines(lines)

print("All fixes applied. Checking syntax...")
# Verify
with open(filepath, "r", encoding="utf-8") as f:
    content = f.read()

# Check for remaining f.write(" patterns that might be broken
import re
# Find all f.write( patterns
matches = re.findall(r'f\.write\([^)]*\)', content)
print(f"Found {len(matches)} f.write() patterns")

# Check quote balance
qcount = content.count('"')
print(f"Total double quotes: {qcount} (even: {qcount % 2 == 0})")

# Try to compile
import py_compile
try:
    py_compile.compile(filepath, doraise=True)
    print("Syntax check PASSED")
except py_compile.PyCompileError as e:
    print(f"Syntax check FAILED: {e}")
    # Show the error line
    lines = content.split('\n')
    for i, line in enumerate(lines):
        if 'f.write(' in line.lower():
            print(f"  Line {i+1}: {line[:80]}")
