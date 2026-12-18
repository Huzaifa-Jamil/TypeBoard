#!/usr/bin/env python3
import os

filepath = r"D:\CODES\GITHUB REPOSITORIES CS25 AI26\TypeBoard\app\application.py"

# Read the file
with open(filepath, "r", encoding="utf-8") as f:
    lines = f.readlines()

# Print lines 3262-3270 for debugging
for i in range(3261, min(3275, len(lines))):
    print(f"{i+1}: {lines[i].rstrip()}")

# Fix the broken f.write line
# The issue is that line 3264 has f.write(" with an opening quote but no closing quote
# Line 3265 has ") on its own
# We need to combine them into:                f.write("\n")

for i in range(len(lines)):
    if i >= 3262 and i <= 3266:
        line = lines[i].rstrip()
        print(f"Processing line {i+1}: {repr(line)}")
        if 'f.write("' in line and i + 1 < len(lines):
            next_line = lines[i+1].rstrip()
            print(f"Next line {i+2}: {repr(next_line)}")
            # Check if next line is just ")" or contains it
            if next_line == '")' or next_line.endswith('")'):
                # Fix: replace current line and adjust next
                lines[i] = '                f.write("\\n")\n'
                # Remove the ")" from next line - need to be careful
                # The next line might be: ")" or have other content before/after
                if '")' in next_line:
                    # Remove the first occurrence of ")"
                    lines[i+1] = next_line[:next_line.index('")')] + next_line[next_line.index('")')+2:]
                print(f"Fixed! Combining lines {i+1} and {i+2}")
                break

# Write back
with open(filepath, "w", encoding="utf-8") as f:
    f.writelines(lines)

print("Fix complete. Checking syntax...")
# Verify the fix
with open(filepath, "r", encoding="utf-8") as f:
    check_content = f.read()

# Check for the specific error pattern
if 'f.write("' in check_content and check_content.count('"') % 2 == 0:
    print("Quote balance looks OK")
else:
    print("Quote balance may still be issue")
    # Count quotes
    qcount = check_content.count('"')
    print(f"Total double quotes: {qcount}")
