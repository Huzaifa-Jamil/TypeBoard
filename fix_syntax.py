#!/usr/bin/env python3
"""Fix syntax error in application.py"""

with open('D:\\CODES\\GITHUB REPOSITORIES CS25 AI26\\TypeBoard\\app\\application.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find and fix the broken f.write line
lines = content.split('\n')
for i, line in enumerate(lines):
    if 'f.write(' in line and line.count('"') % 2 == 1:
        # This line has an odd number of quotes - it's broken
        print(f'Problem at line {i+1}: {repr(line)}')
        # Fix: ensure the line has balanced quotes
        # The line should be:                f.write("\n")
        # Let's replace this line and the next if needed
        if i + 1 < len(lines):
            next_line = lines[i + 1]
            print(f'Next line {i+2}: {repr(next_line)}')
            # Check if next line closes the quote
            if next_line.strip().endswith(')"') or next_line.strip().endswith('")'):
                # Combine them: the current line has f.write(" and next has ")
                # Replace both with the proper single line
                combined = '                f.write("\\n")'
                lines[i] = combined
                lines[i + 1] = '            # Reload the inference engine and graph'
                print('Fixed by combining lines')
                break

fixed_content = '\n'.join(lines)

with open('D:\\CODES\\GITHUB REPOSITORIES CS25 AI26\\TypeBoard\\app\\application.py', 'w', encoding='utf-8') as f:
    f.write(fixed_content)

print('Fix complete')
