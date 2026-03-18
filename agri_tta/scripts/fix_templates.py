#!/usr/bin/env python3
"""Fix templates font + regenerate figs 4-2 through 4-10"""
import os, sys, glob

TPL_DIR = '/home/deploy/weatherxrx/LargeMicro4090/code/templates'

# Patch all templates: replace Times New Roman with Liberation Serif
for py in glob.glob(os.path.join(TPL_DIR, '*.py')):
    with open(py, 'r') as f:
        content = f.read()
    if 'Times New Roman' in content:
        content = content.replace("'Times New Roman'", "'Liberation Serif'")
        with open(py, 'w') as f:
            f.write(content)
        print(f'Patched: {os.path.basename(py)}')

print('Font patching done. Now run generate_figures_v3.py')
