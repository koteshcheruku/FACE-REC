# -*- coding: utf-8 -*-
import os
import sys
import cv2 as cv
import numpy as np

people = ["Ben Aflick", "Elton John", "Jerry seifield", "Madonna", "Mindy Kaling"]
p = []

# Preferred path (absolute) that was used previously
default_train_dir = r'C:\Users\kotes\OneDrive\Desktop\Program\projects\FACE\Faces\train'

# Project root (directory containing this script)
project_root = os.path.dirname(os.path.abspath(__file__))

def find_train_dir(root):
    # Look for a directory named 'train' or a 'Faces/train' under the project tree
    for dirpath, dirnames, filenames in os.walk(root):
        # direct 'train' folder
        for d in dirnames:
            if d.lower() == 'train':
                return os.path.join(dirpath, d)
        # 'Faces' containing 'train'
        if 'Faces' in dirnames:
            candidate = os.path.join(dirpath, 'Faces', 'train')
            if os.path.isdir(candidate):
                return candidate
    return None

if os.path.isdir(default_train_dir):
    train_dir = default_train_dir
else:
    # try to discover a reasonable folder within the project
    discovered = find_train_dir(project_root)
    if discovered:
        train_dir = discovered
        print(f"Using discovered train directory: {train_dir}")
    else:
        print("ERROR: Could not find Faces/train directory.")
        print(f"Expected: {default_train_dir}")
        print("Candidate directories under project root:")
        for child in sorted(os.listdir(project_root)):
            print('  -', child)
        print("\nYou can: create the folder, move your dataset there, or tell me the correct path.")
        sys.exit(2)

for i in os.listdir(train_dir):
    p.append(i)
print(p)
