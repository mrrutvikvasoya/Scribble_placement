"""Shared constants for the SmartScribble package."""

IGNORE_INDEX = 255                      # scribble sentinel: pixel is unannotated
CLASS_NAMES = {1: "RV", 2: "MYO", 3: "LV"}
FOREGROUND_CLASSES = (1, 2, 3)
NUM_CLASSES = 4                         # background + RV + MYO + LV
