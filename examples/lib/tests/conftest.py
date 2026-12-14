"""Puts examples/ on the import path, so tests import the book's code as `lib` (the way examples do)."""
import os
import sys

EXAMPLES = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)
