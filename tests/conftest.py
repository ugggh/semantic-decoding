import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECODING = os.path.join(ROOT, "decoding")
if DECODING not in sys.path:
    sys.path.insert(0, DECODING)
