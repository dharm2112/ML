"""Resolve the lesson scripts from either the module or production directory."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for folder in ("production", "from-scratch", "sklearn", "examples"):
    sys.path.insert(0, str(ROOT / folder))
