from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for directory in ("production", "from-scratch", "sklearn"):
    sys.path.insert(0, str(ROOT / directory))
