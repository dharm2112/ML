from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for folder in ("production", "from-scratch", "examples", "sklearn"):
    sys.path.insert(0, str(ROOT / folder))
