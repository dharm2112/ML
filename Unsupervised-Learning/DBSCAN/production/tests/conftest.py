import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in ["production", "from-scratch", "examples"]:
    sys.path.insert(0, str(ROOT / folder))
