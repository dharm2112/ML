import json
import logging
import sys

from loan import load, predict

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rows = json.load(sys.stdin) if "--stdin" in sys.argv else [
        {"income": 4800, "debt": 1200, "history_years": 4}]
    print(json.dumps(predict(load(), rows)))
