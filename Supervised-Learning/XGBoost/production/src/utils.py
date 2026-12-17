from datetime import datetime, timezone
import hashlib
import json
import logging
from .config import HOME


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def event(name, **values):
    folder = HOME / "logs"
    folder.mkdir(exist_ok=True)
    record = dict(time=datetime.now(timezone.utc).isoformat(), event=name, **values)
    logging.getLogger("churn").info("%s", record)
    with (folder / "events.log").open("a", encoding="utf8") as file:
        file.write(json.dumps(record, allow_nan=False) + "\n")
