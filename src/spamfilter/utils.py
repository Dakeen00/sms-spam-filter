"""Small helpers for saving and loading JSON files."""
import json
from pathlib import Path


def save_json(obj, path):
    """Write obj to path as pretty JSON. Creates the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    """Read a JSON file and return the Python object."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
