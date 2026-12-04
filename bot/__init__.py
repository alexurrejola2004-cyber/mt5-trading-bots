"""Bot de ruptura del rango asiático para MetaTrader 5."""

import json
from pathlib import Path


def load_config(path: str | Path = "config.json") -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
