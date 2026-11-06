"""Single writer for reports/metrics.json: each notebook merges its own section."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import FIGURES, METRICS_PATH


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return _jsonable(o.to_dict(orient="records"))
    if isinstance(o, pd.Series):
        return _jsonable(o.to_dict())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def update_metrics(section: str, payload) -> None:
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    data[section] = _jsonable(payload)
    METRICS_PATH.write_text(json.dumps(data, indent=2))


def read_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text())


def savefig(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=130, bbox_inches="tight")
