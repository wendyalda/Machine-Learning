import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from modulos.config import EXPERIMENTOS_DIR


def versiones():
    result = {}
    for p in ["tensorflow", "keras", "scikit-learn", "streamlit", "numpy", "pandas", "Pillow", "joblib", "plotly", "umap-learn"]:
        try:
            result[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            result[p] = "ausente"
    return result


def nueva_ejecucion(nombre, output=None):
    path = Path(output) if output else EXPERIMENTOS_DIR / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{nombre}"
    path.mkdir(parents=True, exist_ok=False)
    guardar_json(path / "entorno.json", versiones())
    return path


def guardar_json(path, data):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=convert, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
