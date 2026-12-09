"""Rutas portables y contrato de clases compartido por todas las aplicaciones."""
import os
import json
from pathlib import Path, PurePosixPath

BASE_DIR = Path(__file__).resolve().parents[1]
DATOS_DIR = BASE_DIR / "datos"
MODELOS_DIR = BASE_DIR / "modelos"
ARTEFACTOS_DIR = BASE_DIR / "artefactos"
EXPERIMENTOS_DIR = BASE_DIR / "experimentos"
CNN_PATH = MODELOS_DIR / "modelo_cnn_animales.keras"
CLASES = ["Perro", "Caballo", "Elefante", "Mariposa", "Gallina", "Gato",
          "Vaca", "Oveja", "Araña", "Ardilla"]
CLASES_ORIGEN = ["cane", "cavallo", "elefante", "farfalla", "gallina", "gatto",
                 "mucca", "pecora", "ragno", "scoiattolo"]
NOMBRES_CLASES = [f"{es} ({it})" for es, it in zip(CLASES, CLASES_ORIGEN)]
SEED = 42


def recurso_local(nombre):
    config = DATOS_DIR / "recursos_locales.json"
    if not config.is_file():
        return None
    value = json.loads(config.read_text(encoding="utf-8")).get(nombre)
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else BASE_DIR / path


def guardar_recurso_local(nombre, ruta):
    config = DATOS_DIR / "recursos_locales.json"
    data = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
    path = Path(ruta).resolve()
    data[nombre] = str(path.relative_to(BASE_DIR)) if path.is_relative_to(BASE_DIR) else str(path)
    temp = config.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(config)


MOBILE_PATH = Path(os.environ.get('ANIMALLENS_MOBILENET',str(recurso_local('modelo_mobilenet') or MODELOS_DIR/'mobilenetv2_animales.keras'))).expanduser()


def raiz_dataset():
    """La variable apunta a raw-img o al directorio que lo contiene."""
    candidates = [Path(os.environ["ANIMALLENS_DATASET"]).expanduser()] if os.getenv("ANIMALLENS_DATASET") else []
    candidates += [DATOS_DIR / "animals10", BASE_DIR / "raw-img", BASE_DIR / "Animals-10", BASE_DIR / "animals10"]
    for p in candidates:
        if (p / "raw-img").is_dir():
            return p / "raw-img"
        if p.is_dir() and any((p / c).is_dir() for c in CLASES_ORIGEN):
            return p
    return None


def resolver_imagen(ruta, raiz=None):
    """Remapea rutas Colab/Windows sin buscar por basename ni mezclar clases."""
    ruta = str(ruta).replace("\\", "/")
    direct = Path(ruta).expanduser()
    if direct.is_file():
        return direct
    relative = BASE_DIR / direct
    if relative.is_file():
        return relative
    root = Path(raiz) if raiz is not None else raiz_dataset()
    if root is None:
        return None
    parts = PurePosixPath(ruta).parts
    for i, part in enumerate(parts):
        if part in CLASES_ORIGEN and i + 2 == len(parts):
            candidate = root / part / parts[-1]
            if candidate.is_file():
                return candidate
    return None
