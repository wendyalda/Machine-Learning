"""Contratos para comparar representaciones de modelos sobre las mismas filas."""
import json
import hashlib
import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from .config import MODELOS_DIR, recurso_local
from .datos import cargar_features, columnas_pca, verificar_particiones, huella_filas, adjuntar_hash_imagen


def fuentes_disponibles():
    result = {"CNN histórica · PCA65": None}
    for tipo, env in [("CNN", "ANIMALLENS_EMBEDDINGS_CNN"), ("MobileNetV2", "ANIMALLENS_EMBEDDINGS_MOBILENET")]:
        path = ruta_embeddings("cnn" if tipo == "CNN" else "mobilenet")
        if path:
            result[tipo + " · extracción nueva"] = str(path)
    return result


def ruta_embeddings(tipo):
    env = "ANIMALLENS_EMBEDDINGS_CNN" if tipo == "cnn" else "ANIMALLENS_EMBEDDINGS_MOBILENET"
    return Path(os.environ[env]) if os.getenv(env) else recurso_local("embeddings_" + tipo)


def cargar_representacion(carpeta=None, reducida=True):
    if carpeta is None:
        if not reducida:
            local = ruta_embeddings("cnn")
            if local is not None:
                return cargar_representacion(local, False)
            raise FileNotFoundError("No están guardados los embeddings históricos de 256 dimensiones; ejecute extraer_embeddings con las fotografías.")
        df = cargar_features()
        return adjuntar_hash_imagen(df), df[columnas_pca(df)].to_numpy(np.float32), joblib.load(MODELOS_DIR / "pca_model.joblib"), "cnn"
    root = Path(carpeta)
    provenance = json.loads((root / "procedencia.json").read_text())
    df = pd.read_csv(root / "metadata.csv")
    if provenance.get("filas") != huella_filas(df):
        raise ValueError("La huella de las identidades no coincide con la extracción.")
    manifests = verificar_particiones()
    expected = pd.concat([v.assign(conjunto=s) for s, v in manifests.items()])
    joined = df.merge(expected, on=["ruta", "etiqueta", "conjunto"], how="inner", validate="one_to_one")
    if len(joined) != len(expected) or len(df) != len(expected):
        raise ValueError("Representación incompleta o particiones incompatibles.")
    pca = joblib.load(root / "pca_nuevo.joblib")
    if (root / "features.npy").is_file():
        raw = np.load(root / "features.npy", allow_pickle=False, mmap_mode="r")
    else:
        with np.load(root / "embeddings.npz", allow_pickle=False) as data:
            raw = data["features"]
    if len(raw) != len(df) or not np.isfinite(raw).all():
        raise ValueError("Embeddings incompatibles con metadatos.")
    return adjuntar_hash_imagen(df), pca.transform(raw).astype(np.float32) if reducida else raw, pca, provenance["tipo"]


def verificar_modelo_representacion(carpeta, ruta_modelo):
    if carpeta is None:
        return
    expected = json.loads((Path(carpeta) / "procedencia.json").read_text())["modelo_sha256"]
    h = hashlib.sha256()
    with open(ruta_modelo, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError("El modelo cargado no corresponde a los embeddings. Configure el modelo usado en esa extracción.")
