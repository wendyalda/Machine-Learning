"""Carga de tablas con identidad estable y particiones verificables."""
import hashlib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from .config import DATOS_DIR, resolver_imagen, recurso_local


def adjuntar_hash_imagen(df):
    """Identidad de contenido para excluir una consulta subida aunque se renombre."""
    root = recurso_local('inventario_dataset')
    if root is None or 'sha256_imagen' in df:
        return df
    path = root / 'inventario_imagenes.csv'
    if not path.is_file():
        return df
    hashes = pd.read_csv(path, usecols=['ruta','sha256']).rename(columns={'sha256':'sha256_imagen'})
    return df.merge(hashes, on='ruta', how='left', validate='one_to_one')


def abrir_imagen(origen):
    try:
        with Image.open(origen) as im:
            im.load()
            return ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as e:
        raise ValueError("No se pudo leer una imagen válida.") from e


def cargar_particion(nombre, directorio=DATOS_DIR, exigir_imagenes=False):
    if nombre not in {"train", "val", "test"}:
        raise ValueError("Partición inválida: use train, val o test.")
    df = pd.read_csv(directorio / f"{nombre}.csv")
    if not {"ruta", "etiqueta"} <= set(df.columns):
        raise ValueError("El manifiesto necesita ruta y etiqueta.")
    if df.ruta.duplicated().any() or not df.etiqueta.isin(range(10)).all():
        raise ValueError("Rutas duplicadas o etiquetas inválidas.")
    if exigir_imagenes:
        resolved = [resolver_imagen(r) for r in df.ruta]
        missing = sum(p is None for p in resolved)
        if missing:
            raise FileNotFoundError(f"Faltan {missing}/{len(df)} fotografías de {nombre}; configure ANIMALLENS_DATASET.")
        df = df.assign(ruta_local=[str(p) for p in resolved])
    return df


def verificar_particiones(directorio=DATOS_DIR):
    frames = {s: cargar_particion(s, directorio) for s in ("train", "val", "test")}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if set(frames[a].ruta) & set(frames[b].ruta):
            raise ValueError(f"Fuga de datos: intersección entre {a} y {b}.")
    return frames


def columnas_pca(df):
    return sorted([c for c in df if c.startswith("PC") and c[2:].isdigit()], key=lambda c: int(c[2:]))


def cargar_features(directorio=DATOS_DIR):
    p = directorio / "resultados_clustering.csv"
    if not p.is_file():
        p = directorio / "features_pca.csv"
    df = pd.read_csv(p)
    cols = columnas_pca(df)
    if not {"ruta", "etiqueta", "conjunto"} <= set(df) or not cols:
        raise ValueError("Tabla de características incompleta.")
    if df.ruta.duplicated().any() or not df.conjunto.isin(["train", "val", "test"]).all():
        raise ValueError("Identidades duplicadas o particiones desconocidas.")
    if not np.isfinite(df[cols].to_numpy()).all():
        raise ValueError("Las características contienen valores no finitos.")
    # Nunca inferir la partición por posición de la fila.
    manifests = verificar_particiones(directorio)
    for split, manifest in manifests.items():
        left = df.loc[df.conjunto == split, ["ruta", "etiqueta"]].set_index("ruta").sort_index()
        right = manifest.set_index("ruta")[["etiqueta"]].sort_index()
        if not left.equals(right):
            raise ValueError(f"Características desalineadas con el manifiesto {split}.")
    return df


def huella_filas(df):
    payload = "\n".join(df.ruta.astype(str))
    return hashlib.sha256(payload.encode()).hexdigest()
