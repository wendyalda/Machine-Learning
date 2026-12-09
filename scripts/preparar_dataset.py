"""Valida el ZIP original, extrae de forma segura y audita las particiones."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from PIL import Image
from modulos.config import DATOS_DIR, CLASES_ORIGEN, resolver_imagen, guardar_recurso_local
from modulos.datos import verificar_particiones, huella_filas
from modulos.recursos import (ANIMALS10_BYTES, ANIMALS10_SHA256, ANIMALS10_MD5,
                              hashes_archivo, extraer_zip_seguro, inspeccionar_zip)
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def auditar_fotografia(item):
    ruta, path, split, label = item
    error = None
    width = height = None
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
    except (OSError, ValueError) as e:
        error = str(e)
    return {"ruta": ruta, "ruta_relativa": f"{CLASES_ORIGEN[label]}/{Path(path).name}",
            "etiqueta": label, "conjunto": split, "sha256": sha256(path),
            "bytes": Path(path).stat().st_size, "ancho": width, "alto": height, "error": error}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", required=True)
    p.add_argument("--destino", type=Path, default=DATOS_DIR / "animals10")
    args = p.parse_args()
    h = hashes_archivo(args.zip)
    if (h["bytes"], h["sha256"], h["md5"]) != (ANIMALS10_BYTES, ANIMALS10_SHA256, ANIMALS10_MD5):
        raise ValueError("El archivo no coincide con el dataset original verificado.")
    print("Tamaño, SHA-256 y MD5 correctos.", flush=True)
    if args.destino.exists():
        marker = args.destino / "origen_verificado.json"
        if not marker.is_file() or __import__('json').loads(marker.read_text())["sha256"] != h["sha256"]:
            raise FileExistsError("Destino existente sin procedencia validada; no se sobrescribe.")
        zip_report = inspeccionar_zip(args.zip)
        print("Destino verificado ya extraído; se audita sin sobrescribir.", flush=True)
    else:
        zip_report = extraer_zip_seguro(args.zip, args.destino)
        guardar_json(args.destino / "origen_verificado.json", h)
    root = args.destino / "raw-img"
    categories = sorted(p.name for p in root.iterdir() if p.is_dir())
    if categories != sorted(CLASES_ORIGEN):
        raise ValueError(f"Categorías inesperadas: {categories}")
    frames = verificar_particiones()
    work, missing, label_errors = [], [], []
    for split, df in frames.items():
        for row in df.itertuples():
            local = resolver_imagen(row.ruta, root)
            if local is None:
                missing.append(row.ruta)
            else:
                if local.parent.name != CLASES_ORIGEN[row.etiqueta]:
                    label_errors.append(row.ruta)
                work.append((row.ruta, local, split, row.etiqueta))
    physical = [p for c in categories for p in (root / c).iterdir() if p.is_file()]
    out = nueva_ejecucion("dataset")
    guardar_json(out / "zip.json", {**h, **zip_report, "origen": "https://drive.google.com/file/d/1fIXSMdMmoJgKjM5jlEHigflY2kEx3gWY/view"})
    results = []
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(auditar_fotografia, work), start=1):
            results.append(result)
            if i % 3000 == 0:
                print(f"Fotografías verificadas: {i}/{len(work)}", flush=True)
    table = pd.DataFrame(results)
    table.to_csv(out / "inventario_imagenes.csv", index=False)
    duplicates = table[table.sha256.duplicated(keep=False)].sort_values("sha256")
    duplicates.to_csv(out / "duplicados_contenido.csv", index=False)
    cross = duplicates.groupby("sha256").conjunto.nunique()
    cross_hashes = cross[cross > 1].index.tolist()
    extras = set(p.resolve() for p in physical) - {Path(item[1]).resolve() for item in work}
    report = {"dataset": str(root), "zip": h, "imagenes_fisicas": len(physical),
        "categorias": dict(Counter(p.parent.name for p in physical)),
        "particiones": {s: {"n": len(d), "filas_sha256": huella_filas(d)} for s, d in frames.items()},
        "faltantes": missing, "etiquetas_incorrectas": label_errors,
        "corruptas": table.loc[table.error.notna(), ["ruta", "error"]].to_dict("records"),
        "archivos_sin_referencia": [str(p.relative_to(root)) for p in sorted(extras)],
        "filas_con_contenido_duplicado": len(duplicates), "grupos_duplicados": int(duplicates.sha256.nunique()),
        "grupos_duplicados_entre_particiones": len(cross_hashes),
        "segundos_auditoria_imagenes": perf_counter() - start}
    guardar_json(out / "dataset.json", report)
    if missing or label_errors or report["corruptas"] or len(physical) != 26179 or extras:
        raise ValueError(f"Dataset con incidencias; consulte {out}")
    guardar_recurso_local('inventario_dataset', out)
    print(f"Dataset validado: {out}", flush=True)


if __name__ == "__main__":
    main()
