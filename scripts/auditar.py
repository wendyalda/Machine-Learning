"""Auditoría repetible que no modifica artefactos ni entrena modelos."""
from pathlib import Path
import subprocess
import warnings
import joblib
import numpy as np
from PIL import Image
from modulos.config import BASE_DIR, CNN_PATH, MODELOS_DIR, raiz_dataset
from modulos.cnn_inference import CNNInferencia
from modulos.datos import verificar_particiones, cargar_features, columnas_pca
from modulos.unsupervised_inference import UnsupervisedInference
from scripts.comun import nueva_ejecucion, guardar_json, versiones, sha256


def main():
    result = {"versiones": versiones(), "rama": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "dataset": str(raiz_dataset()) if raiz_dataset() else None}
    result["particiones"] = {s: len(d) for s, d in verificar_particiones().items()}
    df = cargar_features()
    result["features"] = {"filas": len(df), "componentes": len(columnas_pca(df))}
    p = CNNInferencia()
    if p.modelo is not None:
        im = Image.new("RGB", (128, 128))
        r = p.probabilidades(im)
        result["CNN"] = {"sha256": sha256(CNN_PATH), "parametros": p.modelo.count_params(),
            "smoke_sintetico": r.tolist(), "suma": float(r.sum()), "embedding": list(p.extraer(im).shape)}
        motor = UnsupervisedInference(predictor=p)
        res = motor.procesar_e_inferir(im)
        result["inferencia_no_supervisada"] = None if res is None else {"cluster_k10": res["cluster_k10"], "cluster_k7": res["cluster_k7"], "pca_shape": list(res["features_pca"].shape)}
    else:
        result["CNN_error"] = p.error
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        result["joblib"] = {file.name: type(joblib.load(file)).__name__ for file in MODELOS_DIR.glob("*.joblib")}
        result["advertencias_joblib"] = [str(w.message) for w in ws]
    out = nueva_ejecucion("auditoria")
    guardar_json(out / "auditoria.json", result)
    print(out)


if __name__ == "__main__":
    main()
