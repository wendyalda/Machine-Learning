"""Experimentos reproducibles disponibles sin las fotografías originales."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from modulos.config import MODELOS_DIR
from modulos.datos import cargar_features, columnas_pca, huella_filas
from modulos.agrupamiento import ajustar_agrupamiento, metricas_clusters, predecir_dbscan, proyector
from modulos.similitud import BuscadorVisual
from modulos.incertidumbre import DistanciasReferencia, calibrar
from modulos.representaciones import cargar_representacion
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--muestra", type=int, default=1500)
    p.add_argument("--consultas", type=int, default=100)
    p.add_argument("--umap", action="store_true")
    p.add_argument("--carpeta-embeddings", help="Extracción nueva de CNN o MobileNetV2; opcional")
    p.add_argument("--espacio", choices=["pca", "original"], default="pca")
    p.add_argument("--muestra-ward", action="store_true", help="Usa exactamente las 5000 identidades train de Ward histórico")
    args = p.parse_args()
    df, vectors, _, tipo = cargar_representacion(args.carpeta_embeddings, args.espacio == "pca")
    cols = [f"F{i+1}" for i in range(vectors.shape[1])]
    df = pd.concat([df, pd.DataFrame(vectors, columns=cols, index=df.index)], axis=1)
    espacio = f"{tipo}:{args.espacio}:{vectors.shape[1]}D"
    train = df[df.conjunto == "train"]
    val = df[df.conjunto == "val"]
    historic = cargar_features()
    if args.muestra_ward:
        identities = historic.loc[historic.muestra_jerarquico, 'ruta']
        sample = train.set_index('ruta', drop=False).loc[identities].reset_index(drop=True)
        # Recuperar índices del array completo por identidad.
        sample.index = df.reset_index().set_index('ruta').loc[sample.ruta, 'index'].to_numpy()
    else:
        sample = train.sample(min(args.muestra, len(train)), random_state=42)
    validation = val.sample(min(args.consultas, len(val)), random_state=42)
    x, xv = sample[cols].to_numpy(np.float32), validation[cols].to_numpy(np.float32)
    out = nueva_ejecucion("features")
    sample[["ruta", "etiqueta", "conjunto"]].to_csv(out / "muestra_train.csv", index=False)
    validation[["ruta", "etiqueta", "conjunto"]].to_csv(out / "consultas_val.csv", index=False)
    records = []
    common = historic.set_index('ruta').loc[sample.ruta, columnas_pca(historic)].to_numpy(np.float32)
    assignments = sample[['ruta', 'etiqueta', 'conjunto']].copy()
    sizes_records = []
    for name, params in [("K-Means", {"k": 10}), ("K-Means", {"k": 7}), ("Ward", {"k": 10}),
                         ("DBSCAN", {"eps": 3.0}), ("DBSCAN", {"eps": 5.0}), ("HDBSCAN", {"min_cluster_size": 20})]:
        model, labels, elapsed = ajustar_agrupamiento(x, name, **params)
        result = metricas_clusters(x, labels, sample.etiqueta)
        sizes = result.pop("tamanos")
        for group, size in sizes.items():
            sizes_records.append({'algoritmo':name, 'parametros':str(params), 'grupo':group, 'n':size})
        sizes_records.append({'algoritmo':name, 'parametros':str(params), 'grupo':-1, 'n':int((labels<0).sum())})
        assignments[name+'_'+str(params)] = labels
        cm = metricas_clusters(common, labels)
        result.update({'comun_PCA65_silhouette':cm['silhouette'], 'comun_PCA65_davies_bouldin':cm['davies_bouldin']})
        records.append({"algoritmo": name, "parametros": str(params), "particion": "train",
                        "filas_sha256": huella_filas(sample), "segundos_fit": elapsed, **result})
        if name in {"K-Means", "DBSCAN"}:
            vl = model.predict(xv) if name == "K-Means" else predecir_dbscan(model, xv)
            vr = metricas_clusters(xv, vl, validation.etiqueta)
            vr.pop("tamanos")
            records.append({"algoritmo": name, "parametros": str(params), "particion": "val",
                "filas_sha256": huella_filas(validation), "segundos_fit": elapsed, **vr})
    pd.DataFrame(records).to_csv(out / "clustering.csv", index=False)
    assignments.to_csv(out / 'asignaciones_train.csv', index=False)
    pd.DataFrame(sizes_records).to_csv(out / 'tamanos_clusters.csv', index=False)
    # Reproducción de predicción de artefactos originales sobre estas mismas filas.
    checks = {}
    original_checks = [("kmeans_model.joblib", "cluster_kmeans_10"), ("kmeans_codo_model.joblib", "cluster_kmeans_codo")] if args.carpeta_embeddings is None and args.espacio == 'pca' else []
    for file, column in original_checks:
        model = joblib.load(MODELOS_DIR / file)
        predicted = model.predict(x.astype(model.cluster_centers_.dtype))
        checks[file] = {"coincidencia_csv": float((predicted == sample[column]).mean()), "n": len(sample)}
    search = BuscadorVisual(train[cols].to_numpy(np.float32), train)
    retrieval = search.evaluar(xv, validation, k=10)
    retrieval.to_csv(out / "recuperacion.csv", index=False)
    guardar_json(out / "recuperacion_resumen.json", {"particion": "val", "n": len(validation), "k": 10,
        "espacio": espacio, "metrica": "cosine", "precision_at_k": float(retrieval.precision_at_k.mean()),
        "recall_at_k": float(retrieval.recall_at_k.mean()), "mAP_at_k_truncada": float(retrieval.ap_at_k.mean()),
        "consulta_ms_media": float(retrieval.consulta_ms.mean())})
    # Calibración geométrica real: train como referencia, toda val como calibración.
    ref = DistanciasReferencia().fit(train[cols].to_numpy(np.float32), train.etiqueta.to_numpy())
    scores = ref.scores(val[cols].to_numpy(np.float32))
    calibrations = {name: calibrar(values, name, huella_filas(val)).to_dict() for name, values in scores.items()}
    pca_path = Path(args.carpeta_embeddings) / "pca_nuevo.joblib" if args.carpeta_embeddings else MODELOS_DIR / "pca_model.joblib"
    guardar_json(out / "calibracion_distancias.json", {"espacio": espacio, "referencia": huella_filas(train),
                 "pca_sha256": sha256(pca_path), "indicadores": calibrations})
    if args.umap:
        # UMAP de visualización se ajusta sólo en la muestra train y luego transforma val.
        umap = proyector(x, "UMAP", 3)
        np.savez_compressed(out / "umap.npz", train=umap.embedding_, val=umap.transform(xv))
        joblib.dump(umap, out / "umap_visualizacion.joblib")
    guardar_json(out / "protocolo.json", {"semilla": 42, "train_n": len(sample), "val_n": len(validation),
        "train_filas_sha256": huella_filas(sample), "val_filas_sha256": huella_filas(validation),
        "espacio_ajuste": espacio + ", euclidiano sin escalado adicional",
        "carpeta_embeddings": args.carpeta_embeddings,
        "muestra_Ward_historica": args.muestra_ward,
        "espacio_comun_evaluacion_adicional": "PCA65 histórico sobre las mismas identidades; separado del espacio de ajuste",
        "seleccion": "sensibilidad exploratoria en train/val; sin consulta de prueba",
        "Ward_HDBSCAN": "transductivos, métricas sólo en muestra train; sin predict inventado",
        "reproduccion_artefactos": checks})
    print(out)


if __name__ == "__main__":
    main()
