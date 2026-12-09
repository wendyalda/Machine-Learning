"""Agrupamiento euclidiano en el espacio completo; 2D/3D sólo visualizan."""
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, HDBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score, normalized_mutual_info_score)
from sklearn.neighbors import NearestNeighbors


def matriz_finita(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Se necesita una matriz finita con al menos dos filas.")
    return x


def ajustar_agrupamiento(x_train, algoritmo, **params):
    x = matriz_finita(x_train)
    factories = {"K-Means": lambda: KMeans(n_clusters=params.get("k", 10), n_init=10, random_state=42),
        "Ward": lambda: AgglomerativeClustering(n_clusters=params.get("k", 10), linkage="ward"),
        "DBSCAN": lambda: DBSCAN(eps=params.get("eps", 3.0), min_samples=params.get("min_samples", 10), metric="euclidean", n_jobs=2),
        "HDBSCAN": lambda: HDBSCAN(min_cluster_size=params.get("min_cluster_size", 30), min_samples=params.get("min_samples", 10), metric="euclidean", n_jobs=2)}
    if algoritmo not in factories:
        raise ValueError("Algoritmo desconocido.")
    model = factories[algoritmo]()
    start = perf_counter()
    labels = model.fit_predict(x)
    return model, labels, perf_counter() - start


def predecir_dbscan(model, x):
    """Extensión explícita: núcleo más próximo dentro de eps; resto ruido.

    No es un método predict nativo ni reajusta la estructura de densidad.
    """
    if not len(model.core_sample_indices_):
        return np.full(len(x), -1, dtype=int)
    nn = NearestNeighbors(n_neighbors=1).fit(model.components_)
    dist, idx = nn.kneighbors(x)
    labels = model.labels_[model.core_sample_indices_][idx[:, 0]].copy()
    labels[dist[:, 0] > model.eps] = -1
    return labels


def metricas_clusters(x, labels, reales=None, max_silhouette=1500):
    x = matriz_finita(x)
    labels = np.asarray(labels)
    if labels.shape != (len(x),):
        raise ValueError("Cantidad de asignaciones incompatible.")
    assigned = labels >= 0
    kept, labs = x[assigned], labels[assigned]
    values, counts = np.unique(labs, return_counts=True)
    out = {"n": len(x), "n_asignados": len(kept), "grupos": len(values),
           "cobertura": float(assigned.mean()), "porcentaje_ruido": float((~assigned).mean() * 100),
           "silhouette": None, "davies_bouldin": None, "ARI": None, "NMI": None, "pureza": None,
           "n_silhouette": 0, "tamanos": dict(zip(map(int, values), map(int, counts)))}
    if 1 < len(values) < len(kept):
        # Muestreo determinista sólo para silhouette, nunca para reajustar.
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(kept), min(max_silhouette, len(kept)), replace=False))
        if 1 < len(np.unique(labs[idx])) < len(idx):
            out["silhouette"] = float(silhouette_score(kept[idx], labs[idx], metric="euclidean"))
            out["n_silhouette"] = len(idx)
        out["davies_bouldin"] = float(davies_bouldin_score(kept, labs))
    if reales is not None:
        real = np.asarray(reales)
        if real.shape != labels.shape:
            raise ValueError("Etiquetas reales desalineadas.")
        if len(kept):
            y = real[assigned]
            out["ARI"] = float(adjusted_rand_score(y, labs))
            out["NMI"] = float(normalized_mutual_info_score(y, labs))
            out["pureza"] = float(sum(np.unique(y[labs == c], return_counts=True)[1].max() for c in values) / len(y))
    return out


def composicion(labels, reales):
    labels, reales = np.asarray(labels), np.asarray(reales)
    if labels.ndim != 1 or reales.shape != labels.shape:
        raise ValueError("Etiquetas reales y clústeres desalineados.")
    table = pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(reales, name="clase"))
    purity = table.max(axis=1).div(table.sum(axis=1)).rename("pureza")
    return table, purity


def proyector(x_train, metodo="PCA", dimensiones=2, **params):
    x = matriz_finita(x_train)
    if dimensiones not in (2, 3):
        raise ValueError("Use dos o tres dimensiones.")
    if metodo == "PCA":
        model = PCA(n_components=dimensiones, random_state=42)
    elif metodo == "UMAP":
        from umap import UMAP
        model = UMAP(n_components=dimensiones, n_neighbors=params.get("n_neighbors", 15),
                     min_dist=params.get("min_dist", 0.1), metric="euclidean", random_state=42,
                     transform_seed=42, n_jobs=1)
    else:
        raise ValueError("Proyección desconocida.")
    model.fit(x)
    return model
