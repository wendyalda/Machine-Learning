"""Recuperación exacta, sólo entrenamiento como galería, identidad por ruta."""
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances


class BuscadorVisual:
    def __init__(self, features, metadata):
        self.x = np.asarray(features, dtype=np.float32)
        self.metadata = metadata.reset_index(drop=True).copy()
        if self.x.ndim != 2 or len(self.x) != len(self.metadata) or not len(self.x) or not np.isfinite(self.x).all():
            raise ValueError("Características o metadatos inválidos.")
        if not {"ruta", "etiqueta", "conjunto"} <= set(self.metadata):
            raise ValueError("La galería necesita ruta, etiqueta y conjunto.")
        if not (self.metadata.conjunto == "train").all() or self.metadata.ruta.duplicated().any():
            raise ValueError("La galería debe contener identidades únicas de entrenamiento.")

    def buscar(self, query, k=10, metrica="cosine", excluir=None, clase=None, excluir_sha256=None):
        if metrica not in {"cosine", "euclidean"} or k < 1:
            raise ValueError("Métrica o K inválidos.")
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.x.shape[1] or not np.isfinite(q).all():
            raise ValueError("Consulta incompatible con la representación.")
        mask = np.ones(len(self.x), dtype=bool)
        if excluir is not None:
            mask &= self.metadata.ruta.to_numpy() != excluir
        if excluir_sha256 is not None and 'sha256_imagen' in self.metadata:
            mask &= self.metadata.sha256_imagen.to_numpy() != excluir_sha256
        if clase is not None:
            mask &= self.metadata.etiqueta.to_numpy() == clase
        ids = np.flatnonzero(mask)
        if not len(ids):
            raise ValueError("No quedan candidatos con el filtro seleccionado.")
        start = perf_counter()
        d = pairwise_distances(q, self.x[ids], metric=metrica)[0]
        order = np.argsort(d, kind="stable")[:k]
        result = self.metadata.iloc[ids[order]].copy()
        result["distancia"] = d[order]
        if metrica == "cosine":
            result["similitud_coseno"] = 1 - d[order]
        result.insert(0, "ranking", np.arange(1, len(result) + 1))
        return result, perf_counter() - start

    def evaluar(self, queries, metadata, k=10, metrica="cosine"):
        if not metadata.conjunto.isin(["val", "test"]).all():
            raise ValueError("Evalúe con consultas val/test.")
        if len(queries) != len(metadata) or not len(metadata):
            raise ValueError("Consultas y etiquetas desalineadas.")
        rows = []
        for q, row in zip(queries, metadata.itertuples()):
            query_hash = getattr(row, 'sha256_imagen', None)
            result, elapsed = self.buscar(q, k, metrica, excluir=row.ruta, excluir_sha256=query_hash)
            relevant = (result.etiqueta.to_numpy() == row.etiqueta).astype(float)
            eligible = (self.metadata.etiqueta == row.etiqueta) & (self.metadata.ruta != row.ruta)
            if query_hash is not None and 'sha256_imagen' in self.metadata:
                eligible &= self.metadata.sha256_imagen != query_hash
            total = int(eligible.sum())
            precisions = np.cumsum(relevant) / np.arange(1, len(relevant) + 1)
            rows.append({"ruta": row.ruta, "particion": row.conjunto, "k_efectivo": len(result),
                         "precision_at_k": float(relevant.mean()),
                         "recall_at_k": float(relevant.sum() / total) if total else np.nan,
                         # AP truncada: denominador total de relevantes, no sólo recuperados.
                         "ap_at_k": float((precisions * relevant).sum() / total) if total else np.nan,
                         "consulta_ms": elapsed * 1000})
        return pd.DataFrame(rows)
