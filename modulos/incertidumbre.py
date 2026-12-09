"""Indicadores OOD: umbrales de rechazo ID calibrados sólo en validación.

Un valor alto siempre indica mayor atipicidad. No equivale a probabilidad OOD.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.special import logsumexp
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, average_precision_score
from .metricas import validar_probabilidades


def scores_probabilidades(probabilidades, logits=None, temperatura=1.0):
    p = validar_probabilidades(probabilidades)
    result = {"1-max_softmax": 1 - p.max(axis=1),
              "entropia": -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)}
    if logits is not None:
        z = np.asarray(logits, dtype=float)
        if z.shape != p.shape or not np.isfinite(z).all() or temperatura <= 0:
            raise ValueError("Logits o temperatura inválidos.")
        result["energia"] = -temperatura * logsumexp(z / temperatura, axis=1)
    return result


class DistanciasReferencia:
    def fit(self, x_train, y_train, particion="train"):
        if particion != "train":
            raise ValueError("Las referencias se ajustan sólo con train.")
        x, y = np.asarray(x_train), np.asarray(y_train)
        if x.ndim != 2 or not len(x) or len(x) != len(y) or not np.isfinite(x).all():
            raise ValueError("Referencias inválidas.")
        self.centros = np.array([x[y == c].mean(0) for c in np.unique(y)])
        self.nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(x)
        return self

    def scores(self, x):
        x = np.atleast_2d(x)
        return {"distancia_centroide": np.linalg.norm(x[:, None] - self.centros[None], axis=2).min(1),
                "distancia_vecino": self.nn.kneighbors(x)[0][:, 0]}


@dataclass(frozen=True)
class Calibracion:
    indicador: str
    advertencia: float
    rechazo: float
    n: int
    huella_validacion: str
    cuantiles: tuple = (0.90, 0.95)
    fuente: str = "val-ID; sin validación con OOD"

    def to_dict(self):
        return asdict(self)


def calibrar(scores, indicador, huella, particion="val", cuantiles=(0.90, 0.95)):
    if particion != "val":
        raise ValueError("Los umbrales se calibran en val, nunca en prueba final.")
    v = np.asarray(scores, dtype=float)
    if v.ndim != 1 or len(v) < 20 or not np.isfinite(v).all():
        raise ValueError("Se necesitan al menos 20 scores de validación finitos.")
    if not 0 < cuantiles[0] < cuantiles[1] < 1:
        raise ValueError("Cuantiles inválidos.")
    q = np.quantile(v, cuantiles, method="higher")
    return Calibracion(indicador, float(q[0]), float(q[1]), len(v), huella, tuple(cuantiles))


def estado(score, calibracion=None):
    if not np.isfinite(score):
        raise ValueError("Score no finito.")
    if calibracion is None:
        return "Sin calibración: no se emite decisión OOD"
    if score > calibracion.rechazo:
        return "Posible imagen fuera de distribución"
    if score > calibracion.advertencia:
        return "Predicción incierta"
    return "Imagen compatible con las categorías conocidas"


def evaluar_ood(scores_id, scores_ood, umbral):
    a, b = np.asarray(scores_id), np.asarray(scores_ood)
    if not len(a) or not len(b) or not np.isfinite(np.r_[a, b, umbral]).all():
        raise ValueError("Faltan scores ID/OOD finitos de evaluación independiente.")
    y, s = np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b]
    fp=int((a>umbral).sum());fn=int((b<=umbral).sum())
    return {"AUROC": float(roc_auc_score(y, s)), "AUPRC_OOD_positivo": float(average_precision_score(y, s)),
            "aceptacion_incorrecta_OOD": float((b <= umbral).mean()),
            "rechazo_incorrecto_ID": float((a > umbral).mean()),
            "FPR_ID_rechazado":fp/len(a),"FNR_OOD_aceptado":fn/len(b),
            "TP_OOD":len(b)-fn,"FP_ID":fp,"TN_ID":len(a)-fp,"FN_OOD":fn,
            "prevalencia_OOD":len(b)/len(s),"n_ID": len(a), "n_OOD": len(b)}
