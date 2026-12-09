"""Métricas explícitas; los históricos se leen de artefactos sin reetiquetarlos."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from .config import ARTEFACTOS_DIR, CLASES


def metricas_historicas():
    result = pd.read_csv(ARTEFACTOS_DIR / "metricas_generales.csv").iloc[0].to_dict()
    report = pd.read_csv(ARTEFACTOS_DIR / "reporte_por_clase.csv", index_col=0)
    for column, key in [("precision", "Precision_ponderada"), ("f1-score", "F1_ponderado")]:
        result[key] = float(report.loc["weighted avg", column])
    return result


def validar_probabilidades(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Probabilidades deben ser una matriz finita de N×C.")
    if (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Probabilidades fuera de [0,1] o sin suma unitaria.")
    return p


def evaluar_clasificacion(y, probabilidades):
    p = validar_probabilidades(probabilidades)
    y = np.asarray(y)
    if y.shape != (len(p),) or not np.isin(y, np.arange(p.shape[1])).all():
        raise ValueError("Etiquetas incompatibles con las probabilidades.")
    pred = p.argmax(axis=1)
    out = {"Accuracy": float(accuracy_score(y, pred))}
    for avg, suffix in [("macro", "macro"), ("weighted", "ponderado")]:
        precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=range(p.shape[1]), average=avg, zero_division=0)
        precision_key = "Precision_ponderada" if avg == "weighted" else "Precision_macro"
        out.update({precision_key: float(precision), f"Recall_{suffix}": float(recall), f"F1_{suffix}": float(f1)})
    out["Loss"] = float(-np.log(np.clip(p[np.arange(len(y)), y.astype(int)], 1e-12, 1)).mean())
    return out


def reporte_clasificacion(y, p):
    p = validar_probabilidades(p)
    return (pd.DataFrame(classification_report(y, p.argmax(1), labels=range(10), target_names=CLASES, output_dict=True, zero_division=0)).T,
            pd.DataFrame(confusion_matrix(y, p.argmax(1), labels=range(10)), index=CLASES, columns=CLASES))
