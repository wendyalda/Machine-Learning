"""Reglas descriptivas cuantificables; no generan explicaciones causales."""
import numpy as np


def diagnosticar(probabilidades, vecinos=None, perturbaciones=None, alternativa=None, indicadores=None):
    p = np.asarray(probabilidades)
    clase = int(p.argmax())
    out = [{"regla": "prediccion", "observacion": f"Clase predicha {clase}; probabilidad Softmax {p[clase]:.4f}. No es una probabilidad de acierto calibrada."}]
    if alternativa is not None:
        other = int(np.asarray(alternativa).argmax())
        out.append({"regla": "comparacion_modelos", "observacion": f"{'Desacuerdo' if other != clase else 'Acuerdo'} entre modelos: clases {clase} y {other}."})
    if vecinos is not None and len(vecinos):
        counts = vecinos.etiqueta.value_counts()
        agreement = float((vecinos.etiqueta == clase).mean())
        out.append({"regla": "vecindario", "observacion": f"{len(counts)} categorías entre {len(vecinos)} vecinos; {agreement:.1%} coincide con la predicción. Clase dominante {int(counts.index[0])}."})
    if perturbaciones is not None and len(perturbaciones):
        rate = float((perturbaciones.transformada != clase).mean())
        out.append({"regla": "estabilidad", "observacion": f"La clase cambia en {rate:.1%} de las perturbaciones evaluadas (n={len(perturbaciones)})."})
        for r in perturbaciones.itertuples():
            if r.transformada != clase:
                out.append({"regla": "cambio_observado", "observacion": f"Con nivel {r.nivel:g}, la clase cambia de {clase} a {r.transformada}."})
    for name, value in (indicadores or {}).items():
        out.append({"regla": "incertidumbre", "observacion": f"{name}: {value}. Indicador experimental, sin interpretación causal."})
    return out
