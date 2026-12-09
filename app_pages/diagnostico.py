import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from modulos.config import CLASES, MOBILE_PATH
from modulos.interfaz import (imagen_actual, modelo_actual, predictor, representacion,
                              mostrar_gradcam, mostrar_vecinos, descargar_csv, huella_archivo_actual)
from modulos.unsupervised_inference import UnsupervisedInference
from modulos.similitud import BuscadorVisual
from modulos.robustez import experimentar
from modulos.incertidumbre import scores_probabilidades
from modulos.diagnostico import diagnosticar

st.title("Diagnóstico integrado de errores")
st.caption("Predicción, agrupamiento, vecindario, explicabilidad y estabilidad se reúnen en observaciones verificables.")
im = imagen_actual()
p = modelo_actual()
probs = p.probabilidades(im)
st.metric("Predicción de la CNN original", CLASES[int(probs.argmax())])
other = predictor("mobilenet") if MOBILE_PATH.is_file() else None
alternative = other.probabilidades(im) if other is not None and other.modelo is not None else None
if alternative is not None:
    st.metric("Predicción de MobileNetV2", CLASES[int(alternative.argmax())])
else:
    st.caption("Comparación MobileNetV2 pendiente del modelo entrenado.")
cols = st.columns(2) if alternative is not None else [st.container()]
with cols[0]:
    mostrar_gradcam(p, im, caption="CNN original")
if alternative is not None:
    with cols[1]:
        mostrar_gradcam(other, im, caption="MobileNetV2")
neighbors = None
assigned = None
try:
    motor = UnsupervisedInference(predictor=p)
    assigned = motor.procesar_e_inferir(im)
    if assigned is not None:
        st.metric("Clúster K-Means k=10", str(assigned["cluster_k10"]))
        df, x, _, _ = representacion()
        train = df[df.conjunto == "train"]
        search = BuscadorVisual(x[train.index], train)
        neighbors, _ = search.buscar(assigned["features_pca"], 8, excluir_sha256=huella_archivo_actual())
        mostrar_vecinos(neighbors)
        members = train[train.cluster_kmeans_10 == assigned["cluster_k10"]]
        if len(members):
            counts = members.etiqueta.value_counts()
            dominant = int(counts.index[0])
            st.write(f"Clase dominante del clúster en train: {CLASES[dominant]} ({counts.iloc[0] / len(members):.1%}, n={len(members)}). {'Coincide' if dominant == probs.argmax() else 'Difiere'} de la predicción.")
        sample = train.sample(1000, random_state=42)
        fig = px.scatter(x=x[sample.index, 0], y=x[sample.index, 1], opacity=0.3, labels={"x": "PC1", "y": "PC2"})
        q = assigned["features_pca"][0]
        fig.add_trace(go.Scatter(x=[q[0]], y=[q[1]], name="Imagen analizada", mode="markers", marker=dict(size=16, symbol="diamond")))
        st.plotly_chart(fig, alt="Ubicación PCA de la imagen analizada frente a una muestra de mil imágenes train.")
except (OSError, ValueError) as e:
    st.info(f"Parte geométrica no disponible: {e}")
_, perturbations = experimentar([im], p.probabilidades, "Brillo", [0.9, 1.0, 1.1])
st.dataframe(perturbations, hide_index=True, alt="Predicción de la imagen con factores de brillo 0,9; 1 y 1,1.")
scores = scores_probabilidades([probs], [p.logits(im)])
indicators = {name: f"{float(v[0]):.4f} (sin umbral calibrado)" for name, v in scores.items()}
from modulos.ood_referencia import calibraciones_probabilidades
from modulos.incertidumbre import estado
for name, calibration in calibraciones_probabilidades().items():
    indicators[name] = f"{float(scores[name][0]):.4f}; {estado(float(scores[name][0]), calibration)}; calibrado sólo ID"
if st.toggle("Incorporar atipicidad geométrica calibrada", key="diagnostico_geometria"):
    from modulos.ood_referencia import referencia_geometrica
    from modulos.incertidumbre import estado
    @st.cache_resource(max_entries=1)
    def referencia_diagnostico():
        return referencia_geometrica()
    if assigned is not None:
        ref, calibration = referencia_diagnostico()
        for name, values in ref.scores(assigned["features_pca"]).items():
            indicators[name] = f"{values[0]:.4f}; {estado(float(values[0]), calibration[name])}; calibrado sólo ID"
observations = pd.DataFrame(diagnosticar(probs, neighbors, perturbations, alternative, indicators))
st.subheader("Observaciones cuantificables")
st.dataframe(observations, hide_index=True, alt="Diagnóstico basado en desacuerdos medidos, composición de vecinos y cambios de predicción; sin afirmaciones causales.")
descargar_csv(observations, "diagnostico.csv")
st.caption("Las reglas describen lo observado; no justifican causalmente por qué la CNN se equivoca. El brillo usa factores predefinidos y no seleccionados con prueba final.")
