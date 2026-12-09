import streamlit as st
from modulos.metricas import metricas_historicas
from modulos.config import CLASES

st.title("AnimalLens AI")
st.caption("Laboratorio de inteligencia visual · Ciencia de Datos y Machine Learning · UMSS · Grupo 8")
st.markdown("### Clasificación y agrupación de imágenes de animales mediante redes neuronales convolucionales y aprendizaje no supervisado")
st.markdown("¿Cómo influye la calidad de las características aprendidas por una red neuronal en la clasificación, el agrupamiento, la similitud visual y la robustez frente a imágenes nuevas?")
try:
    m = metricas_historicas()
    with st.container(horizontal=True):
        st.metric("Accuracy histórica · prueba", f"{m['Accuracy']:.2%}", border=True)
        st.metric("F1 macro histórico", f"{m['F1_macro']:.2%}", border=True)
        st.metric("Imágenes · Animals-10", "26.179", border=True)
        st.metric("Categorías", "10", border=True)
except (OSError, ValueError) as e:
    st.info(f"Métricas históricas no disponibles: {e}")
with st.container(border=True):
    st.subheader("Un laboratorio para investigar errores")
    st.markdown("Conecte la predicción con sus activaciones, su vecindario y su estabilidad. Las observaciones del diagnóstico se calculan con reglas cuantificables y no atribuyen causas a los errores.")
    st.markdown("**Objetivo:** desarrollar y evaluar un sistema que combine una CNN supervisada y PCA, K-Means y Ward para analizar las representaciones aprendidas mediante métricas formales.")
st.markdown("**Dataset:** partición estratificada 80/10/10, semilla 42: 20.943 train, 2.618 validación y 2.618 prueba.")
st.markdown("**Categorías:** " + " · ".join(CLASES))
st.info("Los embeddings históricos provienen de una CNN supervisada. El agrupamiento posterior no convierte al pipeline completo en aprendizaje puramente no supervisado.")
st.caption("Las métricas anteriores son históricas. Las nuevas ejecuciones se identifican por muestra, representación, parámetros y partición en Resultados.")
