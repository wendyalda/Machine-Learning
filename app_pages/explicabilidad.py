import streamlit as st
from modulos.config import CLASES
from modulos.interfaz import elegir_modelo, modelo_actual, imagen_actual, mostrar_gradcam, probabilidades

st.title("Grad-CAM · explicabilidad")
st.caption("Gradientes del logit de la clase respecto a la última convolución; pesos originales y Softmax intactos.")
tipo = elegir_modelo("gradcam_modelo")
alpha = st.slider("Intensidad de superposición", 0.0, 1.0, 0.45)
alternative = st.selectbox("Clase alternativa", CLASES, index=0)
im = imagen_actual()
p = modelo_actual(tipo)
probs = p.probabilidades(im)
pred = int(probs.argmax())
cols = st.columns(2)
with cols[0]:
    mostrar_gradcam(p, im, pred, alpha, "Clase predicha")
with cols[1]:
    mostrar_gradcam(p, im, CLASES.index(alternative), alpha, "Clase seleccionada")
probabilidades(probs)
st.info("Grad-CAM muestra evidencia espacial aproximada asociada a un logit. No segmenta al animal ni demuestra una explicación causal de la decisión.")
