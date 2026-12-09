import numpy as np
import plotly.express as px
import streamlit as st
from modulos.config import CLASES
from modulos.datos import cargar_particion, abrir_imagen
from modulos.interfaz import (elegir_modelo, modelo_actual, imagen_actual, mostrar_gradcam,
                              probabilidades, descargar_csv)
from modulos.robustez import NIVELES, transformar, experimentar

st.title("Laboratorio de robustez")
mode = st.segmented_control("Modo", ["Interactivo", "Experimental"], default="Interactivo", key="robustez_modo")
tipo = elegir_modelo("robustez_modelo")
transformation = st.selectbox("Transformación controlada", list(NIVELES), key="robustez_transformacion")
p = modelo_actual(tipo)
if mode == "Interactivo":
    values = NIVELES[transformation]
    level = st.slider("Intensidad de transformación", float(min(values)), float(max(values)), float(values[len(values)//2]), step=0.01)
    seed = st.number_input("Semilla del ruido", 0, 1000000, 42)
    im = imagen_actual()
    changed = transformar(im, transformation, level, int(seed))
    original, transformed = p.probabilidades(im), p.probabilidades(changed)
    cls = int(original.argmax())
    left, right = st.columns(2)
    with left:
        st.image(im, caption="Original", width="stretch", alt="Fotografía original antes de la perturbación.")
        st.metric("Clase original", CLASES[cls])
    with right:
        st.image(changed, caption=f"{transformation} · {level:g}", width="stretch", alt=f"Fotografía tras aplicar {transformation} a intensidad {level:g}.")
        st.metric("Clase transformada", CLASES[int(transformed.argmax())])
    st.metric("Caída de probabilidad de la clase original (puntos porcentuales)", f"{(original[cls] - transformed[cls]) * 100:.2f}")
    st.write("Cambio de clase observado" if cls != transformed.argmax() else "La clase se mantiene")
    probabilidades(original, transformed)
    if st.toggle("Comparar Grad-CAM antes y después", key="robustez_gradcam"):
        left, right = st.columns(2)
        with left:
            mostrar_gradcam(p, im, cls, caption="Antes")
        with right:
            mostrar_gradcam(p, changed, cls, caption="Después · misma clase objetivo")
else:
    origin = st.selectbox("Conjunto de imágenes", ["Fotografía subida", "Muestra etiquetada de validación"])
    count = st.slider("Cantidad de imágenes de validación", 10, 200, 30, 10, disabled=origin == "Fotografía subida")
    if st.button("Evaluar todos los niveles", type="primary", key="robustez_ejecutar"):
        try:
            if origin == "Fotografía subida":
                images, labels, ids, split = [imagen_actual()], None, ["subida"], "externo"
            else:
                df = cargar_particion("val", exigir_imagenes=True).sample(count, random_state=42)
                images, labels, ids, split = [abrir_imagen(r) for r in df.ruta_local], df.etiqueta.to_numpy(), df.ruta.tolist(), "val"
            with st.spinner("Evaluando perturbaciones pareadas…"):
                result, detail = experimentar(images, p.probabilidades, transformation, etiquetas=labels, ids=ids, particion=split)
            st.session_state["robustez_resultado"] = result.assign(modelo=tipo), detail
        except (OSError, ValueError) as e:
            st.error(str(e))
    if "robustez_resultado" in st.session_state:
        result, detail = st.session_state["robustez_resultado"]
        st.dataframe(result, hide_index=True, alt="Resultados del último experimento: intensidad, cambio de clase, caída de probabilidad, tiempo y métricas si hay etiquetas.")
        metric = st.selectbox("Métrica de sensibilidad", [c for c in ["tasa_cambio", "caida_confianza_clase_original", "accuracy", "f1_macro", "inferencia_ms_media"] if c in result])
        st.plotly_chart(px.line(result, x="nivel", y=metric, markers=True, title=str(result.transformacion.iloc[0])), alt="Sensibilidad de la métrica elegida frente a niveles controlados de perturbación.")
        descargar_csv(result, "robustez_resumen.csv", "robustez_csv")
        descargar_csv(detail, "robustez_observaciones.csv", "robustez_detalle_csv")
st.caption("Las perturbaciones no modifican el modelo. La resistencia observada en este experimento no constituye una garantía de seguridad ni autoriza seleccionar hiperparámetros con prueba final.")
