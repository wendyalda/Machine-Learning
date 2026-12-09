import streamlit as st
from modulos.config import CLASES
from modulos.representaciones import fuentes_disponibles, verificar_modelo_representacion
from modulos.interfaz import (representacion, modelo_actual, imagen_actual, mostrar_vecinos, descargar_csv, huella_archivo_actual)
from modulos.similitud import BuscadorVisual

st.title("Búsqueda por similitud visual")
sources = fuentes_disponibles()
source = st.selectbox("Representación de características", list(sources), key="similitud_fuente")
space = st.segmented_control("Espacio de búsqueda", ["PCA", "Embedding original"], default="PCA", key="similitud_espacio")
try:
    df, x, pca, tipo = representacion(sources[source], space == "PCA")
except (OSError, ValueError) as e:
    st.info(str(e))
    st.stop()
train = df[df.conjunto == "train"]
search = BuscadorVisual(x[train.index], train)
origin = st.segmented_control("Consulta", ["Fotografía subida", "Representación de validación"], default="Representación de validación", key="similitud_origen")
metric = st.selectbox("Métrica", ["cosine", "euclidean"], format_func=lambda v: "Similitud coseno (1 − distancia coseno)" if v == "cosine" else "Distancia euclidiana (menor es más próximo)")
k = st.slider("Top-K", 1, 30, 8)
category = st.selectbox("Filtrar galería por categoría", ["Todas"] + CLASES)
excluded = None
if origin == "Fotografía subida":
    im = imagen_actual()
    p = modelo_actual(tipo)
    try:
        verificar_modelo_representacion(sources[source], p.ruta_modelo)
    except (OSError, ValueError) as e:
        st.error(str(e))
        st.stop()
    query = p.extraer(im)
    if space == "PCA":
        query = pca.transform(query)
else:
    validation = df[df.conjunto == "val"]
    selected = st.selectbox("Identidad de la consulta de validación", validation.index,
                            format_func=lambda idx: f"{CLASES[df.loc[idx, 'etiqueta']]} · {df.loc[idx, 'ruta'].split('/')[-1]}")
    query, excluded = x[selected], df.loc[selected, "ruta"]
query_hash = huella_archivo_actual() if origin == 'Fotografía subida' else None
result, elapsed = search.buscar(query, k, metric, excluded, CLASES.index(category) if category != "Todas" else None,
                              excluir_sha256=query_hash)
st.metric("Tiempo de consulta", f"{elapsed * 1000:.2f} ms")
mostrar_vecinos(result)
descargar_csv(result, "vecinos.csv", "similitud_vecinos_csv")
st.caption("Galería: sólo train. Una distancia no mide probabilidad de pertenencia a una clase. Las rutas identifican las fotos incluso cuando no están disponibles localmente.")
if st.button("Evaluar 100 consultas fijas de validación", key="similitud_evaluar"):
    sample = df[df.conjunto == "val"].sample(min(100, int((df.conjunto == "val").sum())), random_state=42)
    with st.spinner("Evaluando recuperación…"):
        r = search.evaluar(x[sample.index], sample, k, metric)
    st.session_state["similitud_evaluacion"] = r.assign(fuente=source, espacio=space, metrica=metric)
if "similitud_evaluacion" in st.session_state:
    evaluated = st.session_state["similitud_evaluacion"]
    st.dataframe(evaluated, hide_index=True, alt="Precision@K, Recall@K, AP@K truncada y tiempo por consulta de validación.")
    st.dataframe(evaluated.select_dtypes("number").mean().to_frame("Media"), alt="Promedio de las métricas del último experimento de recuperación.")
    descargar_csv(evaluated, "evaluacion_recuperacion.csv", "similitud_evaluacion_csv")
st.caption("Recall@K divide por todos los relevantes de la galería. AP@K usa ese mismo denominador y es truncada: no se presenta como mAP del ranking completo. El filtro de clase sólo afecta la consulta interactiva; la evaluación usa la galería completa.")
