import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib
from modulos.config import MODELOS_DIR, CLASES
from modulos.datos import resolver_imagen, abrir_imagen
from modulos.representaciones import fuentes_disponibles, verificar_modelo_representacion
from modulos.interfaz import representacion, predictor
from modulos.agrupamiento import proyector, composicion

st.title("Espacio de características")
st.caption("PCA y UMAP visualizan; las métricas de agrupamiento se calculan en el espacio completo de ajuste.")
sources = fuentes_disponibles()
source = st.selectbox("Representación del modelo", list(sources), key="explorador_fuente")
try:
    df, x, reducer, tipo = representacion(sources[source])
except (OSError, ValueError) as e:
    st.warning(str(e))
    st.stop()
recent = st.session_state.get("clustering_espacio")
if recent is not None and recent["fuente"] == source:
    df = df.copy()
    for name, labels in recent["labels"].items():
        col = f"experimento_{name}"
        df[col] = np.nan
        df.loc[recent["indices"], col] = labels
method = st.segmented_control("Proyección", ["PCA", "UMAP"], default="PCA", key="explorador_proyeccion")
dims = int(st.segmented_control("Dimensiones", [2, 3], default=2, key="explorador_dimensiones") or 2)
cats = st.multiselect("Filtrar categorías", CLASES, key="explorador_categorias")
subsets = st.multiselect("Particiones visibles", ["train", "val", "test"], default=["train", "val"], key="explorador_particiones")
n = st.slider("Máximo de puntos visibles · semilla 42", 200, 26179, 3000, 200, key="explorador_n")
available = {"Clase real": "etiqueta"}
for name, col in [("K-Means k=10", "cluster_kmeans_10"), ("K-Means k=7", "cluster_kmeans_codo"), ("Ward histórico · muestra 5000", "cluster_jerarquico")]:
    if col in df:
        available[name] = col
if recent is not None and recent["fuente"] == source:
    for name in recent["labels"]:
        available[f"{name} · experimento train"] = f"experimento_{name}"
color_name = st.selectbox("Color por clase o agrupamiento", list(available), key="explorador_color")
column = available[color_name]
view = df[df.conjunto.isin(subsets)]
if cats:
    view = view[view.etiqueta.isin([CLASES.index(c) for c in cats])]
view = view[view[column].notna()].sample(min(n, int(view[column].notna().sum())), random_state=42)
if view.empty:
    st.info("No hay puntos para los filtros seleccionados.")
    st.stop()


@st.cache_resource(max_entries=4)
def umap_visual(carpeta, dimensiones, vecinos, distancia):
    data, vectors, _, _ = representacion(carpeta)
    ids = data[data.conjunto == "train"].sample(min(1500, int((data.conjunto == "train").sum())), random_state=42).index
    return proyector(vectors[ids], "UMAP", dimensiones, n_neighbors=vecinos, min_dist=distancia)


projection = None
if method == "UMAP":
    neighbors = st.slider("Vecinos UMAP", 5, 50, 15)
    min_dist = st.slider("Distancia mínima UMAP", 0.0, 0.99, 0.1)
    if not st.toggle("Calcular UMAP de visualización en CPU", key="explorador_umap_calcular"):
        st.info("Active el cálculo para ajustar UMAP sobre una muestra fija de 1.500 filas train. Los puntos visibles se transforman después.")
        st.stop()
    with st.spinner("Ajustando UMAP sólo con entrenamiento…"):
        projection = umap_visual(sources[source], dims, neighbors, min_dist)
        coordinates = projection.transform(x[view.index])
    st.caption("UMAP ajustado sólo con muestra train; no se utiliza para las métricas de clústeres.")
else:
    coordinates = x[view.index, :dims]
    st.caption(f"Varianza acumulada de las primeras {dims} componentes: {reducer.explained_variance_ratio_[:dims].sum():.2%}. PCA original ajustado en train según el protocolo histórico.")
plot = view.copy()
for i in range(dims):
    plot[f"Eje {i+1}"] = coordinates[:, i]
plot["Grupo"] = plot[column].astype(int).map(lambda v: "Ruido (-1)" if v < 0 else str(v))
plot["Categoría"] = plot.etiqueta.map(dict(enumerate(CLASES)))
args = {"data_frame": plot, "x": "Eje 1", "y": "Eje 2", "color": "Grupo",
        "hover_data": ["Categoría", "conjunto"], "custom_data": ["ruta"], "opacity": 0.65}
fig = px.scatter_3d(**args, z="Eje 3") if dims == 3 else px.scatter(**args, render_mode="webgl")
if sources[source] is None and column in {"cluster_kmeans_10", "cluster_kmeans_codo"}:
    model = joblib.load(MODELOS_DIR / ("kmeans_model.joblib" if "10" in color_name else "kmeans_codo_model.joblib"))
    if st.checkbox("Mostrar centroides", value=True):
        centers = projection.transform(model.cluster_centers_) if projection is not None else model.cluster_centers_[:, :dims]
        trace = dict(x=centers[:, 0], y=centers[:, 1], mode="markers", name="Centroides", marker=dict(size=12, symbol="diamond"))
        fig.add_trace(go.Scatter3d(**trace, z=centers[:, 2]) if dims == 3 else go.Scatter(**trace))
    train_dist = model.transform(x[df.conjunto == "train"].astype(model.cluster_centers_.dtype)).min(1)
    distances = model.transform(x[view.index].astype(model.cluster_centers_.dtype)).min(1)
    plot["Atípico geométrico"] = distances > np.quantile(train_dist, 0.95)
    st.caption(f"Atípicos geométricos visibles: {int(plot['Atípico geométrico'].sum())}; distancia al centroide supera percentil 95 train. No equivale a OOD validado.")
    if st.checkbox("Resaltar puntos atípicos", value=True):
        outlier_coords = coordinates[plot["Atípico geométrico"].to_numpy()]
        trace = dict(x=outlier_coords[:, 0], y=outlier_coords[:, 1], mode="markers", name="Atípicos geométricos",
                     marker=dict(size=7, symbol="diamond"))
        fig.add_trace(go.Scatter3d(**trace, z=outlier_coords[:, 2]) if dims == 3 else go.Scatter(**trace))
if st.session_state.get("imagen_global") is not None and st.checkbox("Ubicar fotografía subida"):
    from modulos.interfaz import imagen_actual
    p = predictor(tipo)
    if p.modelo is not None:
        try:
            verificar_modelo_representacion(sources[source], p.ruta_modelo)
        except (OSError, ValueError) as e:
            st.error(str(e))
            st.stop()
        q = reducer.transform(p.extraer(imagen_actual()))
        pos = projection.transform(q) if projection is not None else q[:, :dims]
        trace = dict(x=pos[:, 0], y=pos[:, 1], name="Nueva imagen", mode="markers", marker=dict(size=15, symbol="diamond"))
        fig.add_trace(go.Scatter3d(**trace, z=pos[:, 2]) if dims == 3 else go.Scatter(**trace))
event = None
if dims == 2:
    event = st.plotly_chart(fig, key="explorador_grafico", on_select="rerun",
        alt="Posiciones de imágenes por clase o clúster; la proyección no demuestra separación en el espacio completo.")
else:
    st.plotly_chart(fig, key="explorador_grafico", alt="Proyección tridimensional de las imágenes por clase o clúster.")
st.caption("En 2D seleccione puntos con la herramienta de selección. En 3D utilice la tabla para consultar una observación.")
if event is not None and event.selection.points:
    point = event.selection.points[0]
    if point.get("customdata"):
        selected = df[df.ruta == point["customdata"][0]]
        st.dataframe(selected[["ruta", "etiqueta", "conjunto"]], alt="Identidad y clase del punto seleccionado.")
        path = resolver_imagen(selected.ruta.iloc[0]) if len(selected) else None
        if path:
            st.image(abrir_imagen(path), alt="Fotografía correspondiente al punto seleccionado.")
        else:
            st.info("Fotografía original ausente para el punto seleccionado.")
table_cols = ["ruta", "Categoría", "Grupo", "conjunto"] + (["Atípico geométrico"] if "Atípico geométrico" in plot else [])
selected_rows = st.dataframe(plot[table_cols], hide_index=True,
                            on_select="rerun", selection_mode="single-row", key="explorador_tabla",
                            alt="Observaciones visibles; seleccione una fila para ver su fotografía.")
if selected_rows.selection.rows:
    row = plot.iloc[selected_rows.selection.rows[0]]
    path = resolver_imagen(row.ruta)
    if path:
        st.image(abrir_imagen(path), alt=f"Fotografía seleccionada de la categoría {row['Categoría']}.")
    else:
        st.info("La identidad está disponible; falta su fotografía original.")
if column != "etiqueta":
    # Composición sobre TODAS las filas de la partición elegida, no sólo puntos visibles.
    full = df[df.conjunto.isin(subsets) & df[column].notna()]
    counts, purity = composicion(full[column].astype(int).to_numpy(), full.etiqueta.to_numpy())
    counts.columns = [CLASES[int(c)] for c in counts.columns]
    st.subheader("Composición y heterogeneidad")
    st.dataframe(counts.join(purity), alt="Composición completa de cada clúster y fracción de su categoría dominante.")
st.caption("El muestreo modifica sólo la visualización. Las métricas históricas y las asignaciones no se reajustan al filtrar.")
