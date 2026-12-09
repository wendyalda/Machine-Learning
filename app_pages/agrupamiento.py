import numpy as np
import pandas as pd
import streamlit as st
from modulos.config import DATOS_DIR
from modulos.representaciones import fuentes_disponibles
from modulos.interfaz import representacion, descargar_csv
from modulos.agrupamiento import ajustar_agrupamiento, metricas_clusters, composicion
from modulos.datos import huella_filas

st.title("Comparar agrupamientos")
st.caption("Experimento transductivo en una muestra fija de entrenamiento; distancia euclidiana en todas las dimensiones de la representación elegida.")
sources = fuentes_disponibles()
with st.form("clustering_config"):
    source = st.selectbox("Representación", list(sources))
    n = st.slider("Tamaño de muestra train", 200, 5000, 1500, 100)
    algorithms = st.multiselect("Algoritmos sobre las mismas filas", ["K-Means", "Ward", "DBSCAN", "HDBSCAN"], default=["K-Means", "DBSCAN", "HDBSCAN"])
    k = st.number_input("Grupos K-Means y Ward", 2, 30, 10)
    eps = st.number_input("Radio DBSCAN (espacio completo)", 0.1, 50.0, 3.0, 0.1)
    min_samples = st.number_input("Mínimo de vecinos para densidad", 2, 100, 10)
    min_cluster = st.number_input("Tamaño mínimo HDBSCAN", 5, 300, 30)
    run = st.form_submit_button("Ejecutar comparación", type="primary")
if run:
    try:
        df, x, _, _ = representacion(sources[source])
        train = df[df.conjunto == "train"]
        sample = train.sample(min(n, len(train)), random_state=42)
        records, details, assignments = [], {}, {}
        with st.spinner("Ajustando algoritmos sólo con la muestra train…"):
            for name in algorithms:
                _, labels, seconds = ajustar_agrupamiento(x[sample.index], name, k=int(k), eps=eps, min_samples=int(min_samples), min_cluster_size=int(min_cluster))
                metrics = metricas_clusters(x[sample.index], labels, sample.etiqueta)
                sizes = metrics.pop("tamanos")
                records.append({"Algoritmo": name, "fuente": source, "particion": "train", "filas_sha256": huella_filas(sample),
                    "segundos_fit": seconds, "k_solicitado": k, "eps": eps, "min_samples": min_samples, "min_cluster_size": min_cluster, **metrics})
                counts, purity = composicion(labels, sample.etiqueta.to_numpy())
                counts.columns = counts.columns.astype(str)
                details[name] = counts.join(purity)
                assignments[name] = labels
        st.session_state["clustering_resultado"] = pd.DataFrame(records), details
        st.session_state["clustering_espacio"] = {"fuente": source, "indices": sample.index.to_numpy(), "labels": assignments}
    except (OSError, ValueError) as e:
        st.error(str(e))
if "clustering_resultado" in st.session_state:
    result, details = st.session_state["clustering_resultado"]
    st.dataframe(result, hide_index=True, alt="Resultados calculados sobre idénticas filas train; ruido, cobertura y muestra silhouette explícitos.")
    descargar_csv(result, "comparacion_clustering.csv")
    if details:
        chosen = st.selectbox("Composición del experimento guardado", list(details))
        st.dataframe(details[chosen], alt="Cantidad de observaciones por clúster y clase; ruido identificado como -1.")
    st.caption("Silhouette y Davies-Bouldin usan el espacio completo y excluyen ruido; ARI, NMI y pureza también se calculan sólo sobre asignados. Compare cobertura además de esas métricas. Silhouette muestrea hasta 1.500 asignados.")
st.info("Ward y HDBSCAN de scikit-learn no ofrecen predict estándar. Aquí se evalúan como transductivos en train. La extensión DBSCAN por núcleo próximo en validación está implementada y etiquetada en el script de experimentos.")
st.subheader("Línea base histórica")
for filename in ["metricas_clustering.csv", "metodo_codo.csv"]:
    path = DATOS_DIR / filename
    if path.is_file():
        st.dataframe(pd.read_csv(path), alt=f"Registro histórico {filename}; compare sólo subconjuntos de igual identidad.")
st.caption("El codo sugiere k=7 como heurística; no demuestra que exista un número óptimo universal de grupos.")
