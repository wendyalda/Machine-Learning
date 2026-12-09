import sys
import os

# Asegurar ruta de búsqueda de módulos
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
from modulos.config import DATOS_DIR, CLASES
from modulos.datos import abrir_imagen, cargar_features

from modulos.unsupervised_inference import UnsupervisedInference
from modulos.visualizaciones_unsupervised import (
    graficar_curva_codo_df, 
    graficar_scatter_2d, 
    graficar_scatter_3d,
    graficar_distancias_centroides
)

# Configuración de página
st.set_page_config(
    page_title="Avance 2: Aprendizaje No Supervisado - UMSS",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Cargar motor de inferencia no supervisada
@st.cache_resource
def obtener_inferencia():
    return UnsupervisedInference()

motor_unsupervised = obtener_inferencia()

# Barra lateral
st.sidebar.markdown("# 🐾 **Aprendizaje Automático**")
st.sidebar.title("Segundo Avance: No Supervisado")
st.sidebar.markdown("**Materia:** Aprendizaje Automático")
st.sidebar.markdown("**Docente:** Lic. Patricia Rodríguez Bilbao")
st.sidebar.markdown("**Área:** Clasificación y Optimización")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Seleccione un módulo:",
    [
        "🏠 Inicio & Planteamiento",
        "📉 Extracción & PCA (95% Varianza)",
        "📐 Método del Codo & Clústeres",
        "📊 Métricas & Evaluación Comparativa",
        "🔮 Inferencia No Supervisada en Tiempo Real"
    ]
)

st.sidebar.markdown("---")
st.sidebar.success("✅ **Prototipo Avance 2 Listo**")

# ------------------------------------------------------------------------------
# PESTAÑA 1: INICIO
# ------------------------------------------------------------------------------
if menu == "🏠 Inicio & Planteamiento":
    st.title("🧩 Aprendizaje No Supervisado: Agrupamiento de Imágenes")
    st.markdown("### Universidad Mayor de San Simón - Facultad de Ciencias y Tecnología")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        Este prototipo implementa la solución de **Aprendizaje No Supervisado (*Unsupervised Learning*)** 
        para descubrir estructuras latentes y agrupar automáticamente las **26.179 imágenes del dataset Animals-10**.
        
        #### **Flujo Metodológico Integrado:**
        1. **Extracción de Características (*Embeddings*):** Reducción de imágenes \\(128 \\times 128 \\times 3\\) a un vector denso de **256 características** utilizando la capa oculta `dense_2` de la CNN entrenada en el Avance 1.
        2. **Reducción de Dimensionalidad (PCA):** Transformación lineal conservando el **95,11% de varianza explicada acumulada** con **65 componentes principales (`PC1`–`PC65`)**.
        3. **Algoritmos de Agrupamiento:** Entrenamiento de **\\(K\\)-Means (k=10)**, **\\(K\\)-Means Codo (k=7)** y **Clustering Jerárquico Aglomerativo (Ward k=10)**.
        """)
        
    with col2:
        st.metric("Total de Imágenes Procesadas", "26,179")
        st.metric("Varianza Retenida por PCA", "95,11% (65 PCs)")
        st.metric("Mejor ARI (Ward Jerárquico)", "0.2284")
        st.metric("Silhouette (K-Means k=7)", "0.1596")

# ------------------------------------------------------------------------------
# PESTAÑA 2: EXTRACCIÓN & PCA
# ------------------------------------------------------------------------------
elif menu == "📉 Extracción & PCA (95% Varianza)":
    st.title("📉 Extracción de Embeddings y Reducción Dimensional (PCA)")
    st.markdown("Análisis de las proyecciones espacio-vectoriales retenidas mediante la técnica PCA sobre las 256 características extraídas de la CNN.")
    
    ruta_features = DATOS_DIR / "features_pca.csv"
    
    if os.path.exists(ruta_features):
        df_feat = pd.read_csv(ruta_features)
        
        # Muestra aleatoria para agilizar renderizado de Plotly
        df_sample = df_feat.sample(min(3000, len(df_feat)), random_state=42)
        
        tab_2d, tab_3d = st.tabs([" Visualización 2D (PC1 vs PC2)", " Visualización 3D (PC1, PC2, PC3)"])
        
        with tab_2d:
            st.plotly_chart(graficar_scatter_2d(df_sample, color_by='etiqueta'), width="stretch", alt="Proyección PCA de la muestra de imágenes por categoría.")
            st.caption("PC1 y PC2 acumulan el 35.75% de la varianza explicada total.")
            
        with tab_3d:
            st.plotly_chart(graficar_scatter_3d(df_sample, color_by='etiqueta'), width="stretch", alt="Proyección PCA de la muestra de imágenes por categoría.")
            st.caption("PC1, PC2 y PC3 acumulan el 46.45% de la varianza explicada total.")
    else:
        st.warning("⚠️ No se encontró el archivo `datos/features_pca.csv`. Asegúrate de haberlo copiado desde tu carpeta Drive.")

# ------------------------------------------------------------------------------
# PESTAÑA 3: MÉTODO DEL CODO
# ------------------------------------------------------------------------------
elif menu == "📐 Método del Codo & Clústeres":
    st.title("📐 Heurística del Método del Codo (Elbow Method)")
    st.markdown("Evaluación de la inercia intra-clúster para explorar un número de agrupaciones sugerido por la heurística \\(k\\).")
    
    ruta_codo = DATOS_DIR / "metodo_codo.csv"
    if not os.path.exists(ruta_codo):
        ruta_codo = DATOS_DIR / "metodos_codo.csv"
        
    if os.path.exists(ruta_codo):
        df_codo = pd.read_csv(ruta_codo)
        fig_codo = graficar_curva_codo_df(df_codo)
        st.plotly_chart(fig_codo, width="stretch", alt="Inercia histórica según k; el codo sugiere k=7 como heurística.")
        
        st.info("📌 **Conclusión del Codo:** La máxima distancia ortogonal a la curva sugiere una posible inflexión en **\\(k=7\\)** clústeres principales.")
    else:
        st.warning("⚠️ No se encontró `datos/metodo_codo.csv`.")

# ------------------------------------------------------------------------------
# PESTAÑA 4: MÉTRICAS & EVALUACIÓN
# ------------------------------------------------------------------------------
elif menu == "📊 Métricas & Evaluación Comparativa":
    st.title("📊 Métricas de Validación de Clústeres")
    st.markdown("Comparación entre métricas intrínsecas (sin etiquetas) y extrínsecas (frente a las 10 clases reales).")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Muestreo Controlado (5,000 filas)")
        historico = pd.read_csv(DATOS_DIR / "metricas_clustering.csv")
        df_comp = historico[historico["n"] == 5000]
        st.dataframe(df_comp, width="stretch", alt="Métricas históricas sobre la misma muestra de cinco mil observaciones.")
        st.caption("Registro histórico; no es una evaluación nueva ni una medición en prueba independiente.")
    with col2:
        st.subheader("K-Means k=10 por subconjunto")
        df_sub = historico[historico["modelo"] == "K-Means k=10"]
        st.dataframe(df_sub, width="stretch", alt="Métricas históricas K-Means k=10 identificadas por subconjunto.")

# ------------------------------------------------------------------------------
# PESTAÑA 5: INFERENCIA EN TIEMPO REAL
# ------------------------------------------------------------------------------
elif menu == "🔮 Inferencia No Supervisada en Tiempo Real":
    st.title("🔮 Asignación No Supervisada de Clústeres en Tiempo Real")
    st.markdown("Suba una imagen de un animal para extraer sus 256 características de la CNN, reducir por PCA (65 PCs) y asignarla a su clúster no supervisado.")
    
    # La composición se calcula sobre train, sin perfiles semánticos inventados.
    features = cargar_features()
    composicion_train = features[features.conjunto == "train"].groupby("cluster_kmeans_10").etiqueta
    INTERPRETACION_K10 = {}
    for cluster, etiquetas in composicion_train:
        counts = etiquetas.value_counts()
        INTERPRETACION_K10[cluster] = f"Clase dominante train: {CLASES[int(counts.index[0])]} ({counts.iloc[0] / len(etiquetas):.1%}, n={len(etiquetas)})"

    archivo_img = st.file_uploader("Seleccione una imagen (JPG, PNG, JPEG)", type=["jpg", "jpeg", "png"])
    
    if archivo_img is not None:
        try:
            img_pil = abrir_imagen(archivo_img)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        
        c1, c2 = st.columns(2)
        
        with c1:
            st.image(img_pil, caption="Imagen de Entrada", width="stretch", alt="Fotografía subida para asignar un clúster.")
            
        with c2:
            with st.spinner("Extrayendo 256 características de la CNN, aplicando PCA (65 PCs) e infiriendo clústeres..."):
                res = motor_unsupervised.procesar_e_inferir(img_pil)
                
            if res:
                k10_id = res['cluster_k10']
                k7_id = res['cluster_k7']
                
                desc_k10 = INTERPRETACION_K10.get(k10_id, "Clúster Mixto")
                
                st.success(f"**Asignación K-Means (k=10):** Clúster #{k10_id}")
                st.markdown(f"📌 **Perfil del Clúster:** *{desc_k10}*")
                
                st.info(f"**Asignación K-Means Codo (k=7):** Clúster #{k7_id}")
                st.write(f"**Distancia Euclidiana al Centroide:** `{res['distancia_centroide']:.4f}`")
                
                # Gráfico de distancias a todos los centroides
                dist_array = res['distancias_todas'][0] if len(res['distancias_todas'].shape) > 1 else res['distancias_todas']
                fig_dist = graficar_distancias_centroides(dist_array)
                st.pyplot(fig_dist, alt="Distancias euclidianas de la imagen a los diez centroides K-Means.")
            else:
                st.error("❌ Verifique que los modelos `modelo_cnn_animales.keras`, `pca_model.joblib` y `kmeans_model.joblib` estén guardados en la carpeta `modelos/`.")