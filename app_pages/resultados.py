import json
import pandas as pd
import streamlit as st
import plotly.express as px
from modulos.config import BASE_DIR, EXPERIMENTOS_DIR
from modulos.interfaz import descargar_csv

st.title("Resultados y documentación")
section = st.segmented_control("Consultar", ["Experimentos", "Documentación"], default="Experimentos")
if section == "Experimentos":
    runs = sorted([p for p in EXPERIMENTOS_DIR.iterdir() if p.is_dir()
                   and any(f.suffix in {'.csv','.json'} for f in p.iterdir())], reverse=True) if EXPERIMENTOS_DIR.is_dir() else []
    if not runs:
        st.info("No hay ejecuciones guardadas. Use los scripts reproducibles; la UI permite también exportar sus experimentos.")
    else:
        selected = st.selectbox("Ejecución local", runs, format_func=lambda p: p.name)
        files = sorted([p for p in selected.iterdir() if p.suffix in {".csv", ".json"}])
        if not files:
            st.info('Esta ejecución todavía no tiene reportes disponibles.')
            st.stop()
        file = st.selectbox("Registro o reporte", files, format_func=lambda p: p.name)
        if file.suffix == ".json":
            st.json(json.loads(file.read_text()))
            st.download_button("Descargar registro JSON", file.read_bytes(), file.name, "application/json")
        else:
            df = pd.read_csv(file)
            st.dataframe(df.head(500), alt="Primeras quinientas filas del registro experimental seleccionado; exportación completa disponible.")
            if {'transformacion','nivel','accuracy','tasa_cambio'} <= set(df.columns):
                chosen = st.selectbox('Transformación del experimento',df.transformacion.unique())
                measure = st.selectbox('Métrica de la curva',['accuracy','f1_macro','tasa_cambio','caida_confianza_clase_original'])
                st.plotly_chart(px.line(df[df.transformacion==chosen],x='nivel',y=measure,markers=True),
                    alt='Resultados medidos de sensibilidad según intensidad de perturbación en la muestra del registro.')
            descargar_csv(df, file.name)
    st.caption("Las ejecuciones se identifican por muestra, semilla, espacio y partición. No compare métricas entre conjuntos diferentes como si fueran equivalentes.")
else:
    files = sorted((BASE_DIR / "docs").glob("*.md"))
    if files:
        path = st.selectbox("Documento académico o técnico", files, format_func=lambda p: p.stem.replace("_", " "))
        st.markdown(path.read_text(encoding="utf-8"))
        st.download_button("Descargar documento", path.read_bytes(), path.name, "text/markdown")
st.info("Los informes distinguen resultados históricos, reproducidos y nuevos. La detección OOD sigue pendiente de un corpus independiente; una demostración visual no valida sus tasas de error.")
