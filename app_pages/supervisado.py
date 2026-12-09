import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from modulos.config import DATOS_DIR, ARTEFACTOS_DIR, EXPERIMENTOS_DIR, MOBILE_PATH, recurso_local
from modulos.metricas import metricas_historicas
from modulos.interfaz import elegir_modelo, modelo_actual, imagen_actual, probabilidades

st.title("Clasificación y evaluación")
section = st.segmented_control("Contenido", ["Clasificación", "Arquitectura", "Entrenamiento", "Evaluación", "Comparación"], default="Clasificación", key="supervisado_seccion")
if section == "Clasificación":
    tipo = elegir_modelo("clasificacion_modelo")
    im = imagen_actual()
    p = modelo_actual(tipo)
    with st.spinner("Calculando la predicción…"):
        r = p.predecir(im)
    left, right = st.columns([1, 2])
    with left:
        st.image(im, width="stretch", alt="Fotografía de entrada para clasificación de animales.")
    with right:
        st.metric("Predicción", r["clase"])
        st.metric("Máxima probabilidad Softmax", f"{r['confianza']:.2f}%")
        st.caption("El clasificador siempre distribuye probabilidad entre diez clases. Una probabilidad alta no acredita que la foto pertenezca a Animals-10.")
    probabilidades(p.probabilidades(im))
elif section == "Arquitectura":
    p = modelo_actual(elegir_modelo("arquitectura_modelo"))
    st.metric("Parámetros", f"{p.modelo.count_params():,}")
    st.dataframe(pd.DataFrame([{"Capa": l.name, "Tipo": l.__class__.__name__, "Parámetros": l.count_params(),
        "Entrenable": l.trainable} for l in p.modelo.layers]), hide_index=True, alt="Capas y parámetros reales del modelo cargado.")
    st.caption("CNN original: Conv 32→64→128→128, Flatten 4608, Dense 256, Dropout 0,5, Softmax 10; entrada RGB 128×128.")
elif section == "Entrenamiento":
    model_kind=elegir_modelo('historial_modelo')
    if model_kind=='mobilenet':
        histories=[]
        for phase in ['congelado','fine_tuning']:
            file=MOBILE_PATH.parent/f'historial_{phase}.csv'
            if file.is_file():histories.append(pd.read_csv(file).assign(Fase=phase))
        if histories:
            hist=pd.concat(histories,ignore_index=True).assign(Época=lambda d:np.arange(1,len(d)+1))
            measure=st.selectbox('Métrica de MobileNetV2',['accuracy','loss'])
            st.plotly_chart(px.line(hist,x='Época',y=[measure,'val_'+measure],markers=True),alt='Historial real de MobileNetV2 sobre train y validación; cambio de fase indicado en la tabla.')
            st.dataframe(hist,hide_index=True,alt='Épocas y métricas reales por fase de entrenamiento.')
            selection=MOBILE_PATH.parent/'seleccion_modelo.json'
            if selection.is_file():st.json(json.loads(selection.read_text()))
            st.caption('Selección por menor val_loss; test no participa en EarlyStopping ni en la elección de fase.')
        else:st.info('El modelo está disponible, pero no se importó su historial.')
        st.stop()
    path = DATOS_DIR / "historial_entrenamiento.csv"
    if path.is_file():
        df = pd.read_csv(path).assign(Época=lambda d: np.arange(1, len(d) + 1))
        metric = st.selectbox("Curva histórica", ["accuracy", "loss"])
        st.plotly_chart(px.line(df, x="Época", y=[metric, "val_" + metric], markers=True),
                        alt="Evolución histórica de entrenamiento y validación; la época 9 minimiza val_loss.")
    st.markdown("CNN histórica: Adam 0,001; batch 32; máximo 20 épocas; EarlyStopping paciencia 5; 14 épocas ejecutadas y pesos de la época 9 restaurados.")
    st.code("uv run python -m scripts.entrenar_mobilenet --epochs 20 --fine-tune 20 --fine-epochs 5", language="bash")
    st.caption('MobileNetV2: consulte su historial real cuando esté activada. El notebook autónomo codigo/AnimalLens_MobileNetV2_autonomo.ipynb permite entrenar y exportar desde Colab.')
elif section == "Evaluación":
    paired=recurso_local('comparacion_modelos')
    if paired is not None:
        kind=elegir_modelo('evaluacion_modelo')
        folder=paired/kind
        st.caption('Evaluación nueva pareada en las mismas 2.618 identidades test; modelo fijado por validación. CNN histórica reproducida en la etapa 2.')
        st.dataframe(pd.DataFrame([json.loads((folder/'metricas.json').read_text())]),alt='Métricas reales del modelo seleccionado en el test original.')
        matrix=pd.read_csv(folder/'matriz_confusion.csv',index_col=0)
        st.plotly_chart(px.imshow(matrix,text_auto=True,labels={'x':'Predicción','y':'Clase real'}),alt='Matriz de confusión real del test con orden fijo de las diez clases.')
        st.dataframe(pd.read_csv(folder/'reporte_por_clase.csv',index_col=0),alt='Precision, recall, F1 y soporte test por clase.')
        st.stop()
    try:
        m = metricas_historicas()
        st.dataframe(pd.DataFrame([m]), alt="Métricas históricas; macro y ponderadas se identifican por separado.")
        reproduced = list(EXPERIMENTOS_DIR.glob('*_reproduccion_historica/comparacion_supervisada.json'))
        st.caption("Fuente: artefactos originales. " + ("La reproducción desde las 2.618 fotografías está disponible en Comparación y Resultados." if reproduced else "La reproducción completa sobre fotografías todavía no está registrada."))
        matrix = pd.read_csv(ARTEFACTOS_DIR / "matriz_confusion.csv", index_col=0)
        st.plotly_chart(px.imshow(matrix, text_auto=True, labels={"x": "Predicción", "y": "Clase real"}), alt="Matriz de confusión histórica sobre las diez categorías.")
        st.dataframe(pd.read_csv(ARTEFACTOS_DIR / "reporte_por_clase.csv", index_col=0), alt="Precision, recall, F1 y soporte históricos por categoría.")
    except (OSError, ValueError) as e:
        st.warning(str(e))
else:
    paired=recurso_local('comparacion_modelos')
    if paired is not None:
        st.dataframe(pd.read_csv(paired/'comparacion.csv'),hide_index=True,alt='CNN y MobileNetV2 evaluadas en idénticas fotografías test; parámetros, tamaño y latencia bajo el mismo protocolo.')
        st.json(json.loads((paired/'comparacion_pareada.json').read_text()))
        st.caption('Latencia: mismo proceso CPU, primeras cien fotos test, tf.function batch1, tensor preparado y cinco calentamientos. Los resultados de robustez y representación se detallan en Experimentos.')
        st.stop()
    records = [json.loads(p.read_text()) for p in sorted(EXPERIMENTOS_DIR.glob("*/metricas.json"))]
    if records:
        st.dataframe(pd.DataFrame(records), alt="Evaluaciones reproducidas con partición y huellas del modelo y de las observaciones.")
        st.caption("Compare únicamente ejecuciones sobre la misma partición y huella de observaciones. Los tiempos dependen del hardware y del calentamiento.")
    else:
        st.info("No hay evaluaciones nuevas de CNN/MobileNetV2. La comparación de desempeño está pendiente de las fotografías y del modelo alternativo entrenado.")
