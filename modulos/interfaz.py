"""Recursos compartidos de UI; el cálculo científico vive en otros módulos."""
import hashlib
from io import BytesIO
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from .config import CNN_PATH, MOBILE_PATH, CLASES
from .datos import abrir_imagen, resolver_imagen
from .cnn_inference import CNNInferencia
from .representaciones import cargar_representacion


@st.cache_resource(max_entries=2)
def predictor(tipo="cnn"):
    return CNNInferencia(MOBILE_PATH if tipo == "mobilenet" else CNN_PATH, tipo)


@st.cache_data(max_entries=4)
def representacion(carpeta=None, reducida=True):
    return cargar_representacion(carpeta, reducida)


def imagen_actual():
    content=contenido_fotografia_actual()
    if content is None:
        case=caso_actual()
        if case is not None:
            path=resolver_imagen(case['ruta'])
            if path is not None:
                st.caption(f"Caso ilustrativo: {case['id']} · categoría real: {case['clase_real']} · {case['particion']}")
                if 'atribucion' in case:
                    st.caption('Cebra de Queen Asali: [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Common_Zebra.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). La visualización puede redimensionar y superponer Grad-CAM.')
                return abrir_imagen(path)
        st.info("Suba una fotografía en la barra lateral para usar este experimento.")
        st.stop()
    try:
        return abrir_imagen(BytesIO(content))
    except ValueError as e:
        st.error(str(e))
        st.stop()


def modelo_actual(tipo="cnn"):
    p = predictor(tipo)
    if p.modelo is None:
        st.warning(p.error or "Modelo no disponible.")
        st.stop()
    return p


def elegir_modelo(key):
    types = {"CNN original": "cnn"}
    if MOBILE_PATH.is_file():
        types["MobileNetV2"] = "mobilenet"
    return types[st.selectbox("Modelo de clasificación", list(types), key=key)]


def probabilidades(p, otra=None):
    df = pd.DataFrame({"Categoría": CLASES, "Original": np.asarray(p) * 100})
    if otra is not None:
        df["Transformada"] = np.asarray(otra) * 100
    long = df.melt(id_vars="Categoría", var_name="Imagen", value_name="Probabilidad (%)")
    st.plotly_chart(px.bar(long, x="Categoría", y="Probabilidad (%)", color="Imagen", barmode="group"),
                    width="stretch", alt="Distribución Softmax por las diez categorías; no representa certeza de acierto.")


def mostrar_gradcam(p, imagen, clase=None, alpha=0.45, caption="Grad-CAM"):
    from .gradcam import GradCAM
    cam = GradCAM(p.modelo)
    result = cam.generar(p.preprocesar_imagen(imagen), clase)
    _, overlay = cam.visualizar(imagen, result["mapa"], alpha)
    st.image(overlay, caption=f"{caption} · {CLASES[result['indice_clase']]}",
             width="stretch", alt=f"Zonas con activación positiva para {CLASES[result['indice_clase']]}; explicación Grad-CAM.")
    st.caption(f"Capa {result['capa']} · {result['dimensiones']} · logit de clase")
    if result["sin_activaciones"]:
        st.info("El mapa no tiene activaciones positivas para esta clase.")
    return result


def mostrar_vecinos(result):
    st.dataframe(result.assign(categoria=result.etiqueta.map(dict(enumerate(CLASES)))),
                 hide_index=True, alt="Ranking de imágenes recuperadas con clase, clúster y distancia.")
    columns = st.columns(4)
    for i, row in enumerate(result.head(12).itertuples()):
        with columns[i % 4]:
            path = resolver_imagen(row.ruta)
            if path:
                st.image(abrir_imagen(path), caption=f"#{row.ranking} · {CLASES[row.etiqueta]}",
                         width="stretch", alt=f"Vecino {row.ranking}, categoría conocida {CLASES[row.etiqueta]}.")
    if not any(resolver_imagen(r) for r in result.ruta.head(12)):
        st.caption("Ranking funcional sobre embeddings; fotografías ausentes. Configure ANIMALLENS_DATASET para mostrarlas.")


def descargar_csv(df, nombre, key=None):
    st.download_button("Descargar resultados CSV", df.to_csv(index=False).encode("utf-8"), nombre,
                       "text/csv", key=key)


def huella_imagen(imagen):
    return hashlib.sha256(imagen.tobytes()).hexdigest()


def huella_archivo_actual():
    content=contenido_fotografia_actual()
    if content is not None:return hashlib.sha256(content).hexdigest()
    case=caso_actual()
    return case['sha256'] if case else None


def contenido_fotografia_actual():
    saved=st.session_state.get('foto_compartida')
    if saved is not None:return saved['contenido']
    version=st.session_state.get('version_cargador',0)
    file=st.session_state.get('imagen_global' if version==0 else f'imagen_global_{version}')
    return file.getvalue() if file is not None else None


def caso_actual():
    if not st.session_state.get('usar_caso_defensa'):return None
    import json
    from .config import recurso_local
    path=recurso_local('casos_defensa')
    if path is None or not path.is_file():return None
    key=st.session_state.get('caso_defensa_id')
    return next((c for c in json.loads(path.read_text())['casos'] if c['id']==key),None)
