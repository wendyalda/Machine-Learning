import pandas as pd
import streamlit as st
from modulos.interfaz import imagen_actual, modelo_actual, elegir_modelo
from modulos.incertidumbre import scores_probabilidades, estado
from modulos.ood_referencia import referencia_geometrica, calibraciones_probabilidades
from modulos.unsupervised_inference import UnsupervisedInference
from modulos.config import MODELOS_DIR,recurso_local
import joblib

st.title("Detección experimental de imágenes desconocidas")
st.markdown("Un clasificador de diez clases puede asignar Softmax alto a animales desconocidos y objetos. Aquí se comparan indicadores; ninguno garantiza identificar todas las imágenes ajenas al dataset.")
tipo = elegir_modelo("ood_modelo")
im = imagen_actual()
p = modelo_actual(tipo)
scores = scores_probabilidades([p.probabilidades(im)], [p.logits(im)])
calibrations = calibraciones_probabilidades(tipo)
st.dataframe(pd.DataFrame([{'Indicador':name,'Score':float(value[0]),
    'Umbral ID de rechazo':calibrations[name].rechazo if name in calibrations else None,
    'Estado experimental':estado(float(value[0]),calibrations.get(name))} for name,value in scores.items()]),
    alt="Scores Softmax, entropía y energía; decisiones por indicador sólo cuando hay calibración independiente en validación ID.")
if calibrations:
    st.info('Los umbrales se calibraron sólo con validación ID. Falta un corpus OOD independiente para evaluar detección de desconocidos; no se dispone de AUROC/AUPRC OOD.')
else:
    st.info('Sin calibración disponible: no se emite decisión de estos indicadores. Ejecute scripts.calibrar_incertidumbre con embeddings y probabilidades de validación.')


@st.cache_resource(max_entries=2)
def referencia(tipo):
    ref,cals=referencia_geometrica(tipo)
    root=recurso_local('embeddings_'+tipo)
    pca=joblib.load(MODELOS_DIR/'pca_model.joblib' if tipo=='cnn' else root/'pca_nuevo.joblib')
    return ref,cals,pca


if st.toggle("Aplicar referencia geométrica de train y umbrales de validación", key="ood_geometria"):
    try:
        with st.spinner("Preparando referencia y cuantiles de validación…"):
            ref, cals, pca = referencia(tipo)
            geometric = ref.scores(pca.transform(p.extraer(im)))
        rows = [{"Indicador": name, "Score": float(value[0]), "Umbral advertencia": cals[name].advertencia,
                 "Umbral rechazo": cals[name].rechazo, "Estado experimental": estado(float(value[0]), cals[name])}
                for name, value in geometric.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Estados por indicador geométrico con umbrales empíricos calibrados en validación ID.")
        st.caption(f"Referencia: 20.943 train, PCA de {pca.n_components_} dimensiones del modelo. Cuantiles 90%/95% de 2.618 validación ID. Controlan rechazo empírico de conocidos; no demuestran poder de detección OOD. Cada indicador se interpreta por separado.")
    except (OSError, ValueError) as e:
        st.warning(str(e))
st.code("uv run python -m scripts.evaluar_ood --manifest /ruta/corpus_ood.csv", language="bash")
st.caption("Pendiente: 240 imágenes externas revisadas (120 animales desconocidos y 120 objetos; mitad calibración, mitad evaluación), según datos/ood_manifest_plantilla.csv y docs/PROTOCOLO_OOD.md. Una cebra de demostración no cuenta como evaluación. AUROC/AUPRC se reportarán tras completar el corpus.")
