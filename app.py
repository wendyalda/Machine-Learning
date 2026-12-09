import streamlit as st
from modulos.config import CNN_PATH, MOBILE_PATH, raiz_dataset

st.set_page_config(page_icon=":material/pets:", layout="wide")
st.sidebar.title("AnimalLens AI")
st.sidebar.caption("Laboratorio de inteligencia visual · UMSS · Grupo 8")
upload_version=st.session_state.get('version_cargador',0)
upload_key='imagen_global' if upload_version==0 else f'imagen_global_{upload_version}'


def conservar_fotografia():
    file=st.session_state.get(upload_key)
    st.session_state['foto_compartida']={'nombre':file.name,'contenido':file.getvalue()} if file else None


def quitar_fotografia():
    st.session_state['foto_compartida']=None
    st.session_state['version_cargador']=upload_version+1


st.sidebar.file_uploader("Fotografía para el laboratorio", type=["jpg", "jpeg", "png", "webp"], key=upload_key,
                         on_change=conservar_fotografia,
                         help="La imagen se procesa localmente; puede reutilizarla en las secciones del laboratorio.")
if st.session_state.get('foto_compartida'):
    st.sidebar.caption('Fotografía conservada: '+st.session_state['foto_compartida']['nombre'])
    st.sidebar.button('Quitar fotografía',key='quitar_fotografia',on_click=quitar_fotografia)
from modulos.config import recurso_local
import json
case_registry=recurso_local('casos_defensa')
if case_registry is not None and case_registry.is_file():
    if st.sidebar.toggle('Usar un caso de defensa',key='usar_caso_defensa',persist_state='session',help='Ejemplos ilustrativos seleccionados en validación. Una foto subida tiene prioridad.'):
        cases=json.loads(case_registry.read_text())['casos']
        labels={c['id']:f"{c['id'].replace('_',' ')} · {c['clase_real']}" for c in cases}
        st.sidebar.selectbox('Caso reproducible',list(labels),format_func=lambda value:labels[value],key='caso_defensa_id',persist_state='session')
        st.sidebar.caption('Selección ilustrativa; no representa una muestra estadística.')
st.sidebar.caption(f"CNN: {'disponible' if CNN_PATH.is_file() else 'ausente'} · MobileNetV2: {'disponible' if MOBILE_PATH.is_file() else 'pendiente de entrenamiento'}")
st.sidebar.caption(f"Fotografías Animals-10: {'ruta configurada' if raiz_dataset() else 'no encontradas'}")
st.sidebar.caption("Tema claro u oscuro: menú superior → Configuración → Apariencia.")


def pagina(file, titulo, icono, ayuda):
    return st.Page(f"app_pages/{file}.py", title=titulo, icon=f":material/{icono}:", help=ayuda)


nav = st.navigation({
    "Inicio": [pagina("inicio", "El proyecto", "home", "Objetivos académicos, recursos disponibles y resultados históricos.")],
    "Aprendizaje supervisado": [pagina("supervisado", "Clasificación y evaluación", "pets", "Clasifique una foto y consulte arquitectura, entrenamiento y métricas de la CNN y MobileNetV2.")],
    "Aprendizaje no supervisado": [
        pagina("explorador", "Espacio de características", "scatter_plot", "Explore PCA y UMAP en 2D/3D, clases, clústeres, centroides y nuevas imágenes."),
        pagina("agrupamiento", "Comparar agrupamientos", "hub", "Compare K-Means, Ward, DBSCAN y HDBSCAN sobre la misma muestra train y espacio completo.")],
    "Laboratorio experimental": [
        pagina("explicabilidad", "Grad-CAM", "visibility", "Compare explicaciones de la clase predicha y una clase alternativa sin modificar el modelo."),
        pagina("robustez", "Robustez", "tune", "Aplique perturbaciones controladas y mida curvas de sensibilidad pareadas."),
        pagina("similitud", "Similitud visual", "image_search", "Recupere vecinos de entrenamiento con distancia euclidiana o similitud coseno y evalúe en validación."),
        pagina("desconocidos", "Imágenes desconocidas", "help", "Inspeccione incertidumbre y distancias calibradas con validación; detector OOD experimental."),
        pagina("diagnostico", "Diagnóstico de errores", "troubleshoot", "Integre clasificación, Grad-CAM, clúster, vecinos, perturbaciones e incertidumbre mediante reglas medibles.")],
    "Resultados y documentación": [pagina("resultados", "Experimentos y metodología", "menu_book", "Consulte experimentos reales, exporte reportes y revise metodología, limitaciones y defensa.")],
})
nav.run()
