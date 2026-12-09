from io import BytesIO
from pathlib import Path
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("file", ["app.py", "app_supervisado.py", "app_no_supervisado.py"])
def test_entradas_originales_y_unificada(file):
    app = AppTest.from_file(str(ROOT / file), default_timeout=30).run()
    assert not app.exception
    if file != "app.py":
        for option in app.radio[0].options:
            app.radio[0].set_value(option).run()
            assert not app.exception


def test_navegacion_y_clasificacion_real():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    for page in sorted((ROOT / "app_pages").glob("*.py")):
        app.switch_page(str(page.relative_to(ROOT))).run()
        assert not app.exception, page.name
    app.switch_page("app_pages/supervisado.py").run()
    data = BytesIO()
    Image.new("RGB", (80, 90), (130, 60, 20)).save(data, format="PNG")
    app.file_uploader(key="imagen_global").upload("patron_sintetico.png", data.getvalue()).run()
    assert not app.exception
    assert app.metric[0].label == "Predicción"
    for page in ["explicabilidad", "robustez", "desconocidos", "diagnostico"]:
        app.switch_page(f"app_pages/{page}.py").run()
        assert not app.exception, page


def test_experimentos_interactivos_y_recursos_ausentes():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.switch_page("app_pages/agrupamiento.py").run()
    app.slider[0].set_value(200)
    app.form_submit_button[0].click().run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 3
    app.switch_page("app_pages/explorador.py").run()
    assert not app.exception
    assert any("DBSCAN" in option for option in app.selectbox(key="explorador_color").options)
    app.selectbox(key="explorador_color").select("DBSCAN · experimento train").run()
    assert not app.exception
    app.switch_page("app_pages/similitud.py").run()
    app.button(key="similitud_evaluar").click().run()
    assert not app.exception
    app.segmented_control(key="similitud_espacio").set_value("Embedding original").run()
    assert not app.exception
    app.switch_page("app_pages/desconocidos.py").run()
    app.file_uploader(key="imagen_global").upload("roto.png", b"datos invalidos").run()
    assert not app.exception and app.error


def test_resultados_ignora_carpetas_de_referencia_sin_reportes(tmp_path, monkeypatch):
    empty=tmp_path/'recursos_notebooks';empty.mkdir();(empty/'original.ipynb').write_text('{}')
    run=tmp_path/'ejecucion';run.mkdir();(run/'registro.json').write_text('{"estado":"fixture"}')
    monkeypatch.setattr('modulos.config.EXPERIMENTOS_DIR',tmp_path)
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    app.switch_page('app_pages/resultados.py').run()
    assert not app.exception
    assert app.selectbox[0].options==['ejecucion']


def test_fotografia_real_en_laboratorio_y_exclusion_por_hash():
    from modulos.datos import cargar_particion, resolver_imagen
    row=cargar_particion('train').iloc[0]
    path=resolver_imagen(row.ruta)
    if path is None:
        pytest.skip('Dataset opcional ausente')
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=40).run()
    app.file_uploader(key='imagen_global').upload('consulta_renombrada.jpg',path.read_bytes()).run()
    app.switch_page('app_pages/similitud.py').run()
    app.segmented_control(key='similitud_origen').set_value('Fotografía subida').run()
    assert not app.exception
    assert row.ruta not in app.dataframe[0].value.ruta.tolist()
    for name in ['explicabilidad','desconocidos','diagnostico']:
        app.switch_page(f'app_pages/{name}.py').run()
        assert not app.exception


def test_casos_defensa_y_comparacion_real():
    from modulos.config import recurso_local,MOBILE_PATH
    if recurso_local('casos_defensa') is None:
        pytest.skip('Registro de casos ilustrativos opcional ausente')
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=40).run()
    app.toggle(key='usar_caso_defensa').set_value(True).run()
    app.selectbox(key='caso_defensa_id').set_value('incorrecta').run()
    app.switch_page('app_pages/diagnostico.py').run()
    assert not app.exception
    assert app.metric[0].value=='Gallina'
    if MOBILE_PATH.is_file():
        assert len(app.metric)>=2
        app.switch_page('app_pages/supervisado.py').run()
        app.segmented_control(key='supervisado_seccion').set_value('Comparación').run()
        assert not app.exception
        assert set(app.dataframe[0].value.tipo)=={'cnn','mobilenet'}
        app.segmented_control(key='supervisado_seccion').set_value('Entrenamiento').run()
        app.selectbox(key='historial_modelo').set_value('MobileNetV2').run()
        assert not app.exception
        assert {'congelado','fine_tuning'}<=set(app.dataframe[0].value.Fase)


def test_representaciones_y_cinco_indicadores_mobile():
    from modulos.config import MOBILE_PATH,recurso_local
    if not MOBILE_PATH.is_file() or recurso_local('calibracion_interfaz_mobilenet') is None:
        pytest.skip('Modelo MobileNetV2 y calibración opcionales ausentes')
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=40).run()
    app.toggle(key='usar_caso_defensa').set_value(True).run()
    app.switch_page('app_pages/explorador.py').run()
    app.selectbox(key='explorador_fuente').set_value('MobileNetV2 · extracción nueva').run()
    assert not app.exception
    app.switch_page('app_pages/similitud.py').run()
    app.selectbox(key='similitud_fuente').set_value('MobileNetV2 · extracción nueva').run()
    assert not app.exception and len(app.dataframe[0].value)>0
    app.switch_page('app_pages/desconocidos.py').run()
    app.selectbox(key='ood_modelo').set_value('MobileNetV2').run()
    app.toggle(key='ood_geometria').set_value(True).run()
    assert not app.exception
    assert len(app.dataframe[0].value)==3 and len(app.dataframe[1].value)==2


def test_foto_compartida_se_conserva_y_puede_quitarse():
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    data=BytesIO();Image.new('RGB',(35,40),(90,140,60)).save(data,format='PNG')
    app.file_uploader(key='imagen_global').upload('foto_persistente.png',data.getvalue()).run()
    assert app.session_state['foto_compartida']['contenido']==data.getvalue()
    app.switch_page('app_pages/supervisado.py').run()
    assert not app.exception and app.metric[0].label=='Predicción'
    app.button(key='quitar_fotografia').click().run()
    assert app.session_state['foto_compartida'] is None
    assert not app.metric
    assert app.file_uploader(key='imagen_global_1')
