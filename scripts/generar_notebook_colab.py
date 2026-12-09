"""Genera un cuaderno autónomo reutilizando código y manifiestos del repositorio."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile
from modulos.config import BASE_DIR


def construir_bundle():
    paths=[p for folder in ['modulos','scripts'] for p in (BASE_DIR/folder).glob('*.py')
           if p.name not in {'gradcacm.py','generar_notebook_colab.py'}]
    paths += [BASE_DIR/'pyproject.toml',BASE_DIR/'uv.lock']
    paths += [BASE_DIR/'datos'/f'{s}.csv' for s in ['train','val','test']]
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in sorted(paths):
            # Fecha fija: mismo código produce exactamente el mismo bundle.
            item=zipfile.ZipInfo(path.relative_to(BASE_DIR).as_posix(),date_time=(2026,1,1,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(item,path.read_bytes())
    return buffer.getvalue()


def generar(destino):
    payload=construir_bundle();digest=hashlib.sha256(payload).hexdigest()
    cells=[]
    def md(source):cells.append({'cell_type':'markdown','metadata':{},'source':source.splitlines(keepends=True)})
    def code(source):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':source.splitlines(keepends=True)})
    md('''# AnimalLens AI — MobileNetV2 autónoma y recuperable

UMSS · Grupo 8. Ejecute las celdas en orden. Este archivo incluye el código y las
particiones exactas; no necesita subir ni clonar el repositorio. No incluye fotos
ni modelos. El ZIP Animals-10 se obtiene del enlace original y se verifica por
tamaño/SHA/MD5/CRC. Sólo una celda contiene opciones editables.

El entrenamiento selecciona con validación y guarda checkpoints completos en
Drive por defecto. La prueba final se ejecuta después de cerrar la selección.
No hay métricas ni salidas precalculadas. Si no dispone de GPU, puede elegir CPU.
''')
    code('''from pathlib import Path
import os
# ÚNICA CELDA DE CONFIGURACIÓN
USAR_GPU = True
RESPALDAR_EN_DRIVE = True
ZIP_LOCAL = None  # Opcional: Path("/content/drive/MyDrive/Animals-10.zip")
EPOCAS_CONGELADO = 20
CAPAS_FINE_TUNING = 20
EPOCAS_FINE_TUNING = 5
BATCH_SIZE = 32
TRABAJO = Path("/content/animallens_ai") if Path("/content").is_dir() else Path.cwd()/"animallens_notebook"
CARPETA_DRIVE = Path("/content/drive/MyDrive/AnimalLensAI/tercera_etapa")
os.environ["CUDA_VISIBLE_DEVICES"] = "0" if USAR_GPU else "-1"
''')
    md('## Entorno y código integrados\n\nuv crea Python 3.12 y usa el lock incluido. GPU añade las librerías CUDA de la\nmisma versión de TensorFlow; se verifica el dispositivo antes de entrenar.\n')
    code('''import base64, hashlib, io, json, shutil, subprocess, sys, zipfile
''' + f'BUNDLE_SHA256 = "{digest}"\nBUNDLE_B64 = "{base64.b64encode(payload).decode()}"\n' + '''
blob = base64.b64decode(BUNDLE_B64)
assert hashlib.sha256(blob).hexdigest() == BUNDLE_SHA256
TRABAJO.mkdir(parents=True, exist_ok=True)
CODIGO = TRABAJO/("codigo_"+BUNDLE_SHA256[:12])
if not CODIGO.exists():
    CODIGO.mkdir()
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for info in archive.infolist():
            assert not Path(info.filename).is_absolute() and ".." not in Path(info.filename).parts
            path=CODIGO/info.filename;path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as output:output.write(archive.read(info))
else:
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        assert all(hashlib.sha256((CODIGO/i.filename).read_bytes()).digest()==hashlib.sha256(archive.read(i)).digest() for i in archive.infolist())
if shutil.which("uv") is None:
    subprocess.run([sys.executable,"-m","pip","install","uv"],check=True)
UV=shutil.which("uv")
subprocess.run([UV,"sync","--locked","--no-dev"],cwd=CODIGO,check=True)
PYTHON=CODIGO/".venv/bin/python"
extras=["gdown==5.2.0"]+(["tensorflow[and-cuda]==2.22.0"] if USAR_GPU else [])
subprocess.run([UV,"pip","install","--python",str(PYTHON),*extras],cwd=CODIGO,check=True)
def ejecutar(*args):
    subprocess.run([str(PYTHON),*map(str,args)],cwd=CODIGO,env=os.environ.copy(),check=True)
device_code="import tensorflow as tf; ds=tf.config.list_physical_devices('GPU'); print('GPU:',ds); " + ("assert ds, 'Active GPU en Entorno de ejecución o cambie USAR_GPU=False en configuración'" if USAR_GPU else "print('CPU seleccionada')")
ejecutar("-c",device_code)
''')
    md('''## Persistencia y reanudación

Si usa Drive, autorice su montaje en la ventana normal de Colab. No se solicitan
contraseñas ni cookies. Los checkpoints se guardan allí; las imágenes se extraen
en el disco local para evitar miles de lecturas remotas. Si se interrumpe el
proceso, vuelva a ejecutar las celdas: `--reanudar` recupera pesos, optimizador,
época y callbacks. El RNG/orden del dataset no es idéntico bit a bit al reanudar.
''')
    code('''if RESPALDAR_EN_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RESULTADOS=CARPETA_DRIVE
else:
    RESULTADOS=TRABAJO/"resultados"
RESULTADOS.mkdir(parents=True,exist_ok=True)
RUN=RESULTADOS/"entrenamiento"
(RESULTADOS/"bundle_sha256.txt").write_text(BUNDLE_SHA256+chr(10))
subprocess.run([UV,"pip","freeze","--python",str(PYTHON)],cwd=CODIGO,check=True,stdout=(RESULTADOS/"entorno_ejecutado.txt").open("w"))
''')
    md('''## Dataset y particiones originales

El enlace es el Animals-10 original del grupo. Si Drive limita la descarga, coloque
su ZIP existente en Drive y cambie sólo `ZIP_LOCAL` en la primera celda. No obtenga
otra versión para sustituirlo silenciosamente. El código contiene train/val/test
originales y verifica sus hashes, etiquetas, rutas, imágenes y duplicados exactos.
''')
    code('''ZIP=Path(ZIP_LOCAL) if ZIP_LOCAL else TRABAJO/"Animals-10.zip"
if not ZIP.is_file():
    code_download="import gdown; p=gdown.download(id='1fIXSMdMmoJgKjM5jlEHigflY2kEx3gWY', output="+repr(str(ZIP))+", quiet=False); assert p, 'Descarga no disponible; use ZIP_LOCAL'"
    ejecutar("-c",code_download)
DATASET=TRABAJO/"dataset"
os.environ["ANIMALLENS_DATASET"]=str(DATASET/"raw-img")
ejecutar("-m","scripts.preparar_dataset","--zip",ZIP,"--destino",DATASET)
ejecutar("-c","from modulos.config import CLASES,CLASES_ORIGEN; from modulos.datos import verificar_particiones; print(list(enumerate(zip(CLASES,CLASES_ORIGEN)))); print({s:len(d) for s,d in verificar_particiones().items()})")
''')
    md('''## Entrenamiento y selección exclusivamente con validación

Backbone ImageNet congelado, Dense 256, Dropout 0,5, Adam 0,001. Fine-tuning de
últimas capas a 0,00001, BatchNormalization congelada, EarlyStopping paciencia 5,
ReduceLROnPlateau y ModelCheckpoint mejor/último por fase. Entre fases se elige
el menor val_loss. El entrenamiento no utiliza fotografías test; la siguiente
sección evalúa el candidato fijado. La auditoría de integridad previa puede
decodificar todo el corpus sin calcular predicciones ni ajustar pesos con test.
''')
    code('''if (RUN/"configuracion.json").is_file():
    ejecutar("-m","scripts.entrenar_mobilenet","--reanudar",RUN)
else:
    ejecutar("-m","scripts.entrenar_mobilenet","--epochs",EPOCAS_CONGELADO,"--fine-tune",CAPAS_FINE_TUNING,"--fine-epochs",EPOCAS_FINE_TUNING,"--batch-size",BATCH_SIZE,"--output",RUN)
selection=json.loads((RUN/"seleccion_modelo.json").read_text())
assert json.loads((RUN/"entrenamiento.json").read_text())["estado"]=="completo"
assert selection["test_consultado"] is False
MODELO=RUN/"mobilenetv2_animales.keras"
print(selection)
''')
    md('''## Evaluación final reservada y exportación de embeddings

Se evalúa sólo el modelo elegido. La celda reutiliza una evaluación terminada;
no se seleccionan hiperparámetros con test. Se exportan métricas macro/ponderadas,
por clase, matriz y probabilidades. El PCA nuevo de embeddings se ajusta sólo
con train, aunque después transforme los tres subconjuntos.
''')
    code('''EVALUACION=RESULTADOS/"evaluacion_test"
if not (EVALUACION/"metricas.json").is_file():
    ejecutar("-m","scripts.evaluar_modelo","--modelo",MODELO,"--tipo","mobilenet","--split","test","--batch-size",BATCH_SIZE,"--output",EVALUACION)
metrics=json.loads((EVALUACION/"metricas.json").read_text())
assert metrics["modelo_sha256"]==selection["modelo_sha256"]
EMBEDDINGS=RESULTADOS/"embeddings"
complete=(EMBEDDINGS/"avance.json").is_file() and json.loads((EMBEDDINGS/"avance.json").read_text()).get("estado")=="completo"
if not complete:
    if EMBEDDINGS.exists():
        from datetime import datetime,timezone
        EMBEDDINGS.rename(EMBEDDINGS.with_name("embeddings_incompletos_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")))
    ejecutar("-m","scripts.extraer_embeddings","--modelo",MODELO,"--tipo","mobilenet","--batch-size",BATCH_SIZE,"--output",EMBEDDINGS)
assert json.loads((EMBEDDINGS/"procedencia.json").read_text())["modelo_sha256"]==selection["modelo_sha256"]
print(metrics)
''')
    md('''## ZIP verificable para el proyecto local

Contiene modelo final, checkpoints, historiales, selección/hiperparámetros,
evaluación test, embeddings/metadatos/PCA, particiones y hashes. No lleva fotos
del dataset ni credenciales. En el proyecto local ejecute:

`uv run python -m scripts.importar_resultados --zip /ruta/AnimalLens_resultados.zip --activar`

El importador compara particiones/categorías/hashes antes de cargar el modelo,
crea una carpeta nueva y conserva la CNN original. Reinicie Streamlit al activar.
''')
    code('''PAQUETE=RESULTADOS/("AnimalLens_resultados_"+selection["modelo_sha256"][:12]+".zip")
if not PAQUETE.is_file():
    ejecutar("-m","scripts.exportar_resultados","--entrenamiento",RUN,"--evaluacion",EVALUACION,"--embeddings",EMBEDDINGS,"--zip",PAQUETE)
ejecutar("-c","from modulos.paquetes import verificar_paquete; p=verificar_paquete("+repr(str(PAQUETE))+"); print('Paquete válido:',len(p['archivos']),'archivos')")
print("Paquete:",PAQUETE)
try:
    from google.colab import files
    files.download(str(PAQUETE))
except ImportError:
    print("Archivo guardado localmente; copie el ZIP al proyecto principal.")
''')
    for i,cell in enumerate(cells):cell['id']=f'animallens-auto-{i:02}'
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},
        'animallens':{'bundle_sha256':digest,'autonomo':True,'manifiestos_incluidos':True}},'cells':cells}
    Path(destino).write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return digest


if __name__=='__main__':
    target=BASE_DIR/'codigo/AnimalLens_MobileNetV2_autonomo.ipynb'
    digest=generar(target)
    print(f'Cuaderno autónomo: {target.name}; bundle SHA256 {digest}')
