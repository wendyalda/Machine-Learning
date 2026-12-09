"""Paquetes de resultados propios con integridad y particiones verificables."""
import json
from pathlib import Path
import zipfile
import hashlib
from .config import DATOS_DIR, CLASES_ORIGEN
from .recursos import inspeccionar_zip, extraer_zip_seguro
from .datos import cargar_particion, huella_filas


def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def exportar_paquete(entrenamiento, evaluacion, embeddings, destino):
    training, evaluation, features=map(Path,[entrenamiento,evaluacion,embeddings])
    cfg=json.loads((training/'configuracion.json').read_text())
    state=json.loads((training/'entrenamiento.json').read_text())
    selection=json.loads((training/'seleccion_modelo.json').read_text())
    metrics=json.loads((evaluation/'metricas.json').read_text())
    provenance=json.loads((features/'procedencia.json').read_text())
    model=training/'mobilenetv2_animales.keras'
    if (state.get('estado')!='completo' or selection.get('test_consultado') is not False
        or selection.get('modelo_sha256')!=hash_file(model)):
        raise ValueError('Entrenamiento incompleto o selección sin protocolo de test reservado.')
    test=cargar_particion('test')
    if (metrics.get('particion')!='test' or metrics.get('modelo_sha256')!=hash_file(model)
        or metrics.get('n')!=len(test) or metrics.get('filas_sha256')!=huella_filas(test)):
        raise ValueError('La evaluación final no corresponde al modelo seleccionado.')
    if provenance.get('modelo_sha256')!=hash_file(model) or provenance.get('tipo')!='mobilenet':
        raise ValueError('Los embeddings no corresponden al modelo final.')
    files={}
    for prefix,folder in [('entrenamiento',training),('evaluacion',evaluation),('embeddings',features)]:
        for path in folder.iterdir():
            if path.is_file() and '.tmp' not in path.name:
                files[f'{prefix}/{path.name}']=path
    for split in ['train','val','test']:
        files[f'particiones/{split}.csv']=DATOS_DIR/f'{split}.csv'
    manifest={'schema':1,'tipo':'animallens_mobilenet_resultados','clases_origen':CLASES_ORIGEN,
        'manifiestos_sha256':cfg['manifiestos_sha256'],'modelo_sha256':hash_file(model),
        'archivos':{name:{'bytes':p.stat().st_size,'sha256':hash_file(p)} for name,p in files.items()}}
    with zipfile.ZipFile(destino,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name,path in files.items():z.write(path,name)
        z.writestr('paquete.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    return manifest


def verificar_paquete(path):
    inspeccionar_zip(path)
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('paquete.json'))
        if manifest.get('schema')!=1 or manifest.get('tipo')!='animallens_mobilenet_resultados':
            raise ValueError('Tipo de paquete desconocido.')
        if manifest['clases_origen']!=CLASES_ORIGEN:
            raise ValueError('Orden de categorías incompatible.')
        expected={s:hash_file(DATOS_DIR/f'{s}.csv') for s in ['train','val','test']}
        if manifest['manifiestos_sha256']!=expected:
            raise ValueError('El paquete usa otras particiones.')
        actual={i.filename for i in z.infolist() if not i.is_dir()}
        if actual!=set(manifest['archivos'])|{'paquete.json'}:
            raise ValueError('Archivos no declarados o ausentes en el ZIP.')
        for name,info in manifest['archivos'].items():
            h=hashlib.sha256()
            with z.open(name) as f:
                for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
            if z.getinfo(name).file_size!=info['bytes'] or h.hexdigest()!=info['sha256']:
                raise ValueError(f'Integridad incorrecta: {name}')
        for split,value in expected.items():
            if manifest['archivos'][f'particiones/{split}.csv']['sha256']!=value:
                raise ValueError('Manifiestos incluidos diferentes de los declarados.')
        required={'entrenamiento/mobilenetv2_animales.keras','entrenamiento/configuracion.json',
            'entrenamiento/entrenamiento.json','entrenamiento/seleccion_modelo.json',
            'evaluacion/metricas.json','evaluacion/reporte_por_clase.csv','evaluacion/matriz_confusion.csv',
            'embeddings/procedencia.json','embeddings/metadata.csv','embeddings/features.npy',
            'embeddings/probabilidades.npy','embeddings/pca_nuevo.joblib','embeddings/avance.json'}
        if not required<=actual:raise ValueError('Paquete incompleto: faltan resultados requeridos.')
        read=lambda name:json.loads(z.read(name))
        selection=read('entrenamiento/seleccion_modelo.json');state=read('entrenamiento/entrenamiento.json')
        metrics=read('evaluacion/metricas.json');provenance=read('embeddings/procedencia.json')
        model_hash=manifest['archivos']['entrenamiento/mobilenetv2_animales.keras']['sha256']
        if (state.get('estado')!='completo' or selection.get('test_consultado') is not False
            or selection.get('modelo_sha256')!=model_hash or manifest['modelo_sha256']!=model_hash
            or metrics.get('modelo_sha256')!=model_hash or provenance.get('modelo_sha256')!=model_hash
            or metrics.get('particion')!='test' or metrics.get('n')!=len(cargar_particion('test'))
            or metrics.get('filas_sha256')!=huella_filas(cargar_particion('test'))
            or provenance.get('tipo')!='mobilenet' or read('embeddings/avance.json').get('estado')!='completo'):
            raise ValueError('Procedencia, selección o evaluación incompatibles con el modelo final.')
    return manifest


def importar_paquete(path,destino):
    manifest=verificar_paquete(path)
    extraer_zip_seguro(path,destino)
    return manifest
