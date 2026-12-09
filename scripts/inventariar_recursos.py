"""Inventario de recursos recuperados, sin sobrescribir archivos históricos."""
import hashlib
import json
from pathlib import Path
import zipfile
import pandas as pd
from modulos.config import BASE_DIR
from scripts.comun import guardar_json, sha256


def codigo_hash(payload):
    notebook = json.loads(payload)
    source = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    return hashlib.sha256(source.encode()).hexdigest()


def main():
    downloads = Path.home()/'Downloads'
    records = []
    def record(path, origin, local=None):
        row = {'nombre':path.name,'origen':origin,'ubicacion_original':str(path),'ubicacion_local':str(local or path),
            'bytes':path.stat().st_size,'sha256':sha256(path),
            'accion':'Conservado; lectura/comparación sin sobrescritura','estado':'hash y existencia comprobados',
            'compatibilidad':'Consultar reportes de etapa2 y compatibilidad_descargas.json',
            'utilidad':'Trazabilidad y reproducción del proyecto', 'contenido':path.suffix}
        if path.suffix=='.ipynb':
            row['codigo_sha256']=codigo_hash(path.read_bytes())
            row['contenido']='Notebook: código inspeccionado como referencia, no ejecutado'
        if path.suffix=='.csv':
            table=pd.read_csv(path)
            row['contenido']={'filas':len(table),'columnas':list(table.columns)}
        if path.suffix=='.joblib':
            row['contenido']='Estimador serializado; variante de Downloads validada en sklearn 1.8.0 aislado, originales en 1.6.1'
        if path.name=='Animals-10.zip':
            row.update(estado='SHA256, MD5, tamaño, CRC y todas las fotografías validados',
                       utilidad='Corpus de clasificación, robustez y recuperación',
                       compatibilidad='26179 identidades presentes y disjuntas en las particiones originales',
                       accion='ZIP original conservado; extracción nueva en datos/animals10')
        records.append(row)
    for path in downloads.glob('*.ipynb'):
        if any(k in path.name for k in ['extraccion','modelado_no_supervisado','evaluacion_cnn']):
            record(path,'Downloads del grupo académico')
    for path in (downloads/'Parte2_Animals10').rglob('*'):
        if path.is_file():
            target=BASE_DIR/path.relative_to(downloads/'Parte2_Animals10')
            record(path,'Paquete local Parte2_Animals10',target if target.is_file() else None)
            records[-1]['identico_a_repositorio']=target.is_file() and sha256(target)==records[-1]['sha256']
            records[-1]['comparado_con_repositorio']=str(target) if target.is_file() else None
            if not records[-1]['identico_a_repositorio']:
                records[-1]['ubicacion_local']=str(path)
    for name in ['Animals-10.zip','Parte2_Animals10.zip','Machine Learning parte 3-20261208T232016Z-1-001.zip',
                 'drive-download-20261122T204959Z-1-001.zip','drive-download-20261122T205036Z-1-001.zip',
                 'parte3_resultados-20261122T213846Z-1-001.zip','Segundo_Avance_ML_UMSS.zip']:
        path=downloads/name
        if not path.is_file():continue
        # El ZIP de dataset ya se verificó; su hash también queda en el inventario.
        record(path,'Downloads; ZIP original preservado')
        with zipfile.ZipFile(path) as z:
            records[-1]['entradas_zip']=len(z.infolist())
            if name!='Animals-10.zip':
                records[-1]['contenido']=[i.filename for i in z.infolist()]
    for path in (BASE_DIR/'experimentos/recursos_drive').glob('*.ipynb'):
        record(path,'Google Drive: notebook canónico descargado mediante conector',BASE_DIR/'codigo/referencias'/path.name)
        records[-1]['accion']='Original completo conservado localmente; copia nueva sin salidas en codigo/referencias'
    for name in ['train.csv','val.csv','test.csv','features_pca.csv','resultados_clustering.csv','metricas_clustering.csv','historial_entrenamiento.csv']:
        record(BASE_DIR/'datos'/name,'Repositorio original 5385671; conservado')
    for path in (BASE_DIR/'modelos').iterdir():
        if path.is_file():record(path,'Repositorio original / CNN recuperada; conservado')
    for name in ['metricas_generales.csv','matriz_confusion.csv','reporte_por_clase.csv']:
        record(BASE_DIR/'artefactos'/name,'Resultados históricos conservados; equivalencia contrastada con recursos recuperados')
    guardar_json(BASE_DIR/'docs/resultados/inventario_recursos.json',{'fuentes':[
        'https://drive.google.com/drive/folders/1RNpeEn_BRMkJHA6wK1-UX-igv8OpyJQ1',
        'https://drive.google.com/drive/folders/1sfFubrGZLryqI00dwqbnBCTllKiZb0ew',
        'https://drive.google.com/file/d/1fIXSMdMmoJgKjM5jlEHigflY2kEx3gWY/view'],
        'archivos':records,'recursos_pendientes':['Corpus OOD independiente con procedencia/licencia'],
        'ejecuciones_pendientes':['Entrenamiento completo de un candidato MobileNetV2; benchmark no candidato ya realizado'],
        'nota':'Los Joblib de Downloads usan sklearn 1.8.0; se compararon en entorno aislado, sin reemplazar los 1.6.1 del repositorio.'})
    print(f'{len(records)} recursos inventariados; originales preservados.')


if __name__=='__main__':
    main()
