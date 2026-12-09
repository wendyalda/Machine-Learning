"""Comprueba contratos científicos sobre evidencia guardada; no reajusta modelos."""
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from modulos.config import BASE_DIR,CNN_PATH,MOBILE_PATH,recurso_local
from modulos.datos import verificar_particiones,huella_filas,cargar_features
from modulos.representaciones import cargar_representacion,verificar_modelo_representacion
from scripts.comun import guardar_json,sha256


def main():
    checks={};splits=verificar_particiones()
    checks['particiones_originales']={s:{'n':len(df),'filas_sha256':huella_filas(df)} for s,df in splits.items()}
    original=json.loads((BASE_DIR/'docs/INVENTARIO_ORIGINAL.json').read_text())
    protected=[r for r in original['archivos'] if r['ruta'].startswith(('modelos/','datos/','artefactos/','codigo/'))]
    names=[r['ruta'] for r in protected]
    hashes=subprocess.check_output(['git','hash-object','--stdin-paths'],input='\n'.join(names)+'\n',text=True,cwd=BASE_DIR).splitlines()
    differences=[r['ruta'] for r,digest in zip(protected,hashes) if r['git_blob']!=digest]
    if differences:raise ValueError(f'Artefactos originales modificados: {differences}')
    if sha256(CNN_PATH)!='c3cc07a8ecb46d6b1e14ce8be412ac659bcc2f5a19599286595924883e7bca96':
        raise ValueError('La CNN difiere del modelo original recuperado y verificado en la etapa2.')
    checks['originales_conservados']={'n':len(protected),'diferencias':differences,'cnn_sha256':sha256(CNN_PATH)}
    historical=cargar_features();ward=historical[historical.muestra_jerarquico]
    if len(ward)!=5000 or not ward.conjunto.eq('train').all():raise ValueError('Muestra Ward diferente del contrato histórico.')
    checks['Ward']={'n':len(ward),'solo_train':True,'filas_sha256':huella_filas(ward)}
    inventory=recurso_local('inventario_dataset')
    if inventory is None:raise FileNotFoundError('Falta auditoría previa del dataset.')
    audit=json.loads((inventory/'dataset.json').read_text())
    if any(audit[k] for k in ['faltantes','etiquetas_incorrectas','corruptas','archivos_sin_referencia','grupos_duplicados_entre_particiones']):
        raise ValueError('Incidencias en el informe del dataset.')
    checks['dataset_previamente_verificado']={'n':audit['imagenes_fisicas'],'informe_sha256':sha256(inventory/'dataset.json'),
        'alcance':'Auditoría exhaustiva de etapa2 reutilizada; no se ha vuelto a decodificar cada fotografía. Duplicados aproximados pendientes.'}
    checks['representaciones']={}
    for kind,path in [('cnn',CNN_PATH),('mobilenet',MOBILE_PATH)]:
        root=recurso_local('embeddings_'+kind)
        if root is None or not path.is_file():continue
        verify=json.loads((root/'procedencia.json').read_text())
        verificar_modelo_representacion(root,path)
        if sha256(root/'features.npy')!=verify['features_sha256'] or sha256(root/'metadata.csv')!=verify['metadata_sha256']:
            raise ValueError('Representación alterada después de la extracción.')
        df,x,_,_=cargar_representacion(root,False)
        if x.shape!=(26179,256) or not np.isfinite(x).all():raise ValueError('Embedding fuera de contrato.')
        checks['representaciones'][kind]={'filas':len(df),'dimensiones':256,'pca_fit':verify['pca_fit'],'modelo_sha256':verify['modelo_sha256']}
    paired=recurso_local('comparacion_modelos')
    if paired:
        data=pd.read_csv(paired/'comparacion.csv')
        if data.n.nunique()!=1 or data.filas_sha256.nunique()!=1 or not data.particion.eq('test').all():raise ValueError('Comparación sobre cohortes distintas.')
        selection=json.loads((MOBILE_PATH.parent/'seleccion_modelo.json').read_text())
        if selection['test_consultado'] or selection['modelo_sha256']!=sha256(MOBILE_PATH):raise ValueError('Selección final inválida.')
        checks['comparacion']={'n':int(data.n.iloc[0]),'filas_sha256':data.filas_sha256.iloc[0],'seleccion_solo_val':True}
    calibrations={}
    for kind,path in [('cnn',CNN_PATH),('mobilenet',MOBILE_PATH)]:
        root=recurso_local('calibracion_interfaz_'+kind)
        if root:
            data=json.loads((root/'calibracion.json').read_text())
            if data['modelo_sha256']!=sha256(path) or data['test_consultado'] or data['OOD_evaluado']:
                raise ValueError('Calibración de interfaz inválida.')
            calibrations[kind]={'n':data['n'],'indicadores':list(data['indicadores']),'preprocesamiento':data['preprocesamiento']}
    checks['calibracion_interfaz']=calibrations
    checks['limites']=['OOD no validado: faltan 240 fotografías externas revisadas; demostración separada',
        'Ruido excluido de métricas de agrupamiento; comparar cobertura y subconjuntos asignados',
        'ARI/NMI/pureza posteriores al ajuste, nunca objetivos de entrenamiento',
        'Robustez/recuperación val de etapa2 son exploratorias; comparación test de etapa3 usa condiciones fijadas, sin garantía fuera del corpus',
        'ImageNet puede contener categorías relacionadas: transferencia con datos externos, sin afirmar entrenamiento desde cero',
        'Falta estudiar sujetos/duplicados aproximados, varias semillas y evaluación humana de GradCAM/relevancia']
    checks['rama']=subprocess.check_output(['git','branch','--show-current'],text=True).strip()
    target=BASE_DIR/'docs/resultados/etapa3/auditoria_cientifica.json';guardar_json(target,checks);print(target)


if __name__=='__main__':main()
