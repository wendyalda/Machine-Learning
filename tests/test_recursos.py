import json
import stat
import zipfile
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from modulos.recursos import extraer_zip_seguro, inspeccionar_zip, hashes_archivo
from modulos.lotes import dataset_archivos, dataset_etiquetado
from modulos.datos import cargar_particion, resolver_imagen
from modulos.similitud import BuscadorVisual


@pytest.mark.parametrize('name',['../escape.txt','/absoluto.txt',r'C:\escape.txt'])
def test_zip_rechaza_rutas_maliciosas_sin_extraer(tmp_path,name):
    path=tmp_path/'prueba.zip'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('valido/a.txt','primero')
        z.writestr(name,'malicioso')
    with pytest.raises(ValueError):
        extraer_zip_seguro(path,tmp_path/'destino')
    assert not (tmp_path/'destino').exists()


def test_zip_seguro_no_sobrescribe_y_rechaza_symlink(tmp_path):
    path=tmp_path/'prueba.zip'
    with zipfile.ZipFile(path,'w') as z:z.writestr('raw-img/cane/a.txt','recurso')
    report=extraer_zip_seguro(path,tmp_path/'datos')
    assert report['crc']=='correcto'
    target=tmp_path/'datos/raw-img/cane/a.txt'
    assert target.read_text()=='recurso'
    with pytest.raises(FileExistsError):extraer_zip_seguro(path,tmp_path/'datos')
    assert hashes_archivo(target)['bytes']==7
    with zipfile.ZipFile(tmp_path/'link.zip','w') as z:
        info=zipfile.ZipInfo('link');info.create_system=3;info.external_attr=(stat.S_IFLNK|0o777)<<16
        z.writestr(info,'/etc/passwd')
    with pytest.raises(ValueError):inspeccionar_zip(tmp_path/'link.zip')


def test_lotes_mantienen_orden_y_preprocesamiento(tmp_path):
    paths=[]
    for i,value in enumerate([20,80,180]):
        path=tmp_path/f'{i}.png';Image.new('RGB',(17,21),(value,value,value)).save(path);paths.append(path)
    batches=list(dataset_archivos(paths,batch_size=2))
    values=np.concatenate([x.numpy() for x in batches])
    assert [len(x) for x in batches]==[2,1]
    np.testing.assert_allclose(values.mean(axis=(1,2,3)),np.array([20,80,180])/255,atol=1e-6)
    data=pd.DataFrame({'ruta_local':paths,'etiqueta':[2,1,0]})
    labeled=list(dataset_etiquetado(data,tipo='cnn',batch_size=2))
    np.testing.assert_array_equal(np.concatenate([y for _,y in labeled]),[2,1,0])


def test_exclusion_de_consulta_renombrada_por_contenido():
    meta=pd.DataFrame({'ruta':['original.jpg','b.jpg','c.jpg'],'etiqueta':[0,0,1],'conjunto':'train','sha256_imagen':['hash-a','hash-b','hash-c']})
    engine=BuscadorVisual([[1,0],[0.9,0.1],[0,1]],meta)
    result,_=engine.buscar([1,0],2,excluir_sha256='hash-a')
    assert result.ruta.tolist()==['b.jpg','c.jpg']
    query=pd.DataFrame({'ruta':['renombrada.jpg'],'etiqueta':[0],'conjunto':'val','sha256_imagen':['hash-a']})
    scores=engine.evaluar([[1,0]],query,k=1).iloc[0]
    assert scores.precision_at_k==1 and scores.recall_at_k==1


def test_dataset_real_y_representacion_regenerada_si_disponibles():
    from modulos.config import recurso_local
    from modulos.representaciones import cargar_representacion
    root=recurso_local('embeddings_cnn')
    if root is None:
        pytest.skip('Extracción completa opcional ausente')
    compatibility=json.loads((root/'compatibilidad_historica.json').read_text())
    assert compatibility['PCA_allclose']
    assert all(m['coincidencia']==1 for m in compatibility['clustering'].values())
    df,x,_,_=cargar_representacion(root,False)
    assert x.shape==(26179,256) and df.sha256_imagen.notna().all()
    sample=cargar_particion('val').iloc[0]
    assert resolver_imagen(sample.ruta).is_file()
