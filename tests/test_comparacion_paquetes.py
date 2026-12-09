import hashlib
import json
import zipfile
import numpy as np
import pandas as pd
import pytest
from modulos.comparacion import alinear_predicciones,cambios_pareados
from modulos.paquetes import verificar_paquete
from modulos.config import CLASES_ORIGEN,DATOS_DIR
from scripts.comun import sha256


def test_comparacion_reordena_por_identidad_y_rechaza_etiquetas():
    meta=pd.DataFrame({'ruta':['a','b'],'etiqueta':[0,1],'conjunto':'test'})
    p=np.array([[.8,.2],[.3,.7]])
    aligned,a,b=alinear_predicciones(meta,p,meta.iloc[::-1],p[::-1])
    np.testing.assert_array_equal(a,b)
    bad=meta.copy();bad.loc[0,'etiqueta']=1
    with pytest.raises(ValueError):alinear_predicciones(meta,p,bad,p)
    with pytest.raises(ValueError):alinear_predicciones(meta,p,meta.head(1),p[:1])
    changed=cambios_pareados([0,1],[[.8,.2],[.8,.2]],[[.8,.2],[.2,.8]])
    assert changed['corrige_CNN']==1 and changed['nuevos_errores_mobile']==0


def test_paquete_rechaza_hash_alterado_antes_de_cargar_modelo(tmp_path):
    content=b'fixture no es un modelo'
    manifest={'schema':1,'tipo':'animallens_mobilenet_resultados','clases_origen':CLASES_ORIGEN,
       'manifiestos_sha256':{s:sha256(DATOS_DIR/f'{s}.csv') for s in ['train','val','test']},
       'archivos':{'entrenamiento/modelo.keras':{'bytes':len(content),'sha256':'0'*64}}}
    path=tmp_path/'roto.zip'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('paquete.json',json.dumps(manifest));z.writestr('entrenamiento/modelo.keras',content)
    with pytest.raises(ValueError,match='Integridad'):verificar_paquete(path)
