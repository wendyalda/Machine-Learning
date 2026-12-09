"""Compara candidatos ya fijados, reutilizando las probabilidades regeneradas."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from modulos.config import CNN_PATH, recurso_local, guardar_recurso_local, CLASES
from modulos.cnn_inference import CNNInferencia
from modulos.datos import huella_filas,cargar_particion
from modulos.comparacion import alinear_predicciones,cambios_pareados
from modulos.metricas import evaluar_clasificacion,reporte_clasificacion
from scripts.comun import nueva_ejecucion,guardar_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modelo-mobile',required=True);p.add_argument('--embeddings-mobile',required=True)
    args=p.parse_args()
    cnn_root=recurso_local('embeddings_cnn');mobile_root=Path(args.embeddings_mobile)
    selection=json.loads((Path(args.modelo_mobile).parent/'seleccion_modelo.json').read_text())
    state=json.loads((Path(args.modelo_mobile).parent/'entrenamiento.json').read_text())
    if state['estado']!='completo' or selection['test_consultado'] or selection['modelo_sha256']!=sha256(args.modelo_mobile):
        raise ValueError('La selección por validación debe finalizar antes de comparar en test.')
    if cnn_root is None:raise FileNotFoundError('Faltan predicciones de la CNN.')
    roots={'cnn':cnn_root,'mobilenet':mobile_root};paths={'cnn':CNN_PATH,'mobilenet':Path(args.modelo_mobile)}
    data={}
    for name,root in roots.items():
        provenance=json.loads((root/'procedencia.json').read_text())
        if provenance['modelo_sha256']!=sha256(paths[name]):raise ValueError('Modelo incompatible con su extracción.')
        metadata=pd.read_csv(root/'metadata.csv');m=metadata.conjunto=='test'
        data[name]=(metadata.loc[m],np.load(root/'probabilidades.npy',mmap_mode='r')[m])
    meta,a,b=alinear_predicciones(*data['cnn'],*data['mobilenet'])
    out=nueva_ejecucion('comparacion_final_modelos')
    frames=[];latencies=[]
    test=cargar_particion('test',exigir_imagenes=True).set_index('ruta').loc[meta.ruta]
    for name,probs in [('cnn',a),('mobilenet',b)]:
        model=CNNInferencia(paths[name],name)
        if model.modelo is None:raise FileNotFoundError(model.error)
        network=model.modelo
        inf=tf.function(lambda x:network(x,training=False),reduce_retracing=True)
        tensors=[model.preprocesar_archivo(r) for r in test.ruta_local.head(100)]
        for tensor in tensors[:5]:inf(tensor).numpy()
        times=[]
        for tensor in tensors:
            start=perf_counter();inf(tensor).numpy();times.append((perf_counter()-start)*1000)
        metric=evaluar_clasificacion(meta.etiqueta,probs)
        metric['Loss']=float(keras.losses.categorical_crossentropy(keras.utils.to_categorical(meta.etiqueta,10),probs).numpy().mean())
        record={**metric,'tipo':name,'particion':'test','n':len(meta),'filas_sha256':huella_filas(meta),
            'modelo_sha256':sha256(paths[name]),'parametros':model.modelo.count_params(),
            'bytes_modelo':paths[name].stat().st_size,
            'bytes_tensores_pesos':sum(w.numpy().nbytes for w in model.modelo.weights),
            'inferencia_ms_media':float(np.mean(times)),
            'inferencia_ms_mediana':float(np.median(times)),'n_latencia':len(times),
            'protocolo_latencia':'tf.function batch1, tensor preparado, cinco warmups; mismas primeras cien identidades test'}
        folder=out/name;folder.mkdir();guardar_json(folder/'metricas.json',record)
        report,matrix=reporte_clasificacion(meta.etiqueta,probs)
        report.to_csv(folder/'reporte_por_clase.csv');matrix.to_csv(folder/'matriz_confusion.csv')
        frames.append(record);latencies.append(pd.DataFrame({'modelo':name,'ruta':meta.ruta.head(100).to_numpy(),'ms':times}))
    pd.DataFrame(frames).to_csv(out/'comparacion.csv',index=False)
    pd.concat(latencies).to_csv(out/'latencias.csv',index=False)
    preds=meta.copy().assign(cnn_pred=a.argmax(1),mobile_pred=b.argmax(1),cnn_maxp=a.max(1),mobile_maxp=b.max(1))
    preds.to_csv(out/'predicciones_test.csv',index=False)
    guardar_json(out/'comparacion_pareada.json',cambios_pareados(meta.etiqueta,a,b))
    guardar_recurso_local('comparacion_modelos',out)
    print(out,flush=True)


if __name__=='__main__':main()
