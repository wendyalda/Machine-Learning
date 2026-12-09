"""Cinco indicadores OOD; corpus revisado y umbrales fijados sólo con val-ID."""
import argparse
import numpy as np
import pandas as pd
from modulos.config import CNN_PATH, DATOS_DIR, recurso_local
from modulos.cnn_inference import CNNInferencia
from modulos.corpus_ood import validar_corpus_ood
from modulos.datos import cargar_particion, huella_filas
from modulos.evaluacion import analizar_rutas_interfaz
from modulos.ood_referencia import preparar_referencia, cinco_scores
from modulos.incertidumbre import calibrar, evaluar_ood
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--base',default=str(DATOS_DIR),help='Base de rutas relativas del manifiesto')
    parser.add_argument('--modelo',default=str(CNN_PATH))
    parser.add_argument('--tipo',choices=['cnn','mobilenet'],default='cnn')
    args=parser.parse_args()
    inventory=recurso_local('inventario_dataset')
    if inventory is None:raise FileNotFoundError('Primero verifique el dataset ID con preparar_dataset.')
    id_hashes=set(pd.read_csv(inventory/'inventario_imagenes.csv').sha256)
    corpus=validar_corpus_ood(pd.read_csv(args.manifest),args.base,id_hashes)
    model=CNNInferencia(args.modelo,args.tipo)
    ref,pca=preparar_referencia(args.tipo,args.modelo)
    val=cargar_particion('val',exigir_imagenes=True)
    v=cinco_scores(*analizar_rutas_interfaz(model,val.ruta_local),ref,pca)
    thresholds={name:calibrar(scores,name,huella_filas(val)) for name,scores in v.items()}
    test=cargar_particion('test',exigir_imagenes=True)
    t=cinco_scores(*analizar_rutas_interfaz(model,test.ruta_local),ref,pca)
    evaluation=corpus[corpus.particion=='evaluacion']
    o=cinco_scores(*analizar_rutas_interfaz(model,evaluation.ruta_local),ref,pca)
    metrics={}
    for group in ['animal_desconocido','objeto','combinado']:
        mask=np.ones(len(evaluation),dtype=bool) if group=='combinado' else evaluation.tipo.to_numpy()==group
        metrics[group]={name:evaluar_ood(t[name],scores[mask],thresholds[name].rechazo) for name,scores in o.items()}
    out=nueva_ejecucion('ood_'+args.tipo)
    guardar_json(out/'calibracion.json',{'indicadores':{k:c.to_dict() for k,c in thresholds.items()}})
    guardar_json(out/'evaluacion.json',{'metricas':metrics,'modelo_sha256':sha256(args.modelo),
        'manifest_sha256':sha256(args.manifest),'test_ID':huella_filas(test),
        'ood_evaluacion_sha256':evaluation.sha256.tolist(),'clase_positiva':'OOD=1',
        'protocolo':'Referencia train; umbrales cuantil95 val-ID; OOD-calibracion reservado, sin ajuste; test-ID y OOD-evaluacion independientes',
        'preprocesamiento':'Pillow RGB/EXIF y resize TensorFlow bilinear, igual a la interfaz',
        'advertencia':'AUPRC depende de la prevalencia OOD reportada; corpus piloto no cubre todo el mundo abierto'})
    print(out,flush=True)


if __name__=='__main__':main()
