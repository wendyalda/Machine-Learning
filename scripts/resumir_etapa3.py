"""Consolida evidencia real ya ejecutada; no entrena ni selecciona modelos."""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from modulos.config import BASE_DIR,MOBILE_PATH,recurso_local
from scripts.comun import guardar_json,sha256


def tabla(df):
    def fmt(v):
        if isinstance(v,(float,np.floating)):return '—' if pd.isna(v) else f'{v:.6f}'
        return str(v)
    lines=['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']
    lines+=['| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def main():
    dest=BASE_DIR/'docs/resultados/etapa3'
    keys=['comparacion_modelos','evaluacion_mobilenet','embeddings_mobilenet',
          'clustering_mobilenet_pca','clustering_mobilenet_original','robustez_mobilenet',
          'recuperacion_mobilenet_top','recuperacion_mobilenet_map','recuperacion_cnn_top_test','recuperacion_cnn_map_test','robustez_cnn_test','calibracion_interfaz_cnn','calibracion_interfaz_mobilenet']
    roots={k:recurso_local(k) for k in keys}
    if any(v is None for v in roots.values()):raise FileNotFoundError('Faltan ejecuciones reales para consolidar la comparación.')
    roots['entrenamiento_mobilenet']=MOBILE_PATH.parent
    selected=json.loads((MOBILE_PATH.parent/'seleccion_modelo.json').read_text())
    if selected['modelo_sha256']!=sha256(MOBILE_PATH):raise ValueError('Modelo distinto de la selección.')
    excluded={'metadata.csv','features_pca.csv','predicciones_test.csv','latencias.csv','muestra_train.csv',
              'consultas_val.csv','recuperacion.csv','asignaciones_train.csv','consultas.csv','detalle.csv'}
    for key,folder in roots.items():
        target=dest/key;target.mkdir(exist_ok=True)
        for path in folder.iterdir():
            if path.is_file() and path.suffix in {'.csv','.json'} and path.name not in excluded:
                shutil.copy2(path,target/path.name)
        if key=='comparacion_modelos':
            for kind in ['cnn','mobilenet']:
                (target/kind).mkdir(exist_ok=True)
                for path in (folder/kind).iterdir():shutil.copy2(path,target/kind/path.name)
    paths=roots['comparacion_modelos'];comparison=pd.read_csv(paths/'comparacion.csv')
    reports={k:pd.read_csv(paths/k/'reporte_por_clase.csv',index_col=0).iloc[:10] for k in ['cnn','mobilenet']}
    perclass=reports['cnn'][['f1-score']].rename(columns={'f1-score':'F1_CNN'}).join(reports['mobilenet'][['precision','recall','f1-score','support']].rename(columns={'f1-score':'F1_Mobile'}))
    perclass['delta_F1']=perclass.F1_Mobile-perclass.F1_CNN;perclass.to_csv(dest/'comparacion_por_clase.csv')
    cnn_protocol=json.loads((roots['robustez_cnn_test']/'protocolo.json').read_text())
    mobile_protocol=json.loads((roots['robustez_mobilenet']/'protocolo.json').read_text())
    assert cnn_protocol['filas_sha256']==mobile_protocol['filas_sha256']
    cnn_rob=pd.read_csv(roots['robustez_cnn_test']/'robustez.csv');mob_rob=pd.read_csv(roots['robustez_mobilenet']/'robustez.csv')
    robust=cnn_rob.merge(mob_rob,on=['transformacion','nivel','n','semilla','particion'],suffixes=('_cnn','_mobile'),validate='one_to_one')
    robust['delta_accuracy']=robust.accuracy_mobile-robust.accuracy_cnn;robust.to_csv(dest/'robustez_comparada.csv',index=False)
    clusters=[]
    for key in ['clustering_mobilenet_pca','clustering_mobilenet_original']:
        folder=roots[key];protocol=json.loads((folder/'protocolo.json').read_text())
        assert protocol['train_filas_sha256']=='d53c2949bbb551b92db8ed2c0d182ba0d6861c52aba32a67be1f223f77e84194'
        clusters.append(pd.read_csv(folder/'clustering.csv').assign(espacio=protocol['espacio_ajuste']))
    cluster=pd.concat(clusters,ignore_index=True);cluster.to_csv(dest/'clustering_mobile.csv',index=False)
    retrieve=pd.concat([pd.read_csv(roots[k]/'resumen.csv') for k in ['recuperacion_mobilenet_top','recuperacion_mobilenet_map']],ignore_index=True)
    cnn_retrieve=pd.concat([pd.read_csv(roots[k]/'resumen.csv') for k in ['recuperacion_cnn_top_test','recuperacion_cnn_map_test']],ignore_index=True)
    assert retrieve.filas_consultas.nunique()==1 and retrieve.filas_consultas.iloc[0]==cnn_retrieve.filas_consultas.iloc[0]
    cnn_retrieve.to_csv(dest/'recuperacion_cnn_test.csv',index=False)
    retrieve.to_csv(dest/'recuperacion_mobile.csv',index=False)
    # Bootstrap por consulta, mismas identidades; cuatro condiciones predefinidas.
    bootstrap=[]
    for key,baseline,k,measure in [('recuperacion_mobilenet_top','recuperacion_cnn_top_test',10,'precision_at_k'),
                                ('recuperacion_mobilenet_map','recuperacion_cnn_map_test',20943,'ap_at_k')]:
        a=pd.read_csv(roots[baseline]/'consultas.csv');b=pd.read_csv(roots[key]/'consultas.csv')
        for metric in ['cosine','euclidean']:
            left=a[(a.espacio=='Embedding256')&(a.metrica==metric)&(a.k==k)]
            right=b[(b.espacio=='Embedding256')&(b.metrica==metric)&(b.k==k)]
            identity='ruta' if 'ruta' in left else 'consulta'
            pair=left.merge(right,on=identity,suffixes=('_cnn','_mobile'),validate='one_to_one')
            if len(pair)!=300:raise ValueError('Consultas no equivalentes para bootstrap.')
            delta=(pair[measure+'_mobile']-pair[measure+'_cnn']).to_numpy()
            rng=np.random.default_rng(42);means=delta[rng.integers(0,len(delta),(5000,len(delta)))].mean(1)
            bootstrap.append({'metrica':metric,'k':k,'medida':measure,'diferencia_mobile_menos_cnn':float(delta.mean()),
                              'IC95_bootstrap':np.quantile(means,[.025,.975]).tolist(),'n':len(pair)})
    guardar_json(dest/'bootstrap_recuperacion_modelos.json',{'semilla':42,'remuestreos':5000,'exploratorio_sin_correccion_multiple':True,'comparaciones':bootstrap})
    epoch_states=[json.loads(p.read_text()) for p in MOBILE_PATH.parent.glob('estado_*.json')]
    train_seconds=sum(d['segundos_acumulados'] for d in epoch_states)
    summary={'ejecuciones':{k:str(v.relative_to(BASE_DIR)) for k,v in roots.items()},'seleccion':selected,
             'segundos_fit_acumulados':train_seconds,'epocas':{p.stem:len(pd.read_csv(p)) for p in MOBILE_PATH.parent.glob('historial_*.csv')},
             'comparacion':comparison.to_dict(orient='records'),'colab_ejecutado':False,'OOD_estadistico_evaluado':False}
    guardar_json(dest/'resumen_etapa3.json',summary)
    document='# Comparación real CNN y MobileNetV2\n\n'
    document+='Mismas 2.618 identidades test originales. Selección MobileNetV2 cerrada por val_loss antes de test; CNN conservada.\n\n'
    document+=tabla(comparison[['tipo','Accuracy','Precision_macro','Recall_macro','F1_macro','Precision_ponderada','F1_ponderado','Loss','parametros','bytes_modelo','bytes_tensores_pesos','inferencia_ms_mediana']])
    document+='\n\nLos tamaños .keras incluyen el estado serializado del entrenamiento; los bytes de tensores de pesos permiten distinguir ese coste. Latencia en el mismo proceso CPU, tensor preparado, cinco warmups, cien fotos iguales; no incluye IO y no es benchmark GPU.\n\n'
    document+='## Por clase\n\n'+tabla(perclass.reset_index().rename(columns={'index':'clase'}))+'\n\n'
    document+='Matrices completas, historiales, selección, tiempos y parámetros bajo `resultados/etapa3/`. Diferencias pareadas en `comparacion_modelos/comparacion_pareada.json`. Una corrida por modelo; no se atribuye causalmente la mejora a arquitectura aislada de ImageNet.\n\n'
    document+=f'Entrenamiento CPU observado: {train_seconds/60:.2f} minutos de fit, incluida validación/callbacks. Fases: {summary["epocas"]}. No se midió Colab; el notebook autónomo usa este pipeline y permite ejecutarlo allí.\n\n'
    document+='## Robustez de evaluación final\n\nMismas cien test y 45 condiciones predefinidas, preprocesamiento UI. Tabla completa en `resultados/etapa3/robustez_comparada.csv`; selección cerrada antes de esta evaluación, sin reajuste posterior.\n\n'
    severe=robust[robust.apply(lambda r:(r.transformacion,r.nivel) in [('Brillo',.5),('Contraste',1.5),('Rotación',-15),('Desenfoque',5),('Ruido gaussiano',40),('Compresión JPEG',20),('Oclusión',.35),('Escala de grises',1),('Resolución',.1)],axis=1)]
    document+=tabla(severe[['transformacion','nivel','accuracy_cnn','accuracy_mobile','f1_macro_cnn','f1_macro_mobile','tasa_cambio_cnn','tasa_cambio_mobile']])+'\n\n'
    document+='## Recuperación final y agrupamiento de desarrollo\n\nMismas 300 test contra 20.943 train; relevancia por clase. mAP completa separada de AP@10 truncada. Los tiempos de recuperación de corridas distintas son descriptivos y no establecen una aceleración controlada.\n\n'
    both=pd.concat([cnn_retrieve.assign(modelo='cnn'),retrieve.assign(modelo='mobilenet')],ignore_index=True)
    document+=tabla(both[(both.k==10)|(both.k==20943)][['modelo','espacio','metrica','k','precision_at_k','recall_at_k','mAP_at_k_truncada']])+'\n\n'
    document+='Comparaciones bootstrap pareadas de embeddings 256D en `bootstrap_recuperacion_modelos.json`: exploratorias sin corrección múltiple.\n\n'
    document+='Agrupamiento ajustado sin etiquetas en idénticas 5.000 train históricas de Ward; etiquetas sólo para evaluación. PCA propio conserva 95% de varianza train. Métricas geométricas entre espacios se interpretan con cuidado; se guarda también PCA65 histórico común para las asignaciones de ambos modelos. Eps fijo no es óptimo universal.\n\n'
    document+=tabla(cluster[cluster.particion=='train'][['espacio','algoritmo','parametros','grupos','cobertura','silhouette','ARI','NMI','pureza']])+'\n\n'
    document+='Ruido excluido de métricas, con cobertura explícita. Ward/HDBSCAN son transductivos; no se les atribuye predict. Grad-CAM y desacuerdos están en los casos ilustrativos de la guía de defensa; no hay métrica de localización sin máscaras. Detección OOD sigue pendiente del corpus de `PROTOCOLO_OOD.md`.\n'
    (BASE_DIR/'docs/COMPARACION_MODELOS.md').write_text(document,encoding='utf-8')
    print(dest/'resumen_etapa3.json',flush=True)


if __name__=='__main__':main()
