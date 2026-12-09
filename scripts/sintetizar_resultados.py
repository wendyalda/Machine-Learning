"""Resume informes de etapa 2 sin repetir inferencia ni ajustar experimentos."""
import json
import numpy as np
import pandas as pd
from modulos.config import BASE_DIR,ARTEFACTOS_DIR
from scripts.comun import guardar_json,sha256


def main():
    source=BASE_DIR/'docs/resultados/etapa2';dest=BASE_DIR/'docs/resultados/etapa3';dest.mkdir(exist_ok=True,parents=True)
    classes=pd.read_csv(ARTEFACTOS_DIR/'reporte_por_clase.csv',index_col=0).iloc[:10].sort_values('f1-score')
    classes.to_csv(dest/'dificultad_clases_cnn.csv')
    matrix=pd.read_csv(ARTEFACTOS_DIR/'matriz_confusion.csv',index_col=0)
    confusion=matrix.to_numpy().copy();np.fill_diagonal(confusion,0)
    pairs=sorted([(int(confusion[i,j]),matrix.index[i],matrix.columns[j]) for i,j in np.ndindex(confusion.shape)],reverse=True)[:10]
    pd.DataFrame(pairs,columns=['n','real','predicha']).to_csv(dest/'confusiones_principales_cnn.csv',index=False)
    clusters=[];protos=[]
    for file in sorted(source.glob('*_features/clustering.csv')):
        protocol=json.loads((file.parent/'protocolo.json').read_text())
        protos.append(protocol)
        clusters.append(pd.read_csv(file).assign(espacio=protocol['espacio_ajuste']))
    assert len({p['train_filas_sha256'] for p in protos})==1
    cluster=pd.concat(clusters,ignore_index=True)
    cluster.to_csv(dest/'clustering_cnn.csv',index=False)
    train=cluster[cluster.particion=='train']
    fullcoverage=train[train.cobertura==1]
    robust_file=next(source.glob('*_robustez_nueve/robustez.csv'));robust=pd.read_csv(robust_file)
    robust.to_csv(dest/'robustez_cnn.csv',index=False)
    worst=robust.loc[robust.groupby('transformacion').accuracy.idxmin()]
    worst.to_csv(dest/'peor_nivel_por_transformacion_cnn.csv',index=False)
    retrieval=pd.concat([pd.read_csv(p) for p in sorted(source.glob('*_recuperacion_comparativa/resumen.csv'))],ignore_index=True)
    retrieval.to_csv(dest/'recuperacion_cnn.csv',index=False)
    # No seleccionar ni reoptimizar nada con estas síntesis.
    report={'etapa':'síntesis de evidencia existente, sin nuevas ejecuciones de modelos',
        'mejor_ARI_cobertura_completa':fullcoverage.loc[fullcoverage.ARI.idxmax()].to_dict(),
        'mejor_silhouette_cobertura_completa':fullcoverage.loc[fullcoverage.silhouette.idxmax()].to_dict(),
        'clases_menor_F1':classes.head(4).reset_index().rename(columns={'index':'clase'}).to_dict(orient='records'),
        'robustez_peor_condicion':robust.loc[robust.accuracy.idxmin()].to_dict(),
        'muestra_robustez':'100 val seed42; baseline accuracy 0.73, macroF1 0.684376; no comparar como test completo',
        'reduccion':'PCA65 conserva 95% varianza train y abarata búsquedas; UMAP sólo visualización sin ranking cuantitativo validado',
        'interpretacion_clustering':'Ward PCA65 mayor ARI entre cobertura completa; KMeans7 PCA65 mayor silhouette. DBSCAN/HDBSCAN evalúan sólo asignados y descartan ruido; no hay ganador universal.',
        'pendientes':['Corpus OOD independiente: sin AUROC/AUPRC reales','Generalización a otros datasets/cámaras','Repeticiones de entrenamiento con varias semillas','Duplicados aproximados o mismo sujeto entre splits','Evaluación semántica humana de relevancia/GradCAM'],
        'fuentes':{str(p.relative_to(BASE_DIR)):sha256(p) for p in source.rglob('*') if p.is_file()}}
    guardar_json(dest/'sintesis_etapa2.json',report)
    print(dest/'sintesis_etapa2.json')


if __name__=='__main__':main()
