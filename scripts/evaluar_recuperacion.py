"""Comparación pareada de espacios/métricas con galería train y consultas val/test."""
import argparse
import numpy as np
import pandas as pd
from modulos.config import recurso_local
from modulos.representaciones import cargar_representacion
from modulos.similitud import BuscadorVisual
from modulos.datos import huella_filas
from scripts.comun import nueva_ejecucion, guardar_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranking-completo', action='store_true', help='Calcula mAP real del ranking completo, sin repetir Top-K')
    parser.add_argument('--tipo',choices=['cnn','mobilenet'],default='cnn')
    parser.add_argument('--split',choices=['val','test'],default='val')
    args = parser.parse_args()
    root = recurso_local('embeddings_'+args.tipo)
    if root is None:
        raise FileNotFoundError('Faltan embeddings regenerados y activados.')
    out = nueva_ejecucion('recuperacion_comparativa')
    all_rows, summaries = [], []
    for reduced in [False,True]:
        df,x,_,_ = cargar_representacion(root,reduced)
        train = df[df.conjunto=='train']
        queries = df[df.conjunto==args.split].sample(300,random_state=42)
        search = BuscadorVisual(x[train.index],train)
        for metric in ['cosine','euclidean']:
            for k in ([len(train)] if args.ranking_completo else [5,10,20]):
                print(f'Recuperación: {x.shape[1]}D / {metric} / k={k}',flush=True)
                space=f'PCA{x.shape[1]}' if reduced else f'Embedding{x.shape[1]}'
                rows = search.evaluar(x[queries.index],queries,k,metric).assign(espacio=space,metrica=metric,k=k)
                all_rows.append(rows)
                summaries.append({'espacio':space,'tipo':args.tipo,'particion':args.split,'metrica':metric,'k':k,'n':len(queries),
                    'precision_at_k':float(rows.precision_at_k.mean()),'recall_at_k':float(rows.recall_at_k.mean()),
                    'mAP_at_k_truncada':float(rows.ap_at_k.mean()),'alcance_AP':'completo' if args.ranking_completo else 'truncado',
                    'consulta_ms_media':float(rows.consulta_ms.mean()),
                    'filas_consultas':huella_filas(queries),'filas_galeria':huella_filas(train)})
                pd.DataFrame(summaries).to_csv(out/'resumen.csv',index=False)
    pd.concat(all_rows,ignore_index=True).to_csv(out/'consultas.csv',index=False)
    guardar_json(out/'protocolo.json',{'semilla':42,'consultas':f'300 {args.split} iguales en todas las condiciones','galeria':'20943 train',
        'auto_recuperacion':'Exclusión por identidad de ruta y, si existe, SHA256 de contenido',
        'AP':'Ranking completo (mAP)' if args.ranking_completo else 'Truncada; denominador total de relevantes en galería','sin_test':args.split!='test'})
    print(out,flush=True)


if __name__=='__main__':
    main()
