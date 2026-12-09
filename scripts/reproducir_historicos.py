"""Reproduce la línea base con embeddings regenerados y el protocolo recuperado."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import joblib
import keras
from sklearn import config_context
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits
from modulos.config import DATOS_DIR, MODELOS_DIR, ARTEFACTOS_DIR, CNN_PATH, recurso_local
from modulos.datos import cargar_features, columnas_pca, huella_filas
from modulos.metricas import evaluar_clasificacion, metricas_historicas, reporte_clasificacion
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--embeddings', type=Path, default=recurso_local('embeddings_cnn'))
    args = p.parse_args()
    if args.embeddings is None:
        raise FileNotFoundError('Primero regenere y active los embeddings de la CNN.')
    root = args.embeddings
    meta = pd.read_csv(root / 'metadata.csv')
    probs = np.load(root / 'probabilidades.npy', mmap_mode='r')
    regenerated = pd.read_csv(root / 'features_pca.csv')
    original = cargar_features().set_index('ruta').loc[meta.ruta].reset_index()
    if not np.array_equal(original.etiqueta, meta.etiqueta):
        raise ValueError('Las etiquetas regeneradas no coinciden con las históricas.')
    out = nueva_ejecucion('reproduccion_historica')
    mask = meta.conjunto.to_numpy() == 'test'
    result = evaluar_clasificacion(meta.loc[mask, 'etiqueta'], probs[mask])
    y = meta.loc[mask, 'etiqueta'].to_numpy()
    loss_np = result['Loss']
    # Misma categorical crossentropy (epsilon Keras) que la evaluación histórica.
    result['Loss'] = float(np.mean(keras.losses.categorical_crossentropy(keras.utils.to_categorical(y, 10), probs[mask]).numpy()))
    historical_metrics = metricas_historicas()
    guardar_json(out / 'metricas.json', {**result, 'tipo': 'cnn', 'origen': 'reproducción histórica desde fotos',
        'particion': 'test', 'n': int(mask.sum()), 'modelo_sha256': sha256(CNN_PATH),
        'filas_sha256': huella_filas(meta.loc[mask]), 'Loss_numpy_sin_clip_Keras': loss_np})
    report, matrix = reporte_clasificacion(y, probs[mask])
    report.to_csv(out / 'reporte_por_clase.csv')
    matrix.to_csv(out / 'matriz_confusion.csv')
    old_matrix = pd.read_csv(ARTEFACTOS_DIR / 'matriz_confusion.csv', index_col=0)
    deltas = {name: float(result[name] - value) for name, value in historical_metrics.items() if name in result}
    guardar_json(out / 'comparacion_supervisada.json', {'diferencias_metricas': deltas,
        'matriz_confusion_identica': bool(np.array_equal(matrix.to_numpy(), old_matrix.to_numpy())),
        'max_diferencia_celdas': int(np.abs(matrix.to_numpy()-old_matrix.to_numpy()).max())})
    cols = columnas_pca(regenerated)
    x = regenerated[cols].to_numpy(np.float64)
    models = {name: joblib.load(MODELOS_DIR / file) for name, file in [('K-Means k=10', 'kmeans_model.joblib'), ('K-Means k=7 (codo)', 'kmeans_codo_model.joblib')]}
    labels = {name: model.predict(x.astype(model.cluster_centers_.dtype)) for name, model in models.items()}
    subsets = {'todo': np.ones(len(meta), dtype=bool), **{s: meta.conjunto.to_numpy() == s for s in ['train', 'val', 'test']}}
    records = []
    start = perf_counter()
    with threadpool_limits(limits=4), config_context(working_memory=128):
        tasks = [(name, subset, selector, labs[selector]) for name, labs in labels.items() for subset, selector in subsets.items()]
        ward_mask = original.muestra_jerarquico.to_numpy(dtype=bool)
        if not (meta.loc[ward_mask, 'conjunto'] == 'train').all():
            raise ValueError('La muestra Ward recuperada no pertenece sólo a entrenamiento.')
        tasks += [(name, 'muestra_ward', ward_mask, labs[ward_mask]) for name, labs in labels.items()]
        tasks += [('Jerárquico (Ward) k=10', 'muestra_ward', ward_mask, original.loc[ward_mask, 'cluster_jerarquico'].to_numpy(dtype=int))]
        for name, subset, selector, labs in tasks:
            features, yy = x[selector], meta.loc[selector, 'etiqueta'].to_numpy()
            print(f'Métricas históricas: {name} / {subset} / n={len(features)}', flush=True)
            records.append({'modelo': name, 'subconjunto': subset, 'n': len(features), 'k': len(np.unique(labs)),
                'silhouette': float(silhouette_score(features, labs, sample_size=10000 if len(features)>10000 else None, random_state=42)),
                'davies_bouldin': float(davies_bouldin_score(features, labs)), 'ARI': float(adjusted_rand_score(yy, labs)),
                'NMI': float(normalized_mutual_info_score(yy, labs))})
    table = pd.DataFrame(records)
    table.to_csv(out / 'metricas_clustering.csv', index=False)
    old = pd.read_csv(DATOS_DIR / 'metricas_clustering.csv')
    compared = table.merge(old, on=['modelo','subconjunto','n','k'], suffixes=('_reproducido','_historico'), validate='one_to_one')
    for name in ['silhouette','davies_bouldin','ARI','NMI']:
        compared['delta_'+name] = compared[name+'_reproducido'] - compared[name+'_historico']
    compared.to_csv(out / 'comparacion_clustering.csv', index=False)
    guardar_json(out / 'protocolo.json', {'semilla':42, 'espacio':'PCA65 regenerado desde fotos con CNN y PCA originales',
        'silhouette_sample_max':10000, 'dtype':'float64 como notebook 03', 'n_registros':len(table),
        'Ward_train_n':int(ward_mask.sum()), 'segundos_metricas_clustering':perf_counter()-start,
        'max_diferencias':{name:float(compared['delta_'+name].abs().max()) for name in ['silhouette','davies_bouldin','ARI','NMI']}})
    print(out, flush=True)


if __name__ == '__main__':
    main()
