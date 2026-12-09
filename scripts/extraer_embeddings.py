"""Extrae representaciones por lotes, conserva identidades y verifica compatibilidad."""
import argparse
from pathlib import Path
from time import perf_counter
import shutil
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.decomposition import PCA
from modulos.cnn_inference import CNNInferencia
from modulos.config import CNN_PATH, MODELOS_DIR, BASE_DIR, guardar_recurso_local
from modulos.datos import verificar_particiones, cargar_particion, cargar_features, columnas_pca, huella_filas
from modulos.lotes import dataset_archivos, PREPROCESAMIENTO
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def comprobar_compatibilidad(raw, rows, pca):
    historical = cargar_features().set_index('ruta').loc[rows.ruta]
    z = pca.transform(raw)
    old = historical[columnas_pca(historical)].to_numpy()
    diff = np.asarray(z, dtype=np.float64) - old
    result = {'n': len(rows), 'atol': 1e-4, 'rtol': 1e-4,
              'max_error_absoluto_PCA': float(np.abs(diff).max()),
              'rmse_PCA': float(np.sqrt(np.mean(diff ** 2))),
              'PCA_allclose': bool(np.allclose(z, old, atol=1e-4, rtol=1e-4)),
              'pca_n_samples': int(pca.n_samples_),
              'max_error_media_train': float(np.abs(raw[rows.conjunto.to_numpy() == 'train'].mean(0) - pca.mean_).max()),
              'clustering': {}}
    for file, col in [('kmeans_model.joblib', 'cluster_kmeans_10'), ('kmeans_codo_model.joblib', 'cluster_kmeans_codo')]:
        model = joblib.load(MODELOS_DIR / file)
        labels = model.predict(z.astype(model.cluster_centers_.dtype))
        expected = historical[col].to_numpy()
        mismatches = labels != expected
        result['clustering'][file] = {'coincidencia': float((~mismatches).mean()),
            'diferencias': int(mismatches.sum()),
            'por_particion': {s: float((labels[rows.conjunto == s] == expected[rows.conjunto == s]).mean()) for s in ['train', 'val', 'test']}}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modelo', default=str(CNN_PATH))
    p.add_argument('--tipo', choices=['cnn', 'mobilenet'], default='cnn')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--pca-original', action='store_true', help='Reutiliza PCA histórico; no lo vuelve a ajustar')
    p.add_argument('--output')
    p.add_argument('--activar', action='store_true', help='Registra la extracción terminada para la interfaz local')
    args = p.parse_args()
    verificar_particiones()
    frames = {s: cargar_particion(s, exigir_imagenes=True) for s in ('train', 'val', 'test')}
    rows = pd.concat([df.assign(conjunto=s) for s, df in frames.items()], ignore_index=True)
    metadata = rows[['ruta', 'etiqueta', 'conjunto']]
    model = CNNInferencia(args.modelo, args.tipo)
    analysis = model.modelo_analisis()
    forward = tf.function(lambda batch: analysis(batch, training=False), reduce_retracing=True)
    out = nueva_ejecucion('embeddings_' + args.tipo, args.output)
    metadata.to_csv(out / 'metadata.csv', index=False)
    n = len(rows)
    vectors = np.lib.format.open_memmap(out / 'features.npy', mode='w+', dtype=np.float32, shape=(n, 256))
    probabilities = np.lib.format.open_memmap(out / 'probabilidades.npy', mode='w+', dtype=np.float32, shape=(n, 10))
    start = perf_counter()
    offset = 0
    for batch in dataset_archivos(rows.ruta_local, args.tipo, args.batch_size):
        embeddings, probs = forward(batch)
        count = int(embeddings.shape[0])
        vectors[offset:offset+count] = embeddings.numpy()
        probabilities[offset:offset+count] = probs.numpy()
        offset += count
        if offset % (args.batch_size * 30) == 0 or offset == n:
            vectors.flush(); probabilities.flush()
            guardar_json(out / 'avance.json', {'estado': 'extrayendo', 'filas': offset, 'total': n})
            print(f'Embeddings {offset}/{n}; {perf_counter()-start:.1f} s', flush=True)
    elapsed = perf_counter() - start
    if offset != n or not np.isfinite(vectors).all():
        raise ValueError('Extracción incompleta o no finita; no se activa.')
    if args.pca_original:
        if args.tipo != 'cnn':
            raise ValueError('El PCA original sólo corresponde a la CNN original.')
        pca = joblib.load(MODELOS_DIR / 'pca_model.joblib')
        shutil.copy2(MODELOS_DIR / 'pca_model.joblib', out / 'pca_nuevo.joblib')
    else:
        pca = PCA(n_components=0.95, svd_solver='full').fit(vectors[rows.conjunto.to_numpy() == 'train'])
        joblib.dump(pca, out / 'pca_nuevo.joblib')
    reduced = pca.transform(vectors)
    table = metadata.join(pd.DataFrame(reduced, columns=[f'PC{i+1}' for i in range(reduced.shape[1])]))
    table.to_csv(out / 'features_pca.csv', index=False)
    # Mantener compatibilidad con las herramientas de la primera etapa.
    np.savez_compressed(out / 'embeddings.npz', features=vectors)
    provenance = {'tipo': args.tipo, 'modelo_sha256': sha256(args.modelo),
        'preprocesamiento': PREPROCESAMIENTO, 'capa': 'dense_2' if args.tipo == 'cnn' else 'embedding',
        'pca_fit': 'train', 'pca_origen': 'histórico conservado' if args.pca_original else 'ajuste nuevo train',
        'pca_sha256': sha256(out / 'pca_nuevo.joblib'), 'dimensiones': int(reduced.shape[1]),
        'filas': huella_filas(metadata), 'shape': list(vectors.shape), 'batch_size': args.batch_size,
        'segundos_extraccion': elapsed, 'imagenes_por_segundo': n / elapsed,
        'varianza': float(pca.explained_variance_ratio_.sum()),
        'features_sha256': sha256(out / 'features.npy'), 'metadata_sha256': sha256(out / 'metadata.csv')}
    guardar_json(out / 'procedencia.json', provenance)
    if args.tipo == 'cnn':
        compatibility = comprobar_compatibilidad(vectors, metadata, joblib.load(MODELOS_DIR / 'pca_model.joblib'))
        guardar_json(out / 'compatibilidad_historica.json', compatibility)
        if args.activar and not compatibility['PCA_allclose']:
            raise ValueError(f'PCA no compatible; investigar antes de activar. Consulte {out}')
    guardar_json(out / 'avance.json', {'estado': 'completo', 'filas': offset, 'total': n})
    if args.activar:
        guardar_recurso_local('embeddings_' + args.tipo, out)
    print(out, flush=True)


if __name__ == '__main__':
    main()
