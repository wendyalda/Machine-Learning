"""Prueba de entrenamiento y tiempos CPU; no produce un modelo candidato final."""
import argparse
from pathlib import Path
import platform
import resource
from time import perf_counter
import numpy as np
import keras
import tensorflow as tf
from modulos.config import CNN_PATH
from modulos.datos import cargar_particion, huella_filas
from modulos.lotes import dataset_etiquetado
from modulos.transferencia import crear_mobilenet, habilitar_fine_tuning, compilar, callbacks_entrenamiento
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pasos', type=int, default=12)
    p.add_argument('--batch-size', type=int, default=32)
    args = p.parse_args()
    keras.utils.set_random_seed(42)
    original_hash = sha256(CNN_PATH)
    train = cargar_particion('train', exigir_imagenes=True).sample((args.pasos+2)*args.batch_size, random_state=42)
    val = cargar_particion('val', exigir_imagenes=True).sample(64, random_state=42)
    out = nueva_ejecucion('benchmark_mobilenet_NO_candidato')
    start = perf_counter()
    model, backbone = crear_mobilenet(pesos='imagenet')
    setup = perf_counter() - start
    compilar(model, 0.001)
    batches = list(dataset_etiquetado(train, batch_size=args.batch_size))
    rows = []
    for mode in ['congelado','fine_tuning_20']:
        if mode == 'fine_tuning_20':
            habilitar_fine_tuning(model, backbone, 20)
            compilar(model, 0.00001)
        bn = [w.numpy().copy() for l in model.layers if isinstance(l, keras.layers.BatchNormalization) for w in l.non_trainable_weights]
        initial_head = model.get_layer('clasificador').kernel.numpy().copy()
        for index, (x,y) in enumerate(batches):
            start = perf_counter()
            values = model.train_on_batch(x,y)
            elapsed = perf_counter() - start
            if index >= 2:
                rows.append({'fase':mode, 'paso':index-2, 'batch_size':len(x), 'segundos':elapsed})
            if not np.isfinite(values).all():
                raise RuntimeError('Entrenamiento no finito.')
        current_bn = [w.numpy() for l in model.layers if isinstance(l, keras.layers.BatchNormalization) for w in l.non_trainable_weights]
        if not all(np.array_equal(a,b) for a,b in zip(bn,current_bn)):
            raise AssertionError('BatchNormalization cambió durante la prueba.')
        if np.array_equal(initial_head,model.get_layer('clasificador').kernel.numpy()):
            raise AssertionError('El optimizador no actualizó la cabeza clasificadora.')
        print(f'Prueba {mode} completada: pesos de cabeza actualizados y BN conservada.', flush=True)
    import pandas as pd
    times = pd.DataFrame(rows)
    times.to_csv(out / 'tiempos_pasos.csv',index=False)
    summaries = []
    for name, group in times.groupby('fase'):
        median = float(group.segundos.median())
        summaries.append({'fase':name,'pasos_medidos':len(group),'segundos_lote_mediana':median,
            'imagenes_por_segundo_mediana':args.batch_size/median,
            'estimacion_minutos_epoca_train_20943_sin_IO':20943/args.batch_size*median/60})
    # Prueba real del flujo fit/val/callbacks en una muestra pequeña; no selección final.
    augment = keras.Sequential([keras.layers.RandomFlip('horizontal',seed=42),keras.layers.RandomRotation(0.1,seed=43)])
    tiny_train = dataset_etiquetado(train.head(128), entrenamiento=True, augment=augment)
    tiny_val = dataset_etiquetado(val)
    model.fit(tiny_train, validation_data=tiny_val, epochs=1, shuffle=False, verbose=0, callbacks=callbacks_entrenamiento(out,'prueba_pipeline'))
    sample = batches[0][0]
    before = model(sample,training=False).numpy()
    path = out / 'mobilenet_benchmark_NO_candidato.keras'
    model.save(path)
    restored = keras.models.load_model(path,compile=False)
    max_error = float(np.abs(before-restored(sample,training=False).numpy()).max())
    if max_error > 1e-6 or sha256(CNN_PATH) != original_hash:
        raise AssertionError('Error de serialización o cambio de CNN original.')
    memory_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if platform.system()=='Darwin' else 1024)
    guardar_json(out / 'benchmark.json', {'uso':'Sólo validar pipeline/tiempos. No candidato entrenado para comparar accuracy.',
        'hardware':platform.processor(),'sistema':platform.platform(),'GPU_visibles':[str(d) for d in tf.config.get_visible_devices('GPU')],
        'n_train_muestra':len(train),'n_val_muestra':len(val),'filas_train':huella_filas(train),'filas_val':huella_filas(val),
        'batch_size':args.batch_size,'tiempos':summaries,'segundos_carga_ImageNet':setup,
        'max_error_recarga':max_error,'RAM_pico_MiB':memory_mb,'CNN_original_conservada':True,
        'pipeline_fit_callbacks_validado':True,'BN_conservada':True,
        'limitaciones_estimacion':'Tiempos de lotes calientes sin decodificación, validación ni guardado. No es duración observada de épocas completas.',
        'Colab':'No medido; repetir el mismo benchmark en la GPU asignada para comparar.'})
    print(out,flush=True)


if __name__ == '__main__':
    main()
