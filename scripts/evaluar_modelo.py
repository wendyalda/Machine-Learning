import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from modulos.cnn_inference import CNNInferencia
from modulos.config import CNN_PATH
from modulos.lotes import dataset_archivos
from modulos.datos import cargar_particion, verificar_particiones, abrir_imagen, huella_filas
from modulos.metricas import evaluar_clasificacion, reporte_clasificacion
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def main():
    p = argparse.ArgumentParser(description="Evaluación real sin entrenar ni seleccionar con test")
    p.add_argument("--modelo", default=str(CNN_PATH))
    p.add_argument("--tipo", choices=["cnn", "mobilenet"], default="cnn")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--output")
    args = p.parse_args()
    if args.tipo=='mobilenet' and args.split=='test':
        root=Path(args.modelo).parent
        selection=json.loads((root/'seleccion_modelo.json').read_text())
        state=json.loads((root/'entrenamiento.json').read_text())
        if state.get('estado')!='completo' or selection.get('test_consultado') is not False or selection.get('modelo_sha256')!=sha256(args.modelo):
            raise ValueError('Debe finalizar la selección con val antes de evaluar MobileNetV2 en test.')
    verificar_particiones()
    df = cargar_particion(args.split, exigir_imagenes=True)
    predictor = CNNInferencia(args.modelo, args.tipo)
    if predictor.modelo is None:
        raise FileNotFoundError(predictor.error)
    # Clasificación por lotes; la latencia se mide aparte en entradas unitarias.
    import tensorflow as tf
    network=predictor.modelo
    inference=tf.function(lambda batch: network(batch,training=False),reduce_retracing=True)
    from modulos.metricas import validar_probabilidades
    blocks=[]
    start=perf_counter()
    for batch in dataset_archivos(df.ruta_local,args.tipo,args.batch_size):
        blocks.append(validar_probabilidades(inference(batch).numpy()))
    probs=np.concatenate(blocks)
    seconds=perf_counter()-start
    tensors=[predictor.preprocesar_archivo(r) for r in df.ruta_local.head(100)]
    for x in tensors[:5]:inference(x).numpy()
    tiempos=[]
    for x in tensors:
        begin=perf_counter();inference(x).numpy();tiempos.append(perf_counter()-begin)
    out = nueva_ejecucion("evaluacion_" + args.tipo,args.output)
    import keras
    result = {**evaluar_clasificacion(df.etiqueta, probs), "tipo": args.tipo, "particion": args.split,
              "n": len(df), "preprocesamiento": "TensorFlow decode RGB, resize bilinear; CNN /255 o MobileNetV2 [-1,1]",
              "modelo_sha256": sha256(args.modelo), "filas_sha256": huella_filas(df),
              "parametros": predictor.modelo.count_params(), "bytes_modelo": Path(args.modelo).stat().st_size,
              "inferencia_ms_media": float(np.mean(tiempos) * 1000), "n_latencia":len(tiempos),
              "protocolo_latencia":"tf.function, batch1, tensor preparado, cinco warmups; primeras cien identidades de la partición",
              "batch_evaluacion":args.batch_size,"segundos_clasificacion_con_IO":seconds, "inferencia_ms_mediana": float(np.median(tiempos) * 1000)}
    result['Loss']=float(keras.losses.categorical_crossentropy(keras.utils.to_categorical(df.etiqueta,10),probs).numpy().mean())
    guardar_json(out / "metricas.json", result)
    report, matrix = reporte_clasificacion(df.etiqueta, probs)
    report.to_csv(out / "reporte_por_clase.csv")
    matrix.to_csv(out / "matriz_confusion.csv")
    np.savez_compressed(out / "predicciones.npz", probabilidades=probs, etiquetas=df.etiqueta.to_numpy(), rutas=df.ruta.to_numpy(dtype=str))
    print(out)


if __name__ == "__main__":
    main()
