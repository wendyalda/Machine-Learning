"""Lectura progresiva de fotografías con el preprocesamiento de los notebooks."""
import numpy as np
import tensorflow as tf
import keras

PREPROCESAMIENTO = "TensorFlow decode_jpeg RGB; resize bilinear 128x128 sin antialias; float32 /255 (CNN) o MobileNetV2 [-1,1]"


def dataset_archivos(rutas, tipo="cnn", batch_size=32, tamano=128, hilos=4):
    if (batch_size is not None and batch_size < 1) or tipo not in {"cnn", "mobilenet"}:
        raise ValueError("Lote o tipo de modelo inválido.")
    paths = np.asarray(list(map(str, rutas)), dtype=str)
    ds = tf.data.Dataset.from_tensor_slices(paths)

    def cargar(path):
        image = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, (tamano, tamano), method="bilinear", antialias=False)
        return keras.applications.mobilenet_v2.preprocess_input(image) if tipo == "mobilenet" else image / 255.0

    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = hilos
    options.threading.max_intra_op_parallelism = 1
    ds = ds.with_options(options).map(cargar, num_parallel_calls=hilos, deterministic=True)
    return (ds.batch(batch_size) if batch_size is not None else ds).prefetch(1)


def dataset_etiquetado(df, tipo="mobilenet", batch_size=32, entrenamiento=False, augment=None):
    images = dataset_archivos(df.ruta_local, tipo, batch_size=None)
    labels = tf.data.Dataset.from_tensor_slices(df.etiqueta.to_numpy(np.int32))
    ds = tf.data.Dataset.zip((images, labels))
    if entrenamiento:
        ds = ds.shuffle(1000, seed=42)
    ds = ds.batch(batch_size)
    if augment is not None and entrenamiento:
        ds = ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=2, deterministic=True)
    return ds.prefetch(1)
