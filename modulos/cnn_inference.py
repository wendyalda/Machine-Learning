"""Inferencia compartida: sin entrenamiento, sin cambiar pesos ni activaciones."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import numpy as np
import tensorflow as tf
import keras
from PIL import Image
from .config import CNN_PATH, NOMBRES_CLASES
from .metricas import validar_probabilidades


@keras.utils.register_keras_serializable()
def dummy_loss(y_true, y_pred):
    return keras.losses.categorical_crossentropy(y_true, y_pred)


def vista_funcional(modelo):
    # Los Sequential recuperados de Keras 3 pueden no tener model.input.
    if isinstance(modelo, keras.Sequential):
        entrada = keras.Input(shape=modelo.input_shape[1:])
        x = entrada
        outputs = {}
        for capa in modelo.layers:
            outputs[capa.name + ":entrada"] = x
            x = capa(x, training=False)
            outputs[capa.name] = x
        return entrada, x, outputs
    outputs = {}
    for capa in modelo.layers:
        if isinstance(capa, keras.layers.InputLayer):
            continue
        outputs[capa.name + ":entrada"] = capa.input
        outputs[capa.name] = capa.output
    return modelo.inputs[0] if len(modelo.inputs) == 1 else modelo.inputs, modelo.output, outputs


class CNNInferencia:
    def __init__(self, ruta_modelo=CNN_PATH, tipo="cnn", modelo=None):
        if tipo not in {"cnn", "mobilenet"}:
            raise ValueError("Tipo de modelo desconocido.")
        self.ruta_modelo = str(ruta_modelo)
        self.tipo = tipo
        self.modelo = modelo
        self.error = None
        self._extractor = None
        self._logits = None
        if modelo is None:
            self.cargar_modelo()

    def cargar_modelo(self):
        try:
            if not os.path.isfile(self.ruta_modelo):
                raise FileNotFoundError(f"Modelo no disponible: {self.ruta_modelo}")
            self.modelo = keras.models.load_model(self.ruta_modelo, compile=False)
            if self.modelo.output_shape[-1] != 10:
                raise ValueError("El modelo no tiene diez categorías.")
        except (OSError, ValueError, TypeError) as e:
            self.error = str(e)
            self.modelo = None

    def preprocesar_imagen(self, imagen_pil, target_size=None):
        if not isinstance(imagen_pil, Image.Image):
            raise ValueError("Se necesita una imagen PIL válida.")
        size = target_size or ((int(self.modelo.input_shape[2]), int(self.modelo.input_shape[1])) if self.modelo is not None else (128, 128))
        x = tf.image.resize(np.asarray(imagen_pil.convert("RGB"), dtype=np.float32),
                            (size[1], size[0]), method="bilinear").numpy()[None]
        return keras.applications.mobilenet_v2.preprocess_input(x) if self.tipo == "mobilenet" else x / 255.0

    def preprocesar_archivo(self, ruta):
        """Reproduce lectura RGB y resize bilineal de los notebooks históricos."""
        size = tuple(int(v) for v in self.modelo.input_shape[1:3]) if self.modelo is not None else (128, 128)
        x = tf.image.decode_image(tf.io.read_file(str(ruta)), channels=3, expand_animations=False)
        x = tf.image.resize(x, size, method="bilinear").numpy()[None]
        return keras.applications.mobilenet_v2.preprocess_input(x) if self.tipo == "mobilenet" else x / 255.0

    def probabilidades_batch(self, batch):
        if self.modelo is None:
            raise RuntimeError(self.error or "El modelo no está cargado.")
        return validar_probabilidades(self.modelo(batch, training=False).numpy())

    def probabilidades(self, imagen_pil):
        if self.modelo is None:
            raise RuntimeError(self.error or "El modelo no está cargado.")
        return self.probabilidades_batch(self.preprocesar_imagen(imagen_pil))[0]

    def predecir(self, imagen_pil):
        if self.modelo is None:
            return None
        p = self.probabilidades(imagen_pil)
        i = int(p.argmax())
        return {"clase": NOMBRES_CLASES[i], "indice": i, "confianza": float(p[i] * 100),
                "probabilidades": {name: float(v * 100) for name, v in zip(NOMBRES_CLASES, p)}}

    def extraer(self, imagen_pil):
        return self.extraer_batch(self.preprocesar_imagen(imagen_pil))

    def extraer_batch(self, batch):
        if self.modelo is None:
            raise RuntimeError(self.error or "El modelo no está cargado.")
        if self._extractor is None:
            entrada, _, salidas = vista_funcional(self.modelo)
            name = "embedding" if self.tipo == "mobilenet" else next(l.name for l in self.modelo.layers if isinstance(l, keras.layers.Dense) and l.units == 256)
            self._extractor = keras.Model(entrada, salidas[name])
        return self._extractor(batch, training=False).numpy()

    def modelo_analisis(self):
        """Un único recorrido CNN produce embedding y probabilidades sin entrenar."""
        if self.modelo is None:
            raise RuntimeError(self.error or "El modelo no está cargado.")
        entrada, salida, salidas = vista_funcional(self.modelo)
        name = "embedding" if self.tipo == "mobilenet" else "dense_2"
        return keras.Model(entrada, [salidas[name], salida])

    def logits(self, imagen_pil):
        if self.modelo is None:
            raise RuntimeError(self.error or "El modelo no está cargado.")
        if self._logits is None:
            entrada, _, salidas = vista_funcional(self.modelo)
            self._logits = keras.Model(entrada, salidas[self.modelo.layers[-1].name + ":entrada"])
        features = self._logits(self.preprocesar_imagen(imagen_pil), training=False)
        final = self.modelo.layers[-1]
        result = tf.matmul(features, final.kernel)
        if final.use_bias:
            result = result + final.bias
        return result.numpy()[0]
