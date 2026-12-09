"""Grad-CAM sobre logits (Selvaraju et al.), sin mutar el clasificador."""
import numpy as np
import tensorflow as tf
import keras
from PIL import Image
from matplotlib import colormaps
from .cnn_inference import vista_funcional


class GradCAM:
    def __init__(self, modelo, nombre_capa=None):
        if modelo is None:
            raise ValueError("El modelo no está cargado.")
        convs = [l for l in modelo.layers if isinstance(l, keras.layers.Conv2D)]
        if not convs:
            raise ValueError("No hay capas Conv2D accesibles en el modelo.")
        self.nombre_capa = nombre_capa or convs[-1].name
        if self.nombre_capa not in [l.name for l in convs]:
            raise ValueError("La capa seleccionada no es convolucional.")
        self.modelo = modelo
        self.final = modelo.layers[-1]
        if not isinstance(self.final, keras.layers.Dense):
            raise ValueError("Grad-CAM requiere una salida Dense para recuperar logits.")
        entrada, salida, outputs = vista_funcional(modelo)
        self.grad_model = keras.Model(entrada, [outputs[self.nombre_capa],
            outputs[self.final.name + ":entrada"], salida])

    def generar(self, imagen_batch, indice_clase=None):
        x = tf.convert_to_tensor(imagen_batch, dtype=tf.float32)
        if x.shape.rank != 4 or x.shape[0] != 1 or not bool(tf.reduce_all(tf.math.is_finite(x))):
            raise ValueError("Se necesita un único lote finito de forma (1,H,W,3).")
        if indice_clase is not None and (isinstance(indice_clase, bool) or not isinstance(indice_clase, (int, np.integer)) or not 0 <= indice_clase < self.final.units):
            raise ValueError("Índice de clase fuera de rango.")
        with tf.GradientTape() as tape:
            tape.watch(x)
            activaciones, features, probabilidades = self.grad_model(x, training=False)
            logits = tf.matmul(features, self.final.kernel)
            if self.final.use_bias:
                logits = logits + self.final.bias
            if indice_clase is None:
                indice_clase = int(tf.argmax(probabilidades[0]))
            score = logits[:, indice_clase]
        grads = tape.gradient(score, activaciones)
        if grads is None:
            raise RuntimeError("No existe gradiente para la capa elegida.")
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        heat = tf.nn.relu(tf.reduce_sum(activaciones * weights, axis=-1))[0]
        heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat)).numpy()
        return {"mapa": heat, "indice_clase": int(indice_clase),
                "probabilidades": probabilidades[0].numpy(), "logits": logits[0].numpy(),
                "capa": self.nombre_capa, "dimensiones": tuple(activaciones.shape[1:]),
                "sin_activaciones": not bool(np.any(heat > 0))}

    def visualizar(self, imagen_pil, mapa, alpha=0.45):
        if not 0 <= alpha <= 1:
            raise ValueError("La intensidad debe estar entre 0 y 1.")
        mapa = np.asarray(mapa)
        if mapa.ndim != 2 or not np.isfinite(mapa).all():
            raise ValueError("El mapa debe ser una matriz finita.")
        original = imagen_pil.convert("RGB").copy()
        original.thumbnail((768, 768))
        resized = Image.fromarray(np.uint8(np.clip(mapa, 0, 1) * 255)).resize(original.size, Image.Resampling.BILINEAR)
        normalized = np.asarray(resized, dtype=np.float32) / 255
        colors = np.uint8(colormaps["inferno"](normalized)[:, :, :3] * 255)
        strength = alpha * normalized[:, :, None]
        overlay = np.uint8(np.clip(np.asarray(original) * (1 - strength) + colors * strength, 0, 255))
        return Image.fromarray(colors), Image.fromarray(overlay)
