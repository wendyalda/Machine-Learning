"""Perturbaciones controladas y evaluación pareada, sin ajuste de la CNN."""
from io import BytesIO
from time import perf_counter
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from .metricas import evaluar_clasificacion, validar_probabilidades

NIVELES = {
    "Brillo": [0.5, 0.75, 1.0, 1.25, 1.5],
    "Contraste": [0.5, 0.75, 1.0, 1.25, 1.5],
    "Rotación": [-30, -15, 0, 15, 30],
    "Desenfoque": [0, 1, 2, 3, 5],
    "Ruido gaussiano": [0, 5, 10, 20, 40],
    "Compresión JPEG": [100, 80, 60, 40, 20],
    "Oclusión": [0, 0.05, 0.1, 0.2, 0.35],
    "Escala de grises": [0, 0.25, 0.5, 0.75, 1],
    "Resolución": [1, 0.75, 0.5, 0.25, 0.1],
}


def transformar(imagen, tipo, nivel, semilla=42):
    if tipo not in NIVELES or not np.isfinite(nivel):
        raise ValueError("Transformación o nivel inválido.")
    im = imagen.convert("RGB").copy()
    if tipo in {"Brillo", "Contraste", "Desenfoque", "Ruido gaussiano"} and nivel < 0:
        raise ValueError("El nivel debe ser no negativo.")
    if tipo == "Brillo":
        return ImageEnhance.Brightness(im).enhance(nivel)
    if tipo == "Contraste":
        return ImageEnhance.Contrast(im).enhance(nivel)
    if tipo == "Rotación":
        return im.rotate(nivel, resample=Image.Resampling.BICUBIC, fillcolor=(128, 128, 128))
    if tipo == "Desenfoque":
        return im.filter(ImageFilter.GaussianBlur(nivel))
    if tipo == "Ruido gaussiano":
        noise = np.random.default_rng(semilla).normal(0, nivel, (im.height, im.width, 3))
        return Image.fromarray(np.uint8(np.clip(np.asarray(im, dtype=float) + noise, 0, 255)))
    if tipo == "Compresión JPEG":
        if not 1 <= nivel <= 100:
            raise ValueError("La calidad JPEG debe estar entre 1 y 100.")
        stream = BytesIO()
        im.save(stream, format="JPEG", quality=int(nivel))
        stream.seek(0)
        with Image.open(stream) as compressed:
            return compressed.convert("RGB").copy()
    if tipo in {"Oclusión", "Escala de grises"} and not 0 <= nivel <= 1:
        raise ValueError("La proporción debe estar entre 0 y 1.")
    if tipo == "Oclusión":
        # Área solicitada, rectángulo centrado de la misma relación de aspecto.
        a = np.array(im)
        h, w = round(im.height * np.sqrt(nivel)), round(im.width * np.sqrt(nivel))
        top, left = (im.height - h) // 2, (im.width - w) // 2
        a[top:top+h, left:left+w] = 128
        return Image.fromarray(a)
    if tipo == "Escala de grises":
        return Image.blend(im, ImageOps.grayscale(im).convert("RGB"), nivel)
    if not 0 < nivel <= 1:
        raise ValueError("La escala de resolución debe estar en (0,1].")
    size = (max(1, round(im.width * nivel)), max(1, round(im.height * nivel)))
    return im.resize(size, Image.Resampling.BILINEAR).resize(im.size, Image.Resampling.BILINEAR)


def experimentar(imagenes, predecir, tipo, niveles=None, etiquetas=None, semilla=42, ids=None, particion="val"):
    """predecir(PIL) devuelve C probabilidades en [0,1]; no se entrena nada."""
    if not imagenes:
        raise ValueError("El experimento necesita imágenes.")
    if etiquetas is not None and len(etiquetas) != len(imagenes):
        raise ValueError("Cantidad de etiquetas incorrecta.")
    if particion not in {"train", "val", "test", "externo"}:
        raise ValueError("Partición inválida.")
    original = validar_probabilidades([predecir(im) for im in imagenes])
    base_cls = original.argmax(1)
    rows = []
    detail = []
    for nivel in (NIVELES[tipo] if niveles is None else niveles):
        probs, tiempos = [], []
        for i, im in enumerate(imagenes):
            # Perturbación y decodificación fuera del tiempo de inferencia.
            changed = transformar(im, tipo, nivel, semilla + i)
            start = perf_counter()
            probs.append(predecir(changed))
            tiempos.append(perf_counter() - start)
        p = validar_probabilidades(probs)
        drop = original[np.arange(len(p)), base_cls] - p[np.arange(len(p)), base_cls]
        row = {"transformacion": tipo, "nivel": nivel, "n": len(p), "semilla": semilla,
               "particion": particion, "tasa_cambio": float(np.mean(p.argmax(1) != base_cls)),
               "caida_confianza_clase_original": float(drop.mean()),
               "inferencia_ms_media": float(np.mean(tiempos) * 1000)}
        if etiquetas is not None:
            metrics = evaluar_clasificacion(etiquetas, p)
            row.update({"accuracy": metrics["Accuracy"], "f1_macro": metrics["F1_macro"]})
        rows.append(row)
        for i in range(len(p)):
            detail.append({"id": ids[i] if ids is not None else str(i), "nivel": nivel,
                           "original": int(base_cls[i]), "transformada": int(p[i].argmax()),
                           "caida_confianza": float(drop[i]), "inferencia_ms": tiempos[i] * 1000})
    return pd.DataFrame(rows), pd.DataFrame(detail)
