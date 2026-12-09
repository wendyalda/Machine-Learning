"""Adaptador compatible con la aplicación original; todos los ajustes son previos."""
from pathlib import Path
import joblib
import numpy as np
from .config import BASE_DIR, CNN_PATH, MODELOS_DIR, NOMBRES_CLASES
from .cnn_inference import CNNInferencia


class ExtractorSecuencial:
    def __init__(self, modelo_completo):
        import keras
        self.capas = []
        for layer in modelo_completo.layers:
            self.capas.append(layer)
            if isinstance(layer, keras.layers.Dense) and layer.units == 256:
                break
        else:
            raise ValueError("No se encontró el embedding de 256 dimensiones.")

    def predict(self, input_tensor):
        x = input_tensor
        for layer in self.capas:
            x = layer(x, training=False)
        return np.asarray(x)


class UnsupervisedInference:
    def __init__(self, ruta_cnn=CNN_PATH, ruta_pca=MODELOS_DIR / "pca_model.joblib",
                 ruta_kmeans=MODELOS_DIR / "kmeans_model.joblib",
                 ruta_kmeans_codo=MODELOS_DIR / "kmeans_codo_model.joblib", predictor=None):
        self.ruta_cnn = ruta_cnn
        self.ruta_pca, self.ruta_kmeans, self.ruta_kmeans_codo = ruta_pca, ruta_kmeans, ruta_kmeans_codo
        self.predictor = predictor or CNNInferencia(ruta_cnn)
        self.extractor_cnn = ExtractorSecuencial(self.predictor.modelo) if self.predictor.modelo is not None else None
        self.errores = {}
        self.pca = self._cargar(ruta_pca)
        self.kmeans10 = self._cargar(ruta_kmeans)
        self.kmeans7 = self._cargar(ruta_kmeans_codo)

    def _cargar(self, ruta):
        if not Path(ruta).is_file():
            self.errores[str(ruta)] = "Archivo ausente"
            return None
        try:
            return joblib.load(ruta)
        except Exception as e:
            self.errores[str(ruta)] = str(e)
            return None

    def preprocesar_imagen(self, imagen_pil, target_size=(128, 128)):
        return self.predictor.preprocesar_imagen(imagen_pil, target_size)

    def procesar_e_inferir(self, imagen_pil):
        if self.extractor_cnn is None or self.pca is None or self.kmeans10 is None:
            return None
        features = self.predictor.extraer(imagen_pil)
        z = self.pca.transform(features)
        x10 = z.astype(self.kmeans10.cluster_centers_.dtype)
        k10 = int(self.kmeans10.predict(x10)[0])
        distances = self.kmeans10.transform(x10)[0]
        k7 = int(self.kmeans7.predict(z.astype(self.kmeans7.cluster_centers_.dtype))[0]) if self.kmeans7 is not None else None
        return {"features_256": features, "features_pca": z, "cluster_k10": k10,
                "cluster_k7": k7, "distancia_centroide": float(distances[k10]), "distancias_todas": distances}
