"""Adaptador compatible con la aplicación original; todos los ajustes son previos."""
import os
import joblib
import numpy as np
import tensorflow as tf
from PIL import Image

# Ruta base absoluta al directorio del proyecto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NOMBRES_CLASES = [
    "Perro (cane)", "Caballo (cavallo)", "Elefante (elefante)", 
    "Mariposa (farfalla)", "Gallina (gallina)", "Gato (gatto)", 
    "Vaca (mucca)", "Oveja (pecora)", "Araña (ragno)", "Ardilla (scoiattolo)"
]

def buscar_archivo_modelo(nombres_posibles):
    """Busca dinámicamente un archivo válido en 'modelos/' probando variaciones de nombres y extensiones."""
    carpeta_modelos = os.path.join(BASE_DIR, "modelos")
    for nombre in nombres_posibles:
        # Probar nombre exacto
        ruta = os.path.join(carpeta_modelos, nombre)
        if os.path.isfile(ruta):
            return ruta
        # Probar agregando .joblib
        ruta_joblib = os.path.join(carpeta_modelos, f"{nombre}.joblib")
        if os.path.isfile(ruta_joblib):
            return ruta_joblib
    return None

class ExtractorSecuencial:
    """Ejecuta secuencialmente las capas de la CNN hasta llegar a la capa de características (256 neuronas)."""
    def __init__(self, modelo_completo):
        self.capas = []
        capa_encontrada = False
        for layer in modelo_completo.layers:
            self.capas.append(layer)
            if isinstance(layer, tf.keras.layers.Dense) and layer.units == 256:
                print(f"✅ Extractor CNN configurado hasta la capa de 256 neuronas: '{layer.name}'.")
                capa_encontrada = True
                break
        
        if not capa_encontrada and len(modelo_completo.layers) > 1:
            self.capas = modelo_completo.layers[:-1]
            print(f"✅ Extractor CNN configurado usando las primeras {len(self.capas)} capas del modelo.")

    def predict(self, input_tensor):
        x = input_tensor
        for layer in self.capas:
            x = layer(x)
        return x.numpy() if hasattr(x, 'numpy') else np.array(x)

class UnsupervisedInference:
    def __init__(self):
        self.ruta_cnn = buscar_archivo_modelo(["modelo_cnn_animales.keras", "mobilenetv2_animales.keras"])
        self.ruta_pca = buscar_archivo_modelo(["pca_model.joblib", "pca_model"])
        self.ruta_kmeans = buscar_archivo_modelo(["kmeans_model.joblib", "kmeans_model"])
        self.ruta_kmeans_codo = buscar_archivo_modelo(["kmeans_codo_model.joblib", "kmeans_codo.joblib", "kmeans_codo"])
        
        self.extractor_cnn = None
        self.pca = None
        self.kmeans10 = None
        self.kmeans7 = None
        
        self.cargar_modelos()

    def cargar_modelos(self):
        # 1. Cargar sub-modelo extractor de CNN
        if self.ruta_cnn and os.path.isfile(self.ruta_cnn):
            try:
                modelo_completo = tf.keras.models.load_model(self.ruta_cnn, compile=False)
                self.extractor_cnn = ExtractorSecuencial(modelo_completo)
            except Exception as e:
                print(f"❌ Error al cargar extractor CNN ({type(e).__name__}): {e}")
                self.extractor_cnn = None
        else:
            print("❌ No se encontró el archivo de modelo CNN en la carpeta 'modelos/'.")

        # 2. Cargar modelo PCA
        if self.ruta_pca and os.path.isfile(self.ruta_pca):
            try:
                self.pca = joblib.load(self.ruta_pca)
                print(f"✅ Modelo PCA cargado desde: {os.path.basename(self.ruta_pca)}")
            except Exception as e:
                print(f"❌ Error al cargar PCA ({type(e).__name__}): {e}")
        else:
            print(f"❌ No se encontró el archivo PCA en 'modelos/'. Buscado en: {self.ruta_pca}")
            
        # 3. Cargar modelo K-Means k=10
        if self.ruta_kmeans and os.path.isfile(self.ruta_kmeans):
            try:
                self.kmeans10 = joblib.load(self.ruta_kmeans)
                print(f"✅ Modelo K-Means (k=10) cargado desde: {os.path.basename(self.ruta_kmeans)}")
            except Exception as e:
                print(f"❌ Error al cargar K-Means ({type(e).__name__}): {e}")
        else:
            print(f"❌ No se encontró el archivo K-Means en 'modelos/'. Buscado en: {self.ruta_kmeans}")
            
        # 4. Cargar modelo K-Means Codo (k=7)
        if self.ruta_kmeans_codo and os.path.isfile(self.ruta_kmeans_codo):
            try:
                self.kmeans7 = joblib.load(self.ruta_kmeans_codo)
                print(f"✅ Modelo K-Means Codo cargado desde: {os.path.basename(self.ruta_kmeans_codo)}")
            except Exception as e:
                print(f"⚠️ Aviso al cargar K-Means Codo ({type(e).__name__}): {e}")

    def preprocesar_imagen(self, imagen_pil, target_size=(128, 128)):
        img = imagen_pil.convert('RGB')
        img = img.resize(target_size)
        img_array = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(img_array, axis=0)

    def procesar_e_inferir(self, imagen_pil):
        if self.extractor_cnn is None or self.pca is None or self.kmeans10 is None:
            return None

        input_tensor = self.preprocesar_imagen(imagen_pil)
        
        # 1. Extracción de características
        features_cnn = self.extractor_cnn.predict(input_tensor)
        
        # 2. Reducción con PCA
        features_pca = self.pca.transform(features_cnn)
        
        # 3. Ajuste de tipo de dato numérico float32 para scikit-learn/Cython
        if hasattr(self.kmeans10, 'cluster_centers_'):
            features_pca = features_pca.astype(self.kmeans10.cluster_centers_.dtype)
        else:
            features_pca = features_pca.astype(np.float32)
        
        # 4. Predicción de clústeres
        pred_k10 = self.kmeans10.predict(features_pca)
        cluster_k10 = int(np.ravel(pred_k10))
        
        distancias = self.kmeans10.transform(features_pca)
        distancia_centroide = float(distancias[0, cluster_k10] if len(distancias.shape) > 1 else distancias[cluster_k10])
        
        cluster_k7 = None
        if self.kmeans7 is not None:
            pred_k7 = self.kmeans7.predict(features_pca)
            cluster_k7 = int(np.ravel(pred_k7))

        return {
            "features_256": features_cnn,
            "features_pca": features_pca,
            "cluster_k10": cluster_k10,
            "cluster_k7": cluster_k7,
            "distancia_centroide": distancia_centroide,
            "distancias_todas": distancias
        }