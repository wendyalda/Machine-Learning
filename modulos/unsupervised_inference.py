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

class ExtractorSecuencial:
    """Ejecuta secuencialmente las capas de la CNN hasta llegar a la capa densa oculta de 256 neuronas."""
    def __init__(self, modelo_completo):
        self.capas = []
        for layer in modelo_completo.layers:
            self.capas.append(layer)
            if isinstance(layer, tf.keras.layers.Dense) and layer.units == 256:
                print(f"✅ Extractor CNN configurado secuencialmente hasta la capa: '{layer.name}' (256 neuronas).")
                break

    def predict(self, input_tensor):
        x = input_tensor
        for layer in self.capas:
            x = layer(x)
        return x.numpy() if hasattr(x, 'numpy') else np.array(x)

class UnsupervisedInference:
    def __init__(self, 
                 ruta_cnn=os.path.join(BASE_DIR, "modelos", "modelo_cnn_animales.keras"),
                 ruta_pca=os.path.join(BASE_DIR, "modelos", "pca_model.joblib"),
                 ruta_kmeans=os.path.join(BASE_DIR, "modelos", "kmeans_model.joblib"),
                 ruta_kmeans_codo=os.path.join(BASE_DIR, "modelos", "kmeans_codo_model.joblib")):
        
        self.ruta_cnn = ruta_cnn
        self.ruta_pca = ruta_pca
        self.ruta_kmeans = ruta_kmeans
        self.ruta_kmeans_codo = ruta_kmeans_codo
        
        self.extractor_cnn = None
        self.pca = None
        self.kmeans10 = None
        self.kmeans7 = None
        
        self.cargar_modelos()

    def cargar_modelos(self):
        # 1. Cargar sub-modelo extractor de CNN
        if os.path.exists(self.ruta_cnn):
            try:
                modelo_completo = tf.keras.models.load_model(self.ruta_cnn, compile=False)
                self.extractor_cnn = ExtractorSecuencial(modelo_completo)
            except Exception as e:
                print(f"❌ Error al cargar extractor CNN: {e}")
                self.extractor_cnn = None
        else:
            print(f"❌ No existe el archivo CNN en: {self.ruta_cnn}")

        # 2. Cargar modelo PCA
        if os.path.exists(self.ruta_pca):
            self.pca = joblib.load(self.ruta_pca)
            print("✅ Modelo PCA cargado exitosamente.")
        else:
            print(f"❌ No existe el archivo PCA en: {self.ruta_pca}")
            
        # 3. Cargar modelos K-Means
        if os.path.exists(self.ruta_kmeans):
            self.kmeans10 = joblib.load(self.ruta_kmeans)
            print("✅ Modelo K-Means (k=10) cargado exitosamente.")
        else:
            print(f"❌ No existe el archivo K-Means en: {self.ruta_kmeans}")
            
        if os.path.exists(self.ruta_kmeans_codo):
            self.kmeans7 = joblib.load(self.ruta_kmeans_codo)
            print("✅ Modelo K-Means Codo (k=7) cargado exitosamente.")

    def preprocesar_imagen(self, imagen_pil, target_size=(128, 128)):
        img = imagen_pil.convert('RGB')
        img = img.resize(target_size)
        img_array = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(img_array, axis=0)

    def procesar_e_inferir(self, imagen_pil):
        if self.extractor_cnn is None or self.pca is None or self.kmeans10 is None:
            return None

        input_tensor = self.preprocesar_imagen(imagen_pil)
        
        # 1. Extracción de 256 características de la CNN
        features_256 = self.extractor_cnn.predict(input_tensor)
        
        # 2. Reducción de dimensionalidad con PCA
        features_65_pca = self.pca.transform(features_256)
        
        # 3. SOLUCIÓN AL DTYPE MISMATCH: Ajustar precisión a float32 esperada por Cython
        if hasattr(self.kmeans10, 'cluster_centers_'):
            features_65_pca = features_65_pca.astype(self.kmeans10.cluster_centers_.dtype)
        else:
            features_65_pca = features_65_pca.astype(np.float32)
        
        # 4. Predicciones de clústeres
        pred_k10 = self.kmeans10.predict(features_65_pca)
        cluster_k10 = int(np.ravel(pred_k10)[0])
        
        distancias = self.kmeans10.transform(features_65_pca)[0]
        distancia_centroide = float(distancias[cluster_k10])
        
        cluster_k7 = None
        if self.kmeans7 is not None:
            pred_k7 = self.kmeans7.predict(features_65_pca)
            cluster_k7 = int(np.ravel(pred_k7)[0])

        return {
            "features_256": features_256,
            "features_pca": features_65_pca,
            "cluster_k10": cluster_k10,
            "cluster_k7": cluster_k7,
            "distancia_centroide": distancia_centroide,
            "distancias_todas": distancias
        }