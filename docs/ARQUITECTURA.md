# Arquitectura

## Componentes

```mermaid
flowchart LR
  I[Imagen RGB] --> P[Preprocesamiento específico]
  P --> C[CNN histórica o MobileNetV2 opcional]
  C --> S[Softmax y logits]
  C --> E[Embedding 256]
  C --> G[Grad-CAM]
  E --> PCA[PCA ajustado en train]
  PCA --> K[K-Means / Ward / DBSCAN / HDBSCAN]
  PCA --> V[PCA o UMAP de visualización]
  E --> R[Recuperación en galería train]
  PCA --> R
  S --> U[Indicadores de incertidumbre]
  PCA --> U
  I --> T[Perturbaciones controladas]
  T --> P
  G --> D[Diagnóstico cuantificable]
  K --> D
  R --> D
  U --> D
```

`app.py` crea la navegación y una carga de imagen compartida. Las páginas de
`app_pages/` contienen sólo presentación y coordinación. Los módulos científicos
no importan Streamlit. `modulos/interfaz.py` centraliza las cachés de modelos y
datos, la visualización de probabilidades, mapas y vecinos.

## Responsabilidades de los módulos

| Archivo | Responsabilidad |
|---|---|
| `config.py` | Raíz del proyecto, clases, rutas y remapeo Linux/Windows/Colab |
| `datos.py` | Imágenes válidas, manifiestos disjuntos y alineación por ruta/etiqueta |
| `cnn_inference.py` | Carga sin compilar, preprocesamiento, Softmax, logits, embeddings |
| `unsupervised_inference.py` | Adaptador de la API original CNN→PCA→K-Means |
| `gradcam.py` | Logits, gradientes, normalización y superposición |
| `robustez.py` | Nueve perturbaciones y métricas pareadas |
| `transferencia.py` | MobileNetV2, congelamiento, fine-tuning y callbacks |
| `agrupamiento.py` | Ajustes en train, métricas, composición, PCA/UMAP |
| `representaciones.py` | Contrato de identidades y procedencia de extracciones |
| `similitud.py` | Galería train, ranking, exclusión de identidad y evaluación |
| `incertidumbre.py` | Scores, calibración ID y evaluación OOD independiente |
| `ood_referencia.py` | Referencia geométrica PCA65 reutilizable |
| `diagnostico.py` | Reglas descriptivas, sin API externa ni texto simulado |
| `metricas.py` | Métricas supervisadas y lectura de históricos |
| `lotes.py` | Lectura TensorFlow progresiva, orden determinista y datasets etiquetados reutilizables |
| `recursos.py` | Hashes y validación/extracción exclusiva de ZIP |
| `entrenamiento.py` | Checkpoints atómicos, estado de callbacks y reanudación por fases |
| `evaluacion.py` | Embeddings/probabilidades/logits conjuntos con decoder de interfaz |
| `corpus_ood.py` | Procedencia, revisión, grupos disjuntos y hashes del corpus externo |
| `comparacion.py` | Alineación de predicciones por identidad y transiciones de acierto |
| `paquetes.py` | Exportación e importación verificadas de resultados, sin sobrescribir originales |

Las dos aplicaciones originales conservan sus entradas. Sus rutas, métricas y
validación de imágenes se estabilizaron. `modulos/gradcacm.py` era un borrador
del usuario y no se modificó; el nuevo módulo tiene el nombre `gradcam.py`.

## Inferencia y preprocesamiento

CNN: RGB, resize bilineal 128×128, float32/255. MobileNetV2: RGB y resize
bilineal del tamaño esperado, `preprocess_input` lleva [0,255] a [-1,1].
Los scripts leen con `tf.image.decode_image` y `tf.image.resize`, como los
notebooks. La UI corrige orientación EXIF y usa el mismo resize sobre la imagen
decodificada por Pillow. Puede haber diferencias menores de decodificación.

La UI antigua usaba el resize BICUBIC predeterminado de Pillow, distinto del
entrenamiento. Se eligió bilineal para alinear el procesamiento con los notebooks;
esto puede cambiar predicciones respecto a la interfaz antigua. No se alteraron
pesos, Softmax ni métricas históricas. La conservación de probabilidades probada
para Grad-CAM compara exactamente el mismo tensor de entrada.

La CNN Sequential se expresa como grafo funcional auxiliar para obtener salidas
intermedias. MobileNetV2 mantiene el grafo de residuos; no se intenta ejecutarla
como lista lineal de capas. Todo se evalúa con `training=False`.

## Persistencia y rendimiento

Los modelos base son de lectura. `scripts/comun.py` crea un directorio único
por ejecución; una ruta `--output` ya existente produce error. Los modelos
nuevos, matrices y datasets están excluidos de Git. El lock y reportes pequeños
sí son compartibles. La extracción registra SHA256 del modelo y de las filas.

Para 15 GB de RAM: TensorFlow limita hilos por defecto, UMAP ajusta sobre muestra
train reproducible, gráficos permiten muestreo y WebGL, Ward se limita a 5.000
filas en UI. Silhouette usa hasta 1.500 asignados y registra su tamaño. La
recuperación exacta sobre 20.943×65 es viable en CPU. Los scripts de lectura y
entrenamiento procesan fotografías de forma progresiva. Robustez conserva en
memoria la muestra elegida; use muestras pequeñas para fotos de alta resolución.

Las cachés no vigilan cambios arbitrarios de archivos; reinicie la aplicación
al sustituir artefactos. No se incluye una API pública ni se habilita el agent
API por configuración; se usó temporalmente sólo para la verificación local.

En la etapa 2, `datos/recursos_locales.json` registra rutas relativas hacia
embeddings, índice SHA de fotografías y calibraciones ID. Este archivo y las
matrices/fotografías se ignoran en Git. Las representaciones se validan por
identidades y huella del modelo. La galería excluye por SHA una consulta subida
aunque su nombre haya cambiado. Las carpetas de referencias sin reportes no se
listan como ejecuciones en Resultados.
