# Auditoría inicial — 8 de diciembre de 2026

Estado inicial: rama `mejoras-machine-learning`, commit `5385671`. Sin cambios
en archivos seguidos. Se encontraron `.agents/` y `modulos/gradcacm.py` sin
seguimiento; se conservan. No se harán push ni merge.

## Recursos inspeccionados

- Dos aplicaciones Streamlit, cinco módulos originales y tres notebooks.
- Modelo CNN: entrada 128×128×3, salida de 10 clases, 1.423.306 parámetros.
  SHA256: `c3cc07a8ecb46d6b1e14ce8be412ac659bcc2f5a19599286595924883e7bca96`.
- Última convolución `conv2d_7` (12×12×128), embedding `dense_2` (256).
- PCA: 65 componentes, 256 variables de entrada, varianza acumulada
  0,951065. K-Means k=10, k=7 y Ward presentes.
- `train.csv`: 20.943 filas; `val.csv` y `test.csv`: 2.618 cada uno.
- `features_pca.csv`: 26.179×68, metadatos `ruta`, `etiqueta`, `conjunto`
  y `PC1`–`PC65`. No hay embeddings originales de 256 dimensiones guardados.
- `resultados_clustering.csv`: 26.179×72, incluye asignaciones K-Means y
  muestra Ward; historial de 14 épocas, codo y métricas presentes.
- `artefactos/`: curvas, matriz de confusión, métricas generales y por clase.
- Los notebooks contienen rutas `/content/animals10` y Drive. Se conservarán
  como registro histórico; las nuevas herramientas resolverán rutas portables.
- No se encontró `raw-img` ni Animals-10 en la búsqueda de `/home/fabri`
  (profundidad 6). No se descargará el dataset. Tampoco hay MobileNet entrenada,
  corpus OOD ni calibración OOD. Las fotografías no están en Git.

## Comprobaciones iniciales reales

Se ejecutó la CNN con un tensor RGB de ceros: salida finita (1,10), suma
0,9999999. Es una prueba técnica, **no** una evaluación con una foto de animal.
Se extrajo (1,256), PCA produjo (1,65), K-Means k=10 asignó 1 y k=7 asignó 3.
Ward se deserializó; no tiene `predict` para imágenes nuevas.

Los cuatro Joblib se guardaron con sklearn 1.6.1; el entorno tenía 1.9.1 y
emitió `InconsistentVersionWarning`. Se alineará sklearn a 1.6.1 y se repetirá
la comprobación. No se reserializarán ni sobrescribirán los originales.

Entorno inicial: Python 3.12.16; TensorFlow 2.22.0; Keras 3.16.0;
Streamlit 1.68.0; NumPy 2.5.5; pandas 3.1.2; Plotly 7.2.0;
Pillow 13.0.0; joblib 1.6.0. UMAP, pytest y ty estaban ausentes.

## Problemas confirmados

`CNNInferencia.predecir()` devuelve una tupla verdadera `(None,None)` cuando
falta el modelo, aunque la UI espera un diccionario o `None`. Las aplicaciones
usan rutas relativas y no controlan correctamente imágenes corruptas.
La aplicación supervisada escribe 67,07% de accuracy, pero el artefacto
histórico registra 64,8969%. Otras métricas manuales tampoco coinciden.
La no supervisada redondea incorrectamente métricas y contiene perfiles
de clúster escritos a mano. Se sustituirán por composición calculada.

## Plan técnico y puertas de verificación

1. Configuración, resolución de datos, versiones y carga segura de artefactos;
   verificar inferencia y métricas históricas sin modificar los modelos.
2. Grad-CAM independiente con logits sin alterar Softmax; comprobar dimensiones,
   clases inválidas y conservación de probabilidades.
3. Perturbaciones reproducibles, curvas de sensibilidad y exportación; comprobar
   identidad, semilla y métricas con etiquetas cuando existan.
4. MobileNetV2 opcional: scripts de entrenamiento/evaluación, particiones
   originales y salidas nuevas; probar arquitectura sin descargar pesos.
5. Agrupamiento, UMAP, explorador y recuperación sobre PCA existente;
   comparar sobre observaciones idénticas y registrar ruido/cobertura.
6. Indicadores OOD, calibración independiente y diagnóstico cuantitativo;
   no presentar detección validada sin corpus independiente.
7. Interfaz unificada conservando entradas originales, pruebas AppTest y
   servidor real; documentación técnica y académica con resultados reales.

Cada implementación se verificará con pruebas ligeras y se registrará en
`ESTADO_DESARROLLO.md`. Los experimentos que requieren recursos ausentes
quedarán pendientes de ejecución, con comandos reproducibles.
