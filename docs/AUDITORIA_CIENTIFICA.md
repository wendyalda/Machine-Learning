# Auditoría científica y técnica de la tercera etapa

La auditoría ejecutable `python -m scripts.auditoria_cientifica` compara hashes
del inventario original, identidades de particiones y procedencia de los
artefactos activos. Exporta `docs/resultados/etapa3/auditoria_cientifica.json`.
Las comprobaciones de UI se registran aparte: un contrato correcto de datos no
sustituye ejecutar las páginas.

| Aspecto | Evidencia y alcance |
|---|---|
| Originales | Git blob del inventario base para modelos, CSV, artefactos y tres notebooks; CNN SHA256 conservado |
| Fuga por rutas | 20.943 train / 2.618 val / 2.618 test, disjuntos; no se rehacen particiones |
| Fuga por contenido | Inventario exhaustivo previo: 26.179 fotos válidas, cero duplicados SHA exactos; sujetos/duplicados aproximados no auditados |
| Representación | 26.179×256, finita, orden y etiquetas unidos por identidad; hashes de matriz y metadatos comprobados |
| Compatibilidad CNN | PCA65 coincide hasta 7,91e−6; ambos K-Means reproducen 100% de asignaciones |
| PCA/UMAP | Fit train; proyección 2D/3D sólo visualización; Mobile usa PCA propio train |
| Ward | Máscara histórica: exactamente 5.000 train; sin predict artificial |
| Ruido | −1 se excluye de silhouette/DB/ARI/NMI/pureza; publicar cobertura y tamaño asignado; métricas indefinidas quedan vacías |
| Comparación clasificación | Alineación estricta de rutas, etiquetas y test; selección por val antes de test; probabilidades guardadas reutilizadas |
| Comparación representación | Misma muestra Ward train; etapa2 usa 300 consultas val y comparación final etapa3 usa 300 test, galería train; distancias/espacios declarados |
| Incertidumbre | Cinco indicadores; energía desde logits reales; umbrales val-ID sin test ni OOD |
| Preprocesamiento UI | Nueva calibración Pillow/EXIF/bilinear corrige diferencia respecto a decoder histórico; ambas procedencias conservadas |
| Recuperación | Exclusión de consulta por ruta/SHA; AP@K truncada separada de mAP completa; relevancia por clase |
| Grad-CAM | Logit, gradientes reales, mapa finito y normalización segura; sin prueba causal/localización estadística |
| Diagnóstico | Hechos cuantificados: predicción, composición de vecinos, clúster y cambios medidos; sin explicación causal generada |
| Entrenamiento | Checkpoint mejor/último atómico, optimizador y estado callbacks, historiales por fase; resume probado con modelo pequeño |
| Colab | Código y manifiestos incorporados, sintaxis/bundle/particiones autónomas verificados localmente; sesión remota GPU no ejecutada |

## Funcionalidades cuyo alcance debe explicarse

- **Detector de desconocidos**: funcional como cálculo/calibración de scores;
  su eficacia OOD no está validada. UI y documentación lo dicen. La cebra de
  demostración puede recibir scores de conocido y ese fallo se conserva.
- **Densidad**: silhouette alto con mucho ruido no acredita mejor taxonomía.
  Eps fijo en representaciones de escala distinta es una exploración de
  sensibilidad, no una optimización comparable por igual presupuesto.
- **Representaciones MobileNetV2**: incorporan conocimiento de ImageNet. Una
  mejora frente a CNN no aísla arquitectura de preentrenamiento/datos externos.
- **Robustez y recuperación**: distinguir val de desarrollo (etapa2) de la
  comparación final test (etapa3). Ninguno permite escoger ajustes posteriores
  con test. Las condiciones de perturbación tienen severidades distintas.
- **Casos de defensa**: seleccionados por comportamiento en val, ilustrativos;
  no porcentajes de la población. Los mapas describen evidencia espacial, no
  causas demostradas. Seleccionar un ejemplo no altera pesos ni umbrales.
- **Reanudación**: se recuperan pesos, optimizador, época y callbacks, pero no
  se promete una trayectoria idéntica bit a bit tras una interrupción del RNG.

## Límites de reproducibilidad

Una semilla fija no sustituye varias corridas para estimar variabilidad de
entrenamiento. No se evaluaron cambios de cámara/dominio ni sesgos de contenido.
ImageNet y los notebooks históricos son fuentes heredadas, cuya posible
superposición semántica no equivale a duplicado fotográfico comprobado.
La auditoría reutiliza la comprobación exhaustiva de etapa 2; no afirma haber
vuelto a inspeccionar manualmente las 26.179 fotografías en esta etapa.

Los tiempos de inferencia se comparan en el mismo proceso CPU, con tensores
preparados y calentamiento. Son mediciones de este equipo, sensibles a carga y
orden; no estiman latencia de un servicio ni aceleración GPU. Colab tiene
[recursos variables](https://research.google.com/colaboratory/faq.html), sin
hardware garantizado. La instalación GPU sigue la [guía de TensorFlow para
Linux](https://www.tensorflow.org/install/pip); no se ha medido velocidad remota.
