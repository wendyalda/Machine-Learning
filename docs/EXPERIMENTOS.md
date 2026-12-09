# Experimentos y resultados

La primera parte registra la etapa 1, cuando aún no estaban disponibles las fotografías.
La etapa 2 documenta su recuperación y los experimentos reales. La etapa 3, al final, añade entrenamiento completo y comparación final; las secciones anteriores conservan el estado de su fecha.

Se distinguen tres niveles: históricos del informe, reproducciones técnicas de
artefactos y experimentos nuevos. No se repitió el entrenamiento de la CNN.

## Línea base histórica

CNN sobre 2.618 imágenes de prueba: accuracy 64,8969%; precisión macro 62,4439%;
recall macro 63,4387%; F1 macro 62,0914%; loss 1,021619. Los valores
ponderados se leen de `artefactos/reporte_por_clase.csv`: precisión≈67,06% y
F1≈65,16%. Estos archivos se conservaron sin modificaciones.

Sobre la **misma muestra Ward histórica de 5.000 observaciones**:

| Modelo | Silhouette | Davies-Bouldin | ARI | NMI |
|---|---:|---:|---:|---:|
| K-Means k=10 | 0,1352 | 1,6905 | 0,1843 | 0,4070 |
| K-Means k=7 | 0,1596 | 1,6305 | 0,1789 | 0,3958 |
| Ward k=10 | 0,0805 | 1,9663 | 0,2284 | 0,4010 |

Las métricas por train/val/test que contiene el CSV histórico corresponden a
otros subconjuntos y no se mezclan con esta tabla. El origen de los embeddings
es supervisado. No se auditó el entrenamiento del PCA desde los vectores
originales porque no están guardados.

## Reproducción técnica realizada el 8 de diciembre de 2026

- Se deserializó la CNN, con 1.423.306 parámetros, y se verificó su SHA256.
- Inferencia real sobre tensor sintético RGB negro: diez probabilidades finitas,
  suma≈1, embedding (1,256), PCA (1,65), K-Means k10=1 y k7=3.
  La CNN asignó≈94,48% a gato en ese tensor; esto no es una prueba de accuracy
  ni una evaluación OOD, pero muestra por qué Softmax no debe interpretarse
  como garantía de pertenencia a una categoría.
- Tras alinear sklearn a 1.6.1, los cuatro Joblib cargaron sin advertencias de
  incompatibilidad. Ward se carga pero no se le atribuye un predict estándar.
- Sobre las 1.500 filas train de la ejecución nueva, los K-Means **originales**
  coincidieron al 100% con las asignaciones guardadas en el CSV para ambos k.
  No equivale a reentrenarlos ni a repetir métricas poblacionales.
- Grad-CAM se probó sobre patrones sintéticos con la CNN real, clases 0 y 9
  y argmax: mapas 12×12 finitos, rango [0,1], pesos y probabilidades conservados.
- MobileNetV2 se construyó con `weights=None` y se probaron inferencia y Grad-CAM.
  No se descargó ImageNet ni se entrenó ese modelo de prueba.

Auditoría machine-readable: [resultados/auditoria.json](resultados/auditoria.json).

## Nuevo experimento con representaciones disponibles

Ejecución local: `experimentos/20261208T234900910607Z_features` (UTC en el nombre).
Comando ejecutado:

```bash
.venv/bin/python -m scripts.experimentos_features --muestra 1500 --consultas 100 --umap
```

Muestra train uniforme sin reemplazo, semilla 42, n=1.500; muestra val n=100,
misma semilla. Espacio de ajuste: **65 PCA históricas**, distancia euclidiana,
sin escalado adicional. Todos los modelos nuevos se ajustaron sobre idénticas
filas train. Las huellas e hiperparámetros constan en
[protocolo.json](resultados/protocolo.json).

| Ajuste nuevo sobre train | Grupos | Ruido | Silhouette en asignados | Davies-Bouldin | ARI | Pureza |
|---|---:|---:|---:|---:|---:|---:|
| K-Means k=10 | 10 | 0% | 0,1244 | 1,7349 | 0,1846 | 0,4713 |
| K-Means k=7 | 7 | 0% | 0,1504 | 1,7001 | 0,1795 | 0,4800 |
| Ward k=10 | 10 | 0% | 0,1085 | 1,7825 | 0,2045 | 0,4967 |
| DBSCAN eps=3, min_samples=10 | 1 | 96,2% | Sin definir | Sin definir | 0 | 0,3333 |
| DBSCAN eps=5, min_samples=10 | 2 | 34,2% | 0,3152 | 0,9516 | 0,0023 | 0,2087 |
| HDBSCAN min_cluster_size=20, min_samples=10 | 0 | 100% | Sin definir | Sin definir | Sin definir | Sin definir |

Silhouette usa todos los asignados en esta muestra porque no supera el tope de
1.500. DBSCAN eps=5 obtiene un valor mayor sobre un subconjunto más reducido;
no es evidencia suficiente de superioridad. HDBSCAN no produjo clústeres con
esos parámetros. No se ocultaron los resultados sin métricas válidas.

K-Means y la extensión DBSCAN por núcleo próximo también se evaluaron en las
100 filas val; Ward/HDBSCAN permanecen transductivos en train. El CSV completo
incluye cobertura, NMI, tiempos y huellas:
[clustering.csv](resultados/clustering.csv). Es sensibilidad exploratoria, no
una selección definitiva de hiperparámetros. Prueba no se consultó.

UMAP 3D se ajustó sólo con las 1.500 filas train y transformó las 100 val.
Modelo y coordenadas se conservan localmente en la carpeta de ejecución; no se
suben a Git. No se midieron clústeres en la proyección UMAP.

### Recuperación

Galería: las 20.943 filas train; consultas: 100 val; coseno en PCA65; K=10.

| Medida | Resultado observado |
|---|---:|
| Precision@10 media | 0,6350 |
| Recall@10 medio | 0,0029223 |
| AP@10 truncada media | 0,0024803 |
| Tiempo medio de consulta | 10,61 ms |

La precisión es relevancia por categoría, no accuracy del clasificador. Recall
y AP usan **todos** los relevantes de la galería como denominador. El tiempo
corresponde a este proceso y hardware; no acredita una mejora frente a otro
motor. Resultados por consulta en [recuperacion.csv](resultados/recuperacion.csv)
y resumen en [recuperacion_resumen.json](resultados/recuperacion_resumen.json).
Las fotos no estaban disponibles, por lo que no se evaluó el renderizado de un
ranking real de fotografías; sí se devolvieron sus identidades y distancias.

### Calibración geométrica ID

Referencia ajustada con las 20.943 train. Umbrales calculados con las 2.618
val completas, cuantiles 90%/95%, método higher, en PCA65:

| Indicador | Advertencia | Rechazo experimental |
|---|---:|---:|
| Distancia al centroide de clase más próximo | 8,703197 | 10,553146 |
| Distancia al vecino train más próximo | 4,807630 | 5,445439 |

Estos valores no son porcentajes de confianza ni umbrales OOD validados.
No se midieron AUROC/AUPRC porque no existe corpus OOD independiente. Se
guardaron huellas de referencia, validación y PCA en
[calibracion_distancias.json](resultados/calibracion_distancias.json).

## Verificación de software

La suite incluye carga, tensores y probabilidades, embeddings, Grad-CAM,
imágenes corruptas, ausencia de modelo, perturbaciones y semillas, métricas,
PCA/UMAP, cuatro agrupamientos, ruido, vecinos y denominadores, umbrales sin
test y recorridos AppTest. El recuento definitivo y comprobaciones de servidor
se registran en [ESTADO_DESARROLLO](ESTADO_DESARROLLO.md).

En el servidor Streamlit real de verificación, las diez páginas, las cuatro
vistas adicionales supervisadas, el explorador 3D y la evaluación de similitud
devolvieron `ready`. Uploads se probaron con AppTest porque el agent API no
soporta subir archivos. No se hizo una inspección visual en navegador.

Advertencias observadas: UMAP 0.5.7 llama al nombre anterior `force_all_finite`
de sklearn 1.6.1; aparece FutureWarning pero los ajustes/transformaciones
finalizaron. TensorFlow de este entorno imprime un fallo de sondeo CUDA
`cuInit 303` aunque las inferencias CPU funcionan; no se instalaron drivers.
Se corrigieron las advertencias propias de Matplotlib fuera del hilo principal
(backend Agg) y de estructura de entradas del grafo auxiliar Keras.

## Pendientes al cerrar la etapa 1 (registro histórico)

- Reproducción completa de clasificación sobre las fotos de test.
- Entrenamiento MobileNetV2 y comparación de clasificación, tamaño, parámetros,
  latencia, robustez y mapas sobre idénticas observaciones.
- Nuevos embeddings 256D y comparación con PCA, entre CNN y MobileNetV2.
- Robustez poblacional etiquetada por perturbación y nivel.
- Scores Softmax/entropía/energía calibrados y evaluación OOD independiente.
- Más sensibilidad de densidad/UMAP; estabilidad transductiva Ward/HDBSCAN.

Para comparar nuevas extracciones con el mismo runner:

```bash
uv run python -m scripts.experimentos_features --carpeta-embeddings RUTA_EXTRACCION --espacio pca
uv run python -m scripts.experimentos_features --carpeta-embeddings RUTA_EXTRACCION --espacio original
```

Compare sólo filas SHA256 iguales, y explicite cuando cambie el espacio. Los
reportes pequeños se copiaron a `docs/resultados/`; `experimentos/` queda local
y excluido de Git para evitar publicar matrices/modelos pesados.

## Etapa 2 — corpus recuperado y experimentos desde fotografías

Las ejecuciones de esta sección sí disponen de las fotografías originales. El
ZIP ya estaba en Downloads: no se volvió a descargar. El inventario, las fuentes
Drive y los hashes completos están en [INVENTARIO_RECURSOS](INVENTARIO_RECURSOS.md).
Los reportes pequeños se preservan en [resultados/etapa2](resultados/etapa2/).

### Integridad, extracción y compatibilidad

Se verificaron 614087302 bytes, SHA-256 y MD5 originales, CRC completo, nombres
seguros del ZIP y decodificación de 26.179 imágenes. Todas corresponden a
train/val/test; no hay faltantes, corruptas, etiquetas de carpeta incorrectas,
archivos adicionales ni duplicados exactos por SHA entre particiones. No se
redefinieron las divisiones. Esto no evalúa duplicación visual aproximada.

La CNN original produjo 26.179×256 desde dense_2, con batch 32, decode_jpeg RGB,
resize bilineal 128×128 y división por 255. Extracción CPU observada: **48,71 s**
(537,46 imágenes/s) para embeddings y probabilidades en un recorrido conjunto;
no es una latencia individual de clasificación. Se guardaron matrices .npy
incrementales, copia .npz, metadatos, versiones y huellas del modelo/filas.

Con el PCA original, el error absoluto máximo respecto a features_pca.csv fue
**7,90845e-6**, RMSE **1,76263e-7**, menor que la tolerancia predefinida
atol=rtol=1e-4. La media train coincide con pca.mean_ hasta 1,19209e-7.
K-Means k10 y k7 coinciden al **100% de las 26.179 asignaciones**, también al
separar por split. No se supuso compatibilidad por tener igual dimensión.

Los modelos alternativos de Downloads declaraban sklearn 1.8.0. Se probaron en
un entorno aislado, sin sustituir los 1.6.1 del repositorio: coincidencia total
de asignaciones y diferencias de centroides ≤2,14e-14. Ward usa exactamente
5.000 filas **de train**, confirmado en CSV y notebook; los NaN fuera de esa
muestra son esperados.

### Reproducción de clasificación y agrupamiento históricos

Se evaluaron las probabilidades regeneradas de las 2.618 fotografías test del
modelo base ya fijado; no se seleccionó ningún hiperparámetro con ese resultado.

| Medida | Histórico | Reproducido |
|---|---:|---:|
| Accuracy | 0,648968678380443 | 0,648968678380443 |
| Precision macro | 0,6244393249965945 | 0,6244393249965945 |
| Recall macro | 0,6343865865479698 | 0,6343865865479698 |
| F1 macro | 0,6209140474755515 | 0,6209140474755515 |
| Precision ponderada | 0,6706116918106875 | 0,6706116918106875 |
| F1 ponderado | 0,6515927420341063 | 0,6515927420341063 |
| Loss Keras | 1,0216188430786133 | 1,0216186046600342 |

La matriz de confusión es idéntica celda por celda. El delta de loss es
-2,38419e-7; se conserva el CSV histórico sin reescribirlo. La reproducción usa
categorical crossentropy Keras; el log-loss NumPy se registra aparte.

Evaluación del mismo modelo sobre las particiones originales (sin volver a
entrenar): accuracy train **0,693549**, val **0,674943**, test **0,648969**;
F1 macro **0,664593 / 0,639804 / 0,620914**. La brecha train-test es descriptiva;
no permite atribuir por sí sola una causa a los errores. El historial sigue
registrando la selección de época 9 y parada en 14.

Se reprodujeron los once registros de agrupamiento sobre PCA regenerado, float64
como notebook 03, con silhouette_sample_max=10.000 y semilla 42. Diferencias
máximas: Silhouette **6,54e-10**, Davies-Bouldin **4,04e-9**, ARI y NMI **0**.
El cálculo usa los espacios y subconjuntos históricos, sin reajustar esos modelos.

### Robustez real en validación

Muestra uniforme de **100 val**, semilla 42, mismas identidades para las nueve
transformaciones; cinco niveles predefinidos cada una. Fotos procesadas como en
la interfaz: Pillow RGB/EXIF y resize bilineal de TensorFlow. Accuracy original
en esta muestra: **0,73**, F1 macro **0,684376**. No confundirlo con el 64,90%
sobre test completo: son conjuntos diferentes.

Ejemplos de condiciones medidas (el CSV contiene las 45):

| Perturbación | Nivel | Accuracy | F1 macro | Cambio de clase |
|---|---:|---:|---:|---:|
| Brillo | factor 0,5 | 0,59 | 0,5193 | 35% |
| Contraste | factor 1,5 | 0,49 | 0,4827 | 43% |
| Rotación | -15 grados | 0,77 | 0,7226 | 13% |
| Desenfoque | radio 5 | 0,31 | 0,1732 | 75% |
| Ruido gaussiano | sigma 40, escala [0,255] | 0,36 | 0,3210 | 49% |
| JPEG | calidad 20 | 0,74 | 0,6763 | 6% |
| Oclusión central | área 35% | 0,34 | 0,3102 | 59% |
| Grises | mezcla 1 | 0,54 | 0,4973 | 37% |
| Resolución | factor 0,1 | 0,30 | 0,1557 | 76% |

El ruido se parametriza en unidades [0,255] y no como una fracción. Se registran
caída de probabilidad de la clase original y tiempos por nivel. Rotación/JPEG
pueden aumentar accuracy en esta muestra; no es una recomendación de
preprocesamiento ni una garantía de mejora. No se afirma monotonía ni seguridad.

Se generaron Grad-CAM reales para la primera foto de la muestra, original,
brillo 0,5 y oclusión 0,2, siempre con la misma clase objetivo. Mapas finitos,
12×12, probabilidades conservadas; fotos y mapas quedan en la ejecución local,
no en Git. También pasó la prueba automatizada antes omitida.

### Recuperación: representación y métrica importan

**300 consultas val idénticas**, galería completa de 20.943 train. K=5/10/20 y
ranking completo. Se excluye la propia identidad por ruta y por SHA de contenido
cuando hay índice; la prueba de foto train renombrada verifica esta exclusión.

| Representación y distancia | P@10 | Recall@10 | mAP completa |
|---|---:|---:|---:|
| 256D, coseno | 0,639333 | 0,002877 | 0,449912 |
| 256D, euclidiana | 0,599667 | 0,002666 | 0,349799 |
| PCA65, coseno | 0,624667 | 0,002786 | 0,438039 |
| PCA65, euclidiana | 0,597000 | 0,002630 | 0,355440 |

mAP completa se obtuvo recorriendo todo el ranking (K=20.943), con recall=1.
No se sustituyó por AP@10 truncada. Las latencias medias Top10 observadas fueron
26,65/15,02/8,53/5,25 ms, respectivamente; incluyen ranking y filtros en ese
proceso. No se comparan directamente con el primer experimento de 100 consultas.

Bootstrap exploratorio pareado por consulta, 5.000 remuestreos, semilla 42:
diferencia P@10 coseno (256D−PCA65)=0,01467, IC95% [-0,00033; 0,02933], que
incluye cero. Diferencia mAP coseno=0,01187, IC95% [0,00514; 0,01943]. Para
mAP euclidiana la diferencia es -0,00564, IC95% [-0,00631; -0,00498]. No hay
corrección por comparaciones múltiples ni prueba final independiente: no se
presentan como una declaración general de superioridad.

### Agrupamiento comparativo sobre idénticas 5.000 train

Se usaron **las identidades originales de Ward** en ambos espacios. Todos los
ajustes nuevos se limitaron a esa muestra train, sin etiquetas. Silhouette de
los experimentos nuevos usa hasta 1.500 asignados; por ello no se confunde con
el histórico que evalúa las 5.000. Se reporta además Silhouette/Davies-Bouldin
en **PCA65 común**, sin afirmar que fuera el espacio de ajuste de los modelos 256D.

| Espacio | Algoritmo | Grupos | Ruido | Silhouette en su espacio | ARI | Pureza |
|---|---|---:|---:|---:|---:|---:|
| PCA65 | K-Means k10 | 10 | 0% | 0,1221 | 0,1841 | 0,4798 |
| PCA65 | K-Means k7 | 7 | 0% | 0,1611 | 0,1728 | 0,4868 |
| PCA65 | Ward k10 | 10 | 0% | 0,0782 | 0,2284 | 0,5270 |
| PCA65 | DBSCAN eps3 | 3 | 90,56% | 0,0463 | -0,0155 | 0,2712 |
| PCA65 | DBSCAN eps5 | 2 | 23,62% | 0,5061 | -0,0010 | 0,2079 |
| PCA65 | HDBSCAN | 2 | 93,14% | 0,3423 | -0,0061 | 0,2536 |
| 256D | K-Means k10 | 10 | 0% | 0,1101 | 0,1821 | 0,4778 |
| 256D | K-Means k7 | 7 | 0% | 0,1495 | 0,1723 | 0,4864 |
| 256D | Ward k10 | 10 | 0% | 0,0790 | 0,1706 | 0,4772 |
| 256D | DBSCAN eps3 | 2 | 97,66% | 0,3723 | -0,0026 | 0,2564 |
| 256D | DBSCAN eps5 | 1 | 36,66% | Sin definir | 0 | 0,2147 |
| 256D | HDBSCAN | 2 | 93,98% | 0,3303 | -0,0090 | 0,2458 |

DBSCAN min_samples=10; HDBSCAN min_cluster_size=20/min_samples=10. Se guardan
NMI, Davies-Bouldin, tamaños, tiempos, asignaciones y métricas val cuando existe
predict/una extensión declarada. Ward/HDBSCAN no reciben predict inventado.
Una métrica alta tras rechazar la mayoría de datos no basta para declarar mejora.
HDBSCAN obtuvo grupos en esta muestra mayor, a diferencia del resultado de
100% ruido sobre 1.500 filas de la etapa 1: no se oculta ese cambio de condición.

### Calibración ID de incertidumbre

Se calibraron `1-max_softmax`, entropía y energía con las 2.618 val. Los logits
se reconstruyen desde embeddings y Dense3 original con Dropout inactivo; el
error máximo al recuperar Softmax es 7,30e-7. Los umbrales son cuantiles 90/95%
predefinidos. Test-ID sólo evalúa los umbrales ya fijados:

| Indicador | Umbral de rechazo | Fracción ID test rechazada |
|---|---:|---:|
| 1−max Softmax | 0,7394084 | 4,5837% |
| Entropía | 1,9886937 | 4,3545% |
| Energía | -2,1810968 | 4,8892% |

La calibración corresponde al procesamiento TensorFlow del corpus original.
La interfaz recibe imágenes Pillow con corrección EXIF; las diferencias de
decodificación son una limitación adicional para trasladar tasas exactas. Se
mantienen las calibraciones geométricas separadas. Sin corpus OOD independiente
no existen AUROC/AUPRC ni tasa de aceptación incorrecta de desconocidos.

### MobileNetV2: validación real del pipeline y viabilidad CPU

Se descargaron pesos oficiales ImageNet de Keras (9.406.464 bytes, variante
128 sin top). Se tomaron 448 train y 64 val, sin usar test. Dos pasos de
calentamiento y doce medidos por fase; después una prueba fit/validación de
128 train con augmentation, callbacks, guardado y recarga. Los pesos de la
cabeza cambian, BatchNormalization permanece igual, y el error de recarga es 0.
La CNN original conserva su SHA. El artefacto lleva `NO_candidato`, no se activa
ni se usa para comparar accuracy: esto no es una corrida completa.

| Fase | Mediana por lote 32 | Imágenes/s derivadas | Proyección de cómputo train por época |
|---|---:|---:|---:|
| Backbone congelado | 0,12041 s | 265,76 | 1,313 min |
| Fine-tuning últimas 20 capas | 0,14532 s | 220,21 | 1,585 min |

Pico del proceso: **2.142 MiB**; CPU AMD Ryzen 7 4800H, sin GPU visible. La
proyección se deriva de pasos calientes y excluye decodificación, validación,
guardado y variaciones térmicas/carga del equipo. No es tiempo observado de
una época completa. Veinte épocas congeladas y cinco de fine-tuning darían
unos 34,2 min sólo de ese cómputo bajo la hipótesis de tasa estable; el tiempo
real será mayor e influirá EarlyStopping.

**CPU es técnicamente viable** para este diseño y memoria disponible. Colab
es opcional para explorar más configuraciones con una GPU que el usuario tenga
asignada. No se ejecutó un benchmark en Colab ni se inventa un factor de
aceleración; su disponibilidad de recursos cambia y no está garantizada según
[la documentación oficial](https://research.google.com/colaboratory/faq.html).
El mismo benchmark y notebook portable permiten medirlo allí antes de comparar.

### Verificación final de la etapa

**37 pruebas aprobadas, ninguna omitida**, incluyendo foto real, lotes, ZIP
malicioso/seguro, representación completa, consulta renombrada, calibración ID
y los tres puntos de entrada. Ty y compileall correctos. Los tres FutureWarning
restantes proceden de UMAP 0.5.7/sklearn 1.6.1.

Las pruebas detectaron una caída de Resultados al listar carpetas de notebooks
sin reportes; se corrigió y se agregó regresión. Streamlit real vuelve a verificar
las diez páginas y muestra ocho fotos del ranking. Uploads/Grad-CAM/diagnóstico
con fotografías reales se verificaron en AppTest. No se afirma una inspección
visual completa de navegador ni una evaluación remota de Colab.

Pendientes al cerrar la etapa 2: corrida completa de un candidato MobileNetV2, comparación
final con la CNN fijada y corpus OOD independiente. La falta de fotografías o
embeddings originales dejó de ser un bloqueo.

## Etapa 3 — entrenamiento completo y comparación final

La síntesis de los experimentos previos está en
[SINTESIS_RESULTADOS](SINTESIS_RESULTADOS.md): algoritmos, reducción, clases
más difíciles, perturbaciones, recuperación e inferencias que aún requieren
validación. Las tablas se reconstruyen desde los informes existentes mediante
`scripts.sintetizar_resultados`, sin repetir las etapas anteriores.

### MobileNetV2 realmente entrenada en CPU

Corrida `experimentos/mobilenet_etapa3_cpu`: todas las 20.943 train y 2.618 val,
semilla42, batch32, ImageNet, cabeza Dense256/Dropout0,5, aumento horizontal y
rotación sólo train. Once épocas congeladas de veinte máximas (EarlyStopping
paciencia5) y cinco de fine-tuning en últimas veinte capas; Adam 1e−3 y 1e−5,
ReduceLROnPlateau. Las **52 BatchNormalization** quedaron congeladas y sus
pesos/estadísticas coinciden exactamente con el checkpoint congelado.

Menor val_loss congelado **0,160207525**; fine-tuning **0,146494895**, en su
quinta época. La selección eligió fine-tuning antes de evaluar test. Modelo
final SHA256:
`99aba8b899bcb396a0d47e84e246bb52b869ea9492549b30c63aa598b833e150`.
La CNN conserva su hash y nunca recibió fit durante esta ampliación.

Tiempo real acumulado de fit, incluida validación/callbacks: **37,378 min**.
Pico observado mediante `/proc` durante fine-tuning: **2.346.696 KiB ≈2,24 GiB**;
es un máximo observado hasta esa lectura, no una medición continua garantizada
del proceso entero. El benchmark previo sólo estimaba pasos calientes; el
entrenamiento real incluye IO, aumentos, validación y guardados. La ejecución
completa confirma viabilidad en Ryzen7 4800H/15GB sin requerir GPU.

Checkpoints mejor/último, optimizador, historiales y estado callbacks permiten
reanudar la corrida. RNG/orden después de interrupción no se prometen idénticos
bit a bit. El notebook `codigo/AnimalLens_MobileNetV2_autonomo.ipynb` incorpora
código y manifiestos, verifica el ZIP original y permite ejecutar el mismo flujo
en Colab con GPU, exportando un ZIP trazable. No se ejecutó Colab ni se infiere
un factor de aceleración remoto.

### Evaluación después de cerrar la selección

El informe [COMPARACION_MODELOS](COMPARACION_MODELOS.md) contiene las métricas
finales reales: clasificación en idénticas 2.618 test, macro/ponderadas, diez
clases, matrices, parámetros, bytes y latencia de cien fotos bajo igual protocolo.
Se reutilizan probabilidades guardadas; la medición pareada de latencia es nueva
y usa tf.function con batch1, cinco calentamientos y tensor preparado.

Robustez final usa las **mismas 100 test** para ambos modelos y las 45 condiciones
predefinidas de etapa2; las 100 val anteriores se conservan como desarrollo.
Recuperación final usa **mismas 300 test**, galería train20.943, coseno/euclidiana,
256D/PCA propio y K5/10/20 más ranking completo. No se seleccionan ajustes con
los resultados finales. El bootstrap por consulta se identifica como pareado y
sin corrección múltiple, con una sola corrida de entrenamiento por modelo.

Los agrupamientos MobileNetV2 se ajustan sobre las mismas 5.000 train históricas
de Ward. Es una comparación de representaciones aprendidas, transductiva en
train; no una nueva accuracy de especies ni generalización inductiva de Ward.
Cada PCA conserva ≥95% de varianza train de su propio modelo. Se informa además
la geometría común PCA65 histórica para las nuevas asignaciones. No se supone
que eps3/5 tenga severidad equivalente en ambos embeddings.

### Incertidumbre y auditoría

Nueva calibración con las 2.618 val y el **mismo decoder de la interfaz**:
Pillow RGB/EXIF y resize TensorFlow bilinear. Cinco indicadores por modelo,
referencias geométricas sólo train, cuantiles90/95, energía desde logits reales.
Se conserva la calibración canónica anterior; no se trasladan sus tasas exactas
al decoder nuevo. La recalibración nueva no consulta test ni imágenes OOD.

El corpus OOD independiente sigue pendiente. [PROTOCOLO_OOD](PROTOCOLO_OOD.md)
especifica 240 fotos externas, fuentes/licencias, revisión y grupos disjuntos;
la plantilla incompleta es rechazada antes de consultar test. No hay métricas
OOD inventadas. La cebra de defensa se usa sólo como ejemplo negativo y conserva
su atribución/licencia; no cuenta como corpus estadístico.

La auditoría de [AUDITORIA_CIENTIFICA](AUDITORIA_CIENTIFICA.md) comprueba archivos
originales, identidades, procedencia, cobertura/ruido y selección. Los casos
ilustrativos de validación guardan aciertos, errores, estabilidad, vecinos,
Grad-CAM y desacuerdos en `resultados/etapa3/casos_defensa.json`.
