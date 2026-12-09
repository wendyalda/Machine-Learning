# Metodología y fundamentos

## Pregunta y particiones

¿Cómo influye la calidad de las características aprendidas en clasificación,
agrupamiento, similitud y robustez ante imágenes nuevas? Se conserva la CNN
original como referencia; MobileNetV2 se entrena y evalúa como alternativa en la tercera etapa.

Las identidades de los CSV son el contrato de las particiones estratificadas
80/10/10, semilla 42. Se comprueba disjunción entre rutas y alineación de las
representaciones con sus etiquetas. No se vuelve a dividir el dataset. Los
subconjuntos se asignan por ruta, nunca por posición. Al recuperar fotos se
conserva la categoría en la ruta para evitar colisiones de nombres.
La etapa 2 comprobó hashes de todas las fotografías: no hay duplicados exactos
entre particiones. No se evaluaron duplicados visuales aproximados.

| Recurso o decisión | Datos permitidos |
|---|---|
| Pesos CNN/MobileNetV2 y referencias geométricas | train |
| PCA, escalado adicional si se incorporase, UMAP | train |
| EarlyStopping, fine-tuning e hiperparámetros | val |
| Cuantiles de rechazo de conocidos | val-ID |
| Galería de recuperación | train |
| Consultas de desarrollo de recuperación | val |
| Informe final de clasificación/recuperación/robustez | test, tras cerrar selección |
| Detección OOD final | test-ID y corpus OOD de evaluación independiente |

Las proyecciones y modelos históricos se conservan según su protocolo declarado.
Los notebooks recuperados confirman fit exclusivamente train. Los embeddings
regenerados reproducen PCA65 con error máximo 7,91e-6 y su media train coincide
con pca.mean_ hasta 1,19e-7. No se volvió a ajustar ni entrenar la CNN histórica.

## Clasificación y transferencia

Softmax: `p(c|x)=exp(z_c)/Σ_j exp(z_j)`. El máximo selecciona clase; su valor
no es una probabilidad de acierto calibrada. Accuracy cuenta coincidencias.
Precision y recall se calculan por clase; F1 es su media armónica. Macro da el
mismo peso a cada categoría; ponderado usa el soporte de cada una. Se reportan
ambos y una matriz de confusión de orden fijo. Clases sin predicciones usan
`zero_division=0`, incluyendo las diez clases en macro.

MobileNetV2 comienza con ImageNet y backbone congelado, Dense 256 y Dropout 0,5.
Adam 0,001 en la primera fase; fine-tuning opcional a 0,00001 sólo en las últimas
capas elegidas, con BatchNormalization congelada. EarlyStopping, reducción de
learning rate y checkpoints observan val_loss. Se compara el mejor modelo de
ambas fases sólo con validación. El entrenamiento no lee prueba. No se afirma
una mejora hasta evaluar el modelo con idénticas observaciones de test.

## Grad-CAM

Para activaciones `A^k_ij` y logit `z_c`, se calcula
`α_k^c=(1/Z)Σ_ij ∂z_c/∂A^k_ij` y
`L^c=ReLU(Σ_k α_k^c A^k)`. El mapa se divide por su máximo con división
segura; un mapa sin activaciones positivas queda en ceros y se informa.
Se recuperan logits como `hW+b` usando la entrada de la última Dense; no se
reemplaza su Softmax. Dropout está desactivado. La superposición pondera el
color por activación e intensidad, preservando las zonas sin señal.

Los mapas son aproximaciones de evidencia espacial, no segmentaciones ni
explicaciones causales. La comparación antes/después usa la **misma clase
objetivo** para que los mapas sean interpretables en conjunto.

## Robustez

Se aplica una perturbación cada vez. Brillo/contraste son factores, rotación
son grados con fondo gris, blur es radio en píxeles, ruido es desviación estándar
en [0,255], JPEG es calidad, oclusión es fracción de área central, gris es mezcla
y resolución es factor previo a reescalar. Semilla por foto: `42+i`; la misma
realización de ruido se escala entre niveles.

Se comparan pares de la misma foto: cambio de argmax, caída de probabilidad
de la **clase original** y tiempo medio de inferencia. Las curvas pueden mejorar
en algún nivel: la caída puede ser negativa. Accuracy y F1 macro sólo existen
si se aportan etiquetas reales. El tiempo de la UI incluye preprocesamiento y
postprocesamiento del predictor; el script de evaluación de clasificación mide
la llamada de inferencia con tensor preparado y calentamiento separado. Esos
tiempos no deben mezclarse como mediciones idénticas.

## Agrupamiento y representación

PCA centra con la media train y proyecta sobre direcciones principales.
Los datos históricos guardan 65 componentes (95,1065% de varianza). No se
infiere que una proyección 2D preserve toda la estructura.

K-Means minimiza suma de distancias euclidianas cuadradas a centroides. Ward
fusiona grupos por incremento de varianza intra-grupo. DBSCAN identifica
densidad mediante eps/min_samples; HDBSCAN considera distintas densidades.
UMAP se usa como visualización adicional, no para sustituir el espacio en que
se midieron clústeres. No se añade escalado silencioso sobre los PCA históricos.

La UI ajusta todos los algoritmos sobre idéntica muestra train, en las mismas
65 dimensiones o representación opcional seleccionada. Su evaluación es
**transductiva y descriptiva en entrenamiento**. Ward histórico se interpreta
sólo sobre sus 5.000 identidades originales: se verificó que todas son train.
No es una prueba de generalización de Ward.

K-Means ofrece predict. DBSCAN usa una extensión explícita por núcleo más
próximo dentro de eps para consultas val; no se presenta como predict nativo.
Ward y HDBSCAN de sklearn no reciben un predict ficticio ni se reajustan con
test. Su sensibilidad se estudia en train; una evaluación de estabilidad en
val mediante un protocolo transductivo independiente queda como trabajo futuro.

Silhouette compara distancia intra/intergrupo, Davies-Bouldin dispersión y
separación. ARI y NMI comparan con categorías externas. Pureza es
`Σ_k max_c n_kc / N_asignado`. Se excluye ruido (labels negativos) en todas
estas métricas; se informa cobertura, porcentaje de ruido y tamaños. Sin dos
grupos válidos, silhouette/Davies-Bouldin quedan sin definir. Una métrica alta
con cobertura baja no demuestra una solución mejor. Los subconjuntos asignados
por algoritmos de densidad pueden diferir, incluso si parten de las mismas
filas; debe interpretarse esa limitación junto a la cobertura.

## Recuperación

La galería contiene sólo train y rutas únicas. Las consultas de evaluación son
val/test; se excluye la identidad de la consulta. Coseno se muestra como
similitud `1−d_cos`; euclidiana como distancia. Se comparan espacios originales
y reducidos sólo cuando ambos están disponibles y corresponden al mismo modelo.

`Precision@K=relevantes_recuperados/K_efectivo`.
`Recall@K=relevantes_recuperados/total_relevantes_galería`.
`AP@K=Σ_{i≤K}Precision@i·relevancia_i/total_relevantes_galería`.
Su media es **mAP@K truncada**, no mAP del ranking completo. En la etapa 2
se calculó además mAP con todo el ranking (K=20.943). La relevancia se
define por la etiqueta conocida; no captura similitud subjetiva ni calidad
biológica. El corpus recuperado tiene un índice SHA-256 por fotografía: al subir una copia
renombrada se excluye su contenido de la galería. Sin ese índice, sólo puede
excluirse por ruta. Las consultas de evaluación son val disjuntas de train.

## OOD y diagnóstico

Scores con dirección de atipicidad creciente: `1−max(p)`,
`H(p)=−Σ p log(p)`, distancia mínima a centroides de clases train,
distancia al vecino train más cercano y energía
`E(x)=−T·logsumexp(z/T)` con T=1. La energía no se deriva de log(p):
se usan logits reales porque Softmax pierde una constante por observación.

Los umbrales geométricos son cuantiles empíricos 90%/95% de val-ID, con el
método `higher`. Distinguen compatible/incierta/posible OOD por indicador,
sin regla de votación arbitraria. Son calibración de rechazo de conocidos,
**no un detector OOD validado**. Empates y distribución futura pueden cambiar
la tasa real de rechazo. Sin calibración de un score sólo se muestra su valor.

El contrato inicial de etapa 1 usaba `ruta,tipo,origen,licencia,particion`; la tercera etapa lo amplía según PROTOCOLO_OOD.md. Los tipos son
`animal_desconocido` u `objeto`, splits `calibracion/evaluacion`. El script
comprueba existencia y hashes duplicados entre OOD y todas las particiones ID.
El script actual no usa OOD-calibracion para ajustar umbrales: usa sólo val-ID.
OOD-evaluacion y test-ID producen AUROC, AUPRC (OOD positivo), aceptación
incorrecta OOD y rechazo incorrecto ID. La revisión humana debe garantizar
que los animales OOD no pertenezcan a las diez categorías conocidas.

El diagnóstico integra hechos: predicción, coincidencia con vecinos y categoría
dominante del clúster train, cambios bajo brillo 0,9/1/1,1, desacuerdo entre
modelos y scores. No usa una API externa ni afirma causas a partir de correlaciones.

## Protocolos específicos de la etapa 2

La extracción reproduce decode_jpeg, resize bilineal sin antialias y /255 del
notebook 01. Se conservaron pesos y PCA originales; se verificaron todas las
asignaciones, no sólo formas. La reproducción histórica usa el protocolo
Silhouette de 10.000 máximo y float64 del notebook 03; los experimentos nuevos
usaron muestra de 5.000 train y Silhouette de hasta 1.500, con métricas adicionales
en espacio común PCA65. Cada condición conserva sus identidades.

La recuperación compara 300 consultas val sobre galería train; también se evaluó
ranking completo. Los intervalos bootstrap se remuestrean por consulta pareada,
5.000 veces con semilla 42; son exploratorios, sin corrección múltiple ni test final.
Robustez usa idénticas 100 val en 45 condiciones predefinidas; los niveles no se
utilizaron para reajustar la CNN ni seleccionar con test.

Softmax/entropía/energía se calibraron en val-ID; su rechazo de conocidos se mide
en test-ID con umbrales ya fijados. Eso no equivale a medir detección OOD. El
benchmark MobileNet se limita a validar actualización de pesos, BN, callbacks
y coste en una muestra train/val; no se presenta como un candidato entrenado.

## Cierre metodológico de la tercera etapa

La síntesis cuantitativa de etapa 2 está en `SINTESIS_RESULTADOS.md`; distingue
mejor separación interna de mejor coincidencia con clases. La auditoría
`AUDITORIA_CIENTIFICA.md` y su JSON comprueban originales, cohortes y procedencia.
Las métricas guardadas se reutilizan; no se repitieron entrenamientos históricos.

La corrida completa MobileNetV2 usa las 20.943 train, 2.618 val, máximo 20 épocas
congeladas y cinco de fine-tuning de últimas veinte capas, BN congelada. Semilla
42, batch32, Adam 1e−3/1e−5 y aumento horizontal/rotación ±0,1 vueltas sólo en
train. La normalización es [-1,1], no /255. Cada fase guarda mejor/último modelo
con optimizador, CSV y estado callbacks. La selección final minimiza val_loss
entre ambas fases; ese estado y el hash del modelo son requisitos antes de
comparar en test. La CNN conserva sus pesos originales.

Las latencias pareadas usan el mismo proceso CPU, 100 identidades test,
`tf.function`, batch1, cinco calentamientos y tensores preparados; no incluyen
abrir/transformar fotos. Se conserva latencia individual por imagen. Las métricas
por clase y matrices comparten orden de etiquetas. Se publica además transición
pareada de aciertos/errores y prueba exacta de McNemar; no hay búsqueda de ajustes
posterior a esos resultados. La etapa 2 conserva sus cohortes train/val de
desarrollo. La comparación final de etapa 3 añade idénticas 100 test para
robustez y 300 test para recuperación de ambos modelos, seed42 y condiciones
predefinidas, una vez cerrado el entrenamiento. Agrupamiento sigue ajustándose
en idénticas 5.000 train; sus métricas transductivas se identifican como tales.

Los umbrales de interfaz se recalibran exclusivamente sobre val-ID con Pillow,
EXIF y resize TensorFlow, conservando la calibración anterior del pipeline
canónico. Centroides y vecinos siguen usando train; no se aprende una referencia
con test. `PROTOCOLO_OOD.md` reemplaza el manifiesto mínimo anterior por un
contrato de procedencia, autor/licencia, revisión visual, SHA y grupos de fuga.
OOD=1; FPR rechaza ID, FNR acepta OOD. El corpus externo estadístico falta: no se
calculan AUROC/AUPRC con la cebra ilustrativa ni se usa como calibración.

Los ejemplos de defensa se seleccionan determinísticamente **en val**: primer
acierto/error, extremos de cambio en las 45 condiciones predefinidas, vecindario
con más categorías y primer desacuerdo de modelos. Se guarda ruta, hash,
etiqueta, salidas, vecinos y capas/objetivos de Grad-CAM. En la comparación de
mapas entre modelos la clase real ofrece un objetivo común; también se muestran
objetivos predichos distintos, indicando su diferencia. Sin máscaras de verdad
no se calcula calidad de localización ni se interpreta el mapa causalmente.

El notebook autónomo incorpora código y los tres manifiestos originales en un
bundle verificable, sin fotos/modelos. La exportación ZIP conserva selección,
checkpoints, métricas e identidades; el importador verifica hashes y contrato
antes de cargar. El entorno real ejecutado se exporta junto al lock; Colab GPU
no se presenta como ejecutado por la validación local del notebook.
