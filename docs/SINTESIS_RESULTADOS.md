# Síntesis cuantitativa de la segunda etapa

Esta síntesis reutiliza los informes guardados; no vuelve a ajustar modelos.
`python -m scripts.sintetizar_resultados` reconstruye las tablas y el registro de
fuentes bajo `docs/resultados/etapa3`. Las comparaciones de MobileNetV2 se agregan
cuando termina su entrenamiento y queda fijado el candidato por validación.

## Clasificación y dificultad

La CNN reproduce en las 2.618 fotografías test: accuracy **0,648969**, precision
macro **0,624439**, recall macro **0,634387**, F1 macro **0,620914** y F1 ponderado
**0,651593**. La matriz completa coincide con la histórica. La accuracy train es
0,693549 y val 0,674943: existe diferencia entre particiones, pero estas cifras
por sí solas no permiten atribuirla únicamente a sobreajuste.

| Clase | Precision | Recall | F1 | Soporte test |
|---|---:|---:|---:|---:|
| Ardilla | 0,446281 | 0,580645 | 0,504673 | 186 |
| Gato | 0,585938 | 0,449102 | 0,508475 | 167 |
| Vaca | 0,497462 | 0,526882 | 0,511749 | 186 |
| Oveja | 0,466667 | 0,615385 | 0,530806 | 182 |

Los errores dirigidos más frecuentes incluyen Araña→Mariposa (61),
Caballo→Vaca (44), Perro→Caballo (41), Perro→Ardilla (37) y Vaca→Oveja (35).
Los soportes varían: una accuracy global alta no garantiza buena cobertura de
Gato. Araña y Gallina tienen F1 0,782881 y 0,781818, respectivamente.

## Agrupamiento y reducción

Mismas 5.000 identidades **train**, muestra histórica de Ward. Ajuste sin etiquetas;
ARI/NMI/pureza se calculan después. Silhouette usa una muestra de hasta 1.500
asignados y se registra su tamaño. El ruido −1 se excluye de estas métricas; se
publica cobertura para evitar premiar un algoritmo por descartar casos difíciles.

| Espacio | Método | Silhouette | ARI | NMI | Pureza | Cobertura |
|---|---|---:|---:|---:|---:|---:|
| PCA65 | K-Means 10 | 0,122134 | 0,184145 | 0,400513 | 0,479800 | 100% |
| PCA65 | K-Means 7 | 0,161149 | 0,172758 | 0,396771 | 0,486800 | 100% |
| PCA65 | Ward 10 | 0,078186 | 0,228439 | 0,401006 | 0,527000 | 100% |
| PCA65 | DBSCAN ε=3 | 0,046303 | −0,015483 | 0,097786 | 0,271186 | 9,44% |
| PCA65 | DBSCAN ε=5 | 0,506121 | −0,001027 | 0,004132 | 0,207908 | 76,38% |
| PCA65 | HDBSCAN mcs=20 | 0,342268 | −0,006113 | 0,085959 | 0,253644 | 6,86% |
| 256D | K-Means 10 | 0,110115 | 0,182054 | 0,398112 | 0,477800 | 100% |
| 256D | Ward 10 | 0,078958 | 0,170569 | 0,387780 | 0,477200 | 100% |

Para los valores completos y sin redondear, consulte `clustering_cnn.csv`.

Ward en PCA65 tiene mayor ARI/pureza de cobertura completa; K-Means 7 en PCA65
tiene mejor separación interna de esos métodos. DBSCAN ε=5 obtiene silhouette
más alto con sólo dos grupos y ARI cercano a cero: **no equivale a recuperar las
diez categorías**. No hay evidencia de superioridad general de densidad.

PCA65 retiene al menos 95% de varianza de entrenamiento. Ward mejora ARI respecto
a 256D en esta muestra; K-Means cambia poco. Las distancias de espacios distintos
no son directamente comparables: se guardó adicionalmente silhouette de todas
las asignaciones en el mismo PCA65. UMAP sirve para visualización 2D/3D; faltan
estudios de preservación de vecinos y estabilidad para declararlo mejor.

## Robustez

100 fotografías val, semilla 42; baseline accuracy **0,73**, F1 macro **0,684376**.
Las nueve transformaciones usan las mismas identidades y cinco niveles fijados.

| Condición | Accuracy | F1 macro | Cambio de clase |
|---|---:|---:|---:|
| Resolución 0,1 | 0,30 | 0,1557 | 76% |
| Desenfoque radio 5 | 0,31 | 0,1732 | 75% |
| Oclusión área 0,35 | 0,34 | 0,3102 | 59% |
| Ruido σ=40 en RGB 0–255 | 0,36 | 0,3210 | 49% |
| Contraste 1,5 | 0,49 | 0,4827 | 43% |
| Gris completo | 0,54 | 0,4973 | 37% |
| Brillo 0,5 | 0,59 | 0,5193 | 35% |
| JPEG calidad 20 | 0,74 | 0,6763 | 6% |
| Rotación −15° | 0,77 | 0,7226 | 13% |

La CNN es especialmente sensible a perder detalle espacial. Algunas condiciones
mejoran accuracy en esta muestra: no se afirma degradación monótona. Los niveles
no tienen severidad perceptual equivalente; estas observaciones no generalizan
sin intervalos/muestras adicionales. Los tiempos de aquella corrida no son una
comparación controlada de velocidad entre modelos.

## Recuperación visual

300 consultas **val** iguales, galería de 20.943 **train**. Relevancia = misma
etiqueta del dataset, sin validación humana de similitud semántica.

| Representación / distancia | P@10 | Recall@10 | mAP completa | Consulta Top10 media |
|---|---:|---:|---:|---:|
| 256D / coseno | 0,639333 | 0,002877 | 0,449912 | 26,65 ms |
| 256D / euclidiana | 0,599667 | 0,002666 | 0,349799 | 15,02 ms |
| PCA65 / coseno | 0,624667 | 0,002786 | 0,438039 | 8,53 ms |
| PCA65 / euclidiana | 0,597000 | 0,002630 | 0,355440 | 5,25 ms |

El recall es bajo porque hay muchos relevantes y sólo se recuperan diez. AP@K
usa como denominador **todos** los relevantes de la galería; mAP completa ordena
los 20.943 candidatos. Nunca se sustituye mAP por AP@10 truncada.

Coseno 256D ofrece la mayor media de estas cuatro condiciones. La diferencia
P@10 frente a PCA65 es 0,014667, IC95 bootstrap pareado
[−0,000333; 0,029333]: no respalda una ventaja concluyente en P@10. La diferencia
mAP coseno 0,011873 tiene IC [0,005142; 0,019429], exploratorio, sobre las mismas
300 consultas y sin corrección por comparaciones múltiples. PCA reduce memoria
y tiempo de consulta con una pérdida pequeña en las medias observadas.

## Alcance de las conclusiones

Respaldado: compatibilidad histórica, correspondencia exacta de identidades,
resultados en las cohortes indicadas, fragilidad a detalle/oclusiones y utilidad
de vecinos para inspeccionar errores. Pendiente: detección OOD con corpus
independiente, generalización fuera de Animals-10, semillas de entrenamiento
adicionales, revisión de duplicados aproximados y calidad causal/localización
cuantitativa de Grad-CAM. Ni mapas visuales ni scores Softmax acreditan estos
últimos puntos.

## Evidencia nueva de la tercera etapa

MobileNetV2 con ImageNet, once épocas congeladas y cinco de fine-tuning,
seleccionada con val_loss antes de test, obtiene **accuracy 0,945378 y F1 macro
0,938917** en las mismas 2.618 test. La diferencia de accuracy es **+29,6409
puntos porcentuales** respecto a CNN. Corrige 806 errores de CNN, introduce
30 errores donde CNN acertaba, ambas aciertan en 1.669 y ambas fallan en 113.
El contraste exacto de McNemar y las predicciones pareadas se conservan; una
corrida no estima variabilidad entre semillas ni elimina correlación entre fotos.

Las diez clases mejoran F1. Vaca queda como la más difícil de MobileNetV2
(F1 **0,866310**, recall **0,870968**), seguida de Oveja (F1 **0,900270**).
Gato pasa de F1 0,508475 a **0,926829**. La mejora observada incluye transferencia
de conocimiento de ImageNet; no es una comparación causal aislada de arquitecturas.

El coste aumenta: **2.588.490 vs 1.423.306 parámetros**, 23.149.499 vs
17.134.490 bytes de archivo Keras. Pesos sin contenedor/optimizador:
10.353.960 vs 5.693.224 bytes. En el proceso pareado CPU, mediana de inferencia
batch1 con tensor preparado: **10,941 ms MobileNetV2 vs 5,215 ms CNN**, cien
fotos iguales y cinco calentamientos. Es una mejora de calidad con mayor coste
local, sin extrapolar a GPU ni a un servicio concurrente.

En las mismas **100 test**, baseline **0,94 MobileNetV2 / 0,62 CNN**. Con oclusión
central 35%, accuracy **0,51 / 0,21**; desenfoque5 **0,58 / 0,27**; ruido40
**0,67 / 0,35**; resolución0,1 **0,59 / 0,27**. La alternativa conserva mejor
rendimiento en estas condiciones, pero sigue perdiendo muchos aciertos ante
perturbaciones fuertes. No se considera un sistema robusto por resolver todas
las condiciones ni se generaliza desde cien fotografías.

Agrupamiento en las mismas **5.000 train**: Ward sobre PCA103 MobileNetV2
(95,0629% de varianza train) obtiene **ARI 0,857344**, silhouette **0,311863** y
pureza **0,9224**, cobertura completa; CNN/PCA65 ARI **0,228439**. HDBSCAN
Mobile/PCA103 obtiene ARI **0,988118** sobre sólo **38,46%** asignados: no se
presenta como superior sobre toda la muestra. DBSCAN ε3/5 deja **100% ruido** en
ambos espacios Mobile probados: los radios no son equivalentes entre embeddings
de escala diferente. Se conserva ese resultado, sin ajustar parámetros con test.

La recuperación final y sus intervalos pareados, los informes completos y
figuras exportables están en [COMPARACION_MODELOS](COMPARACION_MODELOS.md).
Agrupamiento continúa siendo análisis train y los casos de defensa se eligen
ilustrativamente en val; ambos se distinguen de las evaluaciones test finales.
