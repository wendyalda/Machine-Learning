# Comparación real CNN y MobileNetV2

Mismas 2.618 identidades test originales. Selección MobileNetV2 cerrada por val_loss antes de test; CNN conservada.

| tipo | Accuracy | Precision_macro | Recall_macro | F1_macro | Precision_ponderada | F1_ponderado | Loss | parametros | bytes_modelo | bytes_tensores_pesos | inferencia_ms_mediana |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | 0.648969 | 0.624439 | 0.634387 | 0.620914 | 0.670612 | 0.651593 | 1.021619 | 1423306 | 17134490 | 5693224 | 5.214849 |
| mobilenet | 0.945378 | 0.938823 | 0.939266 | 0.938917 | 0.945961 | 0.945567 | 0.185972 | 2588490 | 23149499 | 10353960 | 10.940772 |

Los tamaños .keras incluyen el estado serializado del entrenamiento; los bytes de tensores de pesos permiten distinguir ese coste. Latencia en el mismo proceso CPU, tensor preparado, cinco warmups, cien fotos iguales; no incluye IO y no es benchmark GPU.

## Por clase

| clase | F1_CNN | precision | recall | F1_Mobile | support | delta_F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Perro | 0.646512 | 0.950515 | 0.946612 | 0.948560 | 487.000000 | 0.302048 |
| Caballo | 0.615686 | 0.904059 | 0.935115 | 0.919325 | 262.000000 | 0.303638 |
| Elefante | 0.613333 | 0.971831 | 0.951724 | 0.961672 | 145.000000 | 0.348339 |
| Mariposa | 0.713208 | 0.952830 | 0.957346 | 0.955083 | 211.000000 | 0.241875 |
| Gallina | 0.781818 | 0.993377 | 0.967742 | 0.980392 | 310.000000 | 0.198574 |
| Gato | 0.508475 | 0.944099 | 0.910180 | 0.926829 | 167.000000 | 0.418355 |
| Vaca | 0.511749 | 0.861702 | 0.870968 | 0.866310 | 186.000000 | 0.354561 |
| Oveja | 0.530806 | 0.883598 | 0.917582 | 0.900270 | 182.000000 | 0.369464 |
| Araña | 0.782881 | 0.979123 | 0.973029 | 0.976067 | 482.000000 | 0.193186 |
| Ardilla | 0.504673 | 0.947090 | 0.962366 | 0.954667 | 186.000000 | 0.449994 |

Matrices completas, historiales, selección, tiempos y parámetros bajo `resultados/etapa3/`. Diferencias pareadas en `comparacion_modelos/comparacion_pareada.json`. Una corrida por modelo; no se atribuye causalmente la mejora a arquitectura aislada de ImageNet.

Entrenamiento CPU observado: 37.38 minutos de fit, incluida validación/callbacks. Fases: {'historial_congelado': 11, 'historial_fine_tuning': 5}. No se midió Colab; el notebook autónomo usa este pipeline y permite ejecutarlo allí.

## Robustez de evaluación final

Mismas cien test y 45 condiciones predefinidas, preprocesamiento UI. Tabla completa en `resultados/etapa3/robustez_comparada.csv`; selección cerrada antes de esta evaluación, sin reajuste posterior.

| transformacion | nivel | accuracy_cnn | accuracy_mobile | f1_macro_cnn | f1_macro_mobile | tasa_cambio_cnn | tasa_cambio_mobile |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Brillo | 0.500000 | 0.560000 | 0.930000 | 0.537918 | 0.920181 | 0.280000 | 0.050000 |
| Contraste | 1.500000 | 0.420000 | 0.950000 | 0.379617 | 0.952567 | 0.430000 | 0.020000 |
| Rotación | -15.000000 | 0.550000 | 0.950000 | 0.515859 | 0.951096 | 0.160000 | 0.030000 |
| Desenfoque | 5.000000 | 0.270000 | 0.580000 | 0.172263 | 0.478033 | 0.720000 | 0.420000 |
| Ruido gaussiano | 40.000000 | 0.350000 | 0.670000 | 0.313463 | 0.631306 | 0.460000 | 0.320000 |
| Compresión JPEG | 20.000000 | 0.630000 | 0.960000 | 0.621711 | 0.960759 | 0.030000 | 0.040000 |
| Oclusión | 0.350000 | 0.210000 | 0.510000 | 0.177958 | 0.487547 | 0.780000 | 0.500000 |
| Escala de grises | 1.000000 | 0.500000 | 0.860000 | 0.459945 | 0.831357 | 0.330000 | 0.130000 |
| Resolución | 0.100000 | 0.270000 | 0.590000 | 0.183318 | 0.491455 | 0.710000 | 0.390000 |

## Recuperación final y agrupamiento de desarrollo

Mismas 300 test contra 20.943 train; relevancia por clase. mAP completa separada de AP@10 truncada. Los tiempos de recuperación de corridas distintas son descriptivos y no establecen una aceleración controlada.

| modelo | espacio | metrica | k | precision_at_k | recall_at_k | mAP_at_k_truncada |
| --- | --- | --- | --- | --- | --- | --- |
| cnn | Embedding256 | cosine | 10 | 0.608333 | 0.002705 | 0.002331 |
| cnn | Embedding256 | euclidean | 10 | 0.569000 | 0.002484 | 0.002075 |
| cnn | PCA65 | cosine | 10 | 0.601000 | 0.002645 | 0.002235 |
| cnn | PCA65 | euclidean | 10 | 0.573333 | 0.002501 | 0.002081 |
| cnn | Embedding256 | cosine | 20943 | 0.122597 | 1.000000 | 0.435061 |
| cnn | Embedding256 | euclidean | 20943 | 0.122597 | 1.000000 | 0.342150 |
| cnn | PCA65 | cosine | 20943 | 0.122597 | 1.000000 | 0.422087 |
| cnn | PCA65 | euclidean | 20943 | 0.122597 | 1.000000 | 0.346662 |
| mobilenet | Embedding256 | cosine | 10 | 0.934333 | 0.004329 | 0.004292 |
| mobilenet | Embedding256 | euclidean | 10 | 0.931667 | 0.004305 | 0.004235 |
| mobilenet | PCA103 | cosine | 10 | 0.933667 | 0.004324 | 0.004264 |
| mobilenet | PCA103 | euclidean | 10 | 0.932333 | 0.004304 | 0.004235 |
| mobilenet | Embedding256 | cosine | 20943 | 0.122597 | 1.000000 | 0.890667 |
| mobilenet | Embedding256 | euclidean | 20943 | 0.122597 | 1.000000 | 0.816346 |
| mobilenet | PCA103 | cosine | 20943 | 0.122597 | 1.000000 | 0.888979 |
| mobilenet | PCA103 | euclidean | 20943 | 0.122597 | 1.000000 | 0.819638 |

Comparaciones bootstrap pareadas de embeddings 256D en `bootstrap_recuperacion_modelos.json`: exploratorias sin corrección múltiple.

Agrupamiento ajustado sin etiquetas en idénticas 5.000 train históricas de Ward; etiquetas sólo para evaluación. PCA propio conserva 95% de varianza train. Métricas geométricas entre espacios se interpretan con cuidado; se guarda también PCA65 histórico común para las asignaciones de ambos modelos. Eps fijo no es óptimo universal.

| espacio | algoritmo | parametros | grupos | cobertura | silhouette | ARI | NMI | pureza |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mobilenet:pca:103D, euclidiano sin escalado adicional | K-Means | {'k': 10} | 10 | 1.000000 | 0.307357 | 0.846031 | 0.851813 | 0.912800 |
| mobilenet:pca:103D, euclidiano sin escalado adicional | K-Means | {'k': 7} | 7 | 1.000000 | 0.278215 | 0.773326 | 0.815292 | 0.782800 |
| mobilenet:pca:103D, euclidiano sin escalado adicional | Ward | {'k': 10} | 10 | 1.000000 | 0.311863 | 0.857344 | 0.862238 | 0.922400 |
| mobilenet:pca:103D, euclidiano sin escalado adicional | DBSCAN | {'eps': 3.0} | 0 | 0.000000 | — | — | — | — |
| mobilenet:pca:103D, euclidiano sin escalado adicional | DBSCAN | {'eps': 5.0} | 0 | 0.000000 | — | — | — | — |
| mobilenet:pca:103D, euclidiano sin escalado adicional | HDBSCAN | {'min_cluster_size': 20} | 13 | 0.384600 | 0.507655 | 0.988118 | 0.975888 | 0.999480 |
| mobilenet:original:256D, euclidiano sin escalado adicional | K-Means | {'k': 10} | 10 | 1.000000 | 0.284361 | 0.846788 | 0.852299 | 0.913200 |
| mobilenet:original:256D, euclidiano sin escalado adicional | K-Means | {'k': 7} | 7 | 1.000000 | 0.254367 | 0.774435 | 0.810387 | 0.780800 |
| mobilenet:original:256D, euclidiano sin escalado adicional | Ward | {'k': 10} | 10 | 1.000000 | 0.293143 | 0.846629 | 0.867659 | 0.925800 |
| mobilenet:original:256D, euclidiano sin escalado adicional | DBSCAN | {'eps': 3.0} | 0 | 0.000000 | — | — | — | — |
| mobilenet:original:256D, euclidiano sin escalado adicional | DBSCAN | {'eps': 5.0} | 0 | 0.000000 | — | — | — | — |
| mobilenet:original:256D, euclidiano sin escalado adicional | HDBSCAN | {'min_cluster_size': 20} | 11 | 0.402000 | 0.461229 | 0.928058 | 0.935049 | 0.946269 |

Ruido excluido de métricas, con cobertura explícita. Ward/HDBSCAN son transductivos; no se les atribuye predict. Grad-CAM y desacuerdos están en los casos ilustrativos de la guía de defensa; no hay métrica de localización sin máscaras. Detección OOD sigue pendiente del corpus de `PROTOCOLO_OOD.md`.
