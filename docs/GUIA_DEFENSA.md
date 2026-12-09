# Guía de defensa

## Recorrido con el corpus recuperado

1. Inicio: título académico, pregunta integradora y resultados históricos.
2. Espacio de características: PCA2D/3D, clases, K-Means y composición calculada.
3. Comparar agrupamientos: misma muestra train, mostrar ruido y cobertura.
4. Similitud: consulta val sobre galería train, ranking y Precision@K.
5. Subir una foto propia: clasificación y Grad-CAM de dos clases.
6. Robustez: brillo/oclusión/ruido, comparación de probabilidades y mapas.
7. Diagnóstico: revisar coincidencia con vecinos y estabilidad sin atribuir causas.
8. Resultados: mostrar muestra, hashes, parámetros y limitaciones de la ejecución.

No atribuya una etiqueta real a una foto subida sin verificarla. Si no hay fotos
del dataset, explique que el ranking opera sobre vectores y muestra sus identidades.

## Preguntas probables

**¿Cuál es el aporte propio si Grad-CAM y UMAP ya existen?**
La integración y el diseño de experimentos que conectan clasificación,
representación, agrupamiento, vecindario y estabilidad; reglas medibles de
diagnóstico y trazabilidad. Los algoritmos están atribuidos a sus autores.

**¿El sistema es completamente no supervisado?**
No. La representación histórica proviene de una CNN entrenada con etiquetas.
Los algoritmos posteriores agrupan esa representación sin usar etiquetas para
su ajuste; las etiquetas sí sirven para evaluar ARI, NMI y pureza.

**¿Por qué no es correcto mostrar 67,07% como accuracy?**
Ese valor estaba escrito manualmente en la UI. Los artefactos del informe
registran 64,8969%. Precisión macro, ponderada y accuracy miden cosas distintas.

**¿Un cluster debe coincidir con una especie?**
No. Un grupo puede recoger textura, fondo, postura o estructura del embedding.
La composición es una observación, no una explicación causal ni taxonomía.

**¿Un silhouette mayor demuestra una mejora?**
No por sí solo. Deben coincidir observaciones, representación, distancia y
protocolo; con densidad también hay que revisar cobertura. Sobre 5.000 train,
DBSCAN eps=5 en PCA65 dio silhouette 0,506121, descartó 23,62% y casi no
coincidió con las clases (ARI=−0,001027). La cifra de etapa 1 era otra muestra.

**¿HDBSCAN falló?**
En etapa 1 marcó las 1.500 filas como ruido; en las 5.000 PCA65 de etapa 2
formó dos grupos y rechazó 93,14%. Ninguna corrida demuestra inutilidad
universal. Muestra, espacio y parámetros modifican la densidad observada.

**¿Por qué no asignar imágenes nuevas a Ward?**
Ward construye una jerarquía sobre las observaciones ajustadas, sin predict
estándar. Aquí se limita a análisis transductivo; un proxy por centroides sería
otro procedimiento y habría que nombrarlo y validarlo por separado.

**¿Grad-CAM localiza al animal de forma exacta?**
No. Resalta evidencia espacial aproximada para un logit. Puede destacar fondo,
ser difuso o no tener activaciones positivas. No es segmentación.

**¿Softmax 99% significa 99% de probabilidad de acertar?**
No necesariamente. Puede haber sobreconfianza y entradas ajenas a las clases.
Se necesitan calibración y evaluación independiente para interpretar incertidumbre.

**¿Los umbrales geométricos validan OOD?**
Se calibraron distancias y scores Softmax/entropía/energía en val-ID. Eso controla empíricamente
rechazo de conocidos; no mide detección de desconocidos. Test-ID sí existe;
falta el corpus OOD independiente para AUROC/AUPRC y tasas de aceptación OOD.

**¿Cuál es el resultado nuevo más concreto?**
En 300 consultas val pareadas: P@10 coseno 0,6393 en 256D y 0,6247 en PCA65;
mAP completa 0,4499 y 0,4380. El IC exploratorio de la diferencia P@10 incluye
cero; no se afirma superioridad general. Además se reprodujo exactamente la
matriz de confusión original desde las fotografías.

**¿Por qué Recall@10 y AP@10 son pequeños?**
Hay miles de relevantes en la galería y sólo se recuperan diez. Recall y AP
truncada dividen por todos los relevantes; no se cambia el denominador para
hacer más vistosas las cifras.

**¿MobileNetV2 mejora los resultados?**
Sí, en la evaluación final de una corrida: accuracy 94,5378% y F1 macro
93,8917%, frente a 64,8969% y 62,0914% de CNN sobre las mismas 2.618 test.
La selección se cerró antes con val_loss. El resultado compara también
transferencia ImageNet; no permite atribuir toda la diferencia a arquitectura
ni afirmar generalización fuera de este dataset.

**¿Cómo evitan fuga de datos?**
Manifiestos disjuntos, ajustes train, selección/calibración val y test reservado.
Galería train y consultas val/test. UMAP de visualización ajustado sólo con train.
Las nuevas ejecuciones registran las identidades y el espacio utilizado.

## Antes de una demostración

Ejecutar pruebas, iniciar Streamlit desde la raíz y preparar fotos locales.
No prometer fotografías del ranking si falta el corpus. Mostrar tanto los
casos exitosos como cambios de clase o resultados sin clúster. Distinguir
siempre histórico, reproducción técnica y experimento nuevo.

**¿Por qué el Ward nuevo tiene otro Silhouette si usa las mismas fotos?**
La reproducción histórica mide las 5.000 filas. La exploración nueva estima
Silhouette en 1.500 para ahorrar coste y lo etiqueta; ARI/NMI usan todos los
asignados. No se intercambian ambos valores como si fueran el mismo cálculo.

**¿Se necesita una GPU para continuar?**
La corrida completa terminó en CPU: 37,38 minutos de fit para once épocas
congeladas y cinco de fine-tuning; máximo de memoria observado 2,24 GiB.
El benchmark era una estimación de pasos sin IO/validación. Colab GPU sigue
como alternativa mediante el notebook autónomo, sin tiempo remoto medido.

## Casos reproducibles de la tercera etapa

Iniciar `uv run streamlit run app.py`, activar **Usar un caso de defensa** en la
barra lateral y elegir el identificador. Dejar vacío el cargador: una foto
subida tiene prioridad. Cambiar de página conserva el caso. Las rutas exactas,
SHA, salidas, vecinos y mapas están en
`docs/resultados/etapa3/casos_defensa.json`; los overlays se guardan en la
carpeta local indicada, sin sustituir fotos ni modelos originales.

| Caso | Hecho observado con CNN | Qué demuestra |
|---|---|---|
| correcta | Dos perros; predice Perro, Softmax 0,5195 | Acierto con confianza moderada |
| incorrecta / gradcam | Perro; predice Gallina, Softmax 0,2957 | Error real y mapas para Perro/Gallina |
| sensible | Vaca; predice Elefante; cambia 27/45 condiciones (60%) | Fragilidad del mismo ejemplo bajo perturbaciones fijadas |
| estable | Gallina; predice Gallina, Softmax 0,9998; cambia 0/45 | Estabilidad en este conjunto de condiciones, no garantía universal |
| vecinos_mixtos | Elefante; predice Oveja; seis clases entre ocho vecinos | Representación local heterogénea |
| desconocida_experimental | Cebra; predice Oveja, Softmax 0,6651 | Caso negativo para scores de desconocidos |

Se revisaron visualmente estos cuatro primeros ejemplos y sus superposiciones.
El perro del caso incorrecto presenta activaciones en el animal para la clase
real y para la errónea: un mapa que parece localizado **puede acompañar un
error**. La vaca también presenta respuestas sobre regiones del animal bajo
objetivos distintos. Sin segmentaciones de referencia no se calcula IoU ni se
afirma que Grad-CAM haya identificado la causa del error.

La cebra es un caso especialmente útil para discutir límites: **los cinco
indicadores CNN quedaron en la zona compatible ID**, aunque su categoría no
existe en el clasificador. No se oculta ni se cambia el umbral después de verla.
Es una sola foto ilustrativa, excluida del corpus estadístico. No equivale a una
tasa de fallos OOD ni autoriza inventar AUROC/AUPRC.

Atribución: [Common Zebra, Queen Asali](https://commons.wikimedia.org/wiki/File:Common_Zebra.jpg),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). El archivo
original se conserva; las superposiciones de Grad-CAM son modificaciones.
Metadatos completos en `docs/resultados/etapa3/atribucion_cebra.json`.

Los casos se seleccionaron en **validación**, deliberadamente por comportamiento.
No permiten estimar porcentajes poblacionales. Tras activar el modelo alternativo,
el generador añade el primer desacuerdo real dentro de la misma muestra val y
mapas para ambos modelos, con la clase real como objetivo común.

En la corrida final MobileNetV2 corrige los casos reales `incorrecta`, `sensible`
y `vecinos_mixtos`: Perro, Vaca y Elefante respectivamente. `desacuerdo_modelos`
y `mobile_corrige_cnn` conservan el primer desacuerdo val. En el test completo
hay también 30 casos donde CNN acertó y MobileNetV2 falló: la mejora agregada no
es universal para cada fotografía.

En la cebra, MobileNetV2 predice Gato con máxima probabilidad ≈0,2782. Los tres
scores probabilísticos señalan posible OOD; las dos distancias siguen compatibles.
Mostrar esa discrepancia entre indicadores, sin inventar una regla de votación.
Una sola foto no valida a MobileNetV2 como detector OOD.
