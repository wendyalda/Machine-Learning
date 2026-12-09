# Protocolo de validación independiente OOD

Estado: **corpus estadístico pendiente**. No hay AUROC/AUPRC de detección OOD
medidas. Los cinco indicadores y el runner están implementados; su calibración
ID no demuestra capacidad para detectar cualquier entrada desconocida.

## Datos que faltan exactamente

`datos/ood_manifest_plantilla.csv` contiene **240 posiciones pendientes**, sin
fuentes ni hashes inventados. Se necesitan diez fotos por categoría y partición:

| Grupo | Categorías externas | Calibración | Evaluación |
|---|---|---:|---:|
| Animales desconocidos | cebra, león, tigre, oso, jirafa, hipopótamo | 60 | 60 |
| Objetos sin animales | automóvil, avión, barco, silla, taza, edificio | 60 | 60 |
| Conocidos ID | Las diez clases originales Animals-10 | val 2.618 | test 2.618 |

Son objetivos de un **piloto balanceado por categorías externas**, no garantía de
potencia estadística. Para conclusiones generales harán falta más fuentes,
sujetos, categorías y un cálculo de tamaño basado en precisión deseada.

Las rutas relativas parten de `datos/`: por ejemplo
`ood/corpus/animal_desconocido/cebra/evaluacion/01.jpg`. El programa
`python -m scripts.preparar_protocolo_ood` reconstruye la plantilla; no debe
sobrescribir un manifiesto ya cumplimentado: guárdelo con otro nombre.

## Fuentes y revisión

Wikimedia Commons permite verificar autor, licencia y versión de cada archivo;
no se presupone una licencia uniforme para todas las fotos. Open Images aporta
metadatos de origen/licencias; hay que comprobar cada foto y revisar contenido
multietiqueta. Fuentes: [reutilización en Commons](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia)
y [Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html).

Para cada imagen registrar `ruta,tipo,categoria,origen,autor,licencia,licencia_url,
grupo_fuga,particion,sha256,revisado_visual`. Usar la página original HTTPS como
origen y URL de licencia verificable; conservar atribución. No admitir fuentes
sin permiso adecuado. Marcar revisión sólo después de abrir la foto y comprobar
que **ningún animal de una clase conocida aparece tampoco en el fondo**.

Separar sujetos, secuencias, capturas de vídeo y duplicados aproximados mediante
`grupo_fuga`, antes de evaluar scores. El validador comprueba grupos disjuntos,
hashes exactos, validez de fotografías y ausencia de contenido ID. La inspección
humana de duplicados aproximados sigue siendo necesaria. Su mínimo técnico de
20 imágenes evaluables por grupo sólo evita métricas sobre casos anecdóticos;
no sustituye los 60+60 del protocolo ni una justificación de tamaño muestral.

La [cebra de Queen Asali](https://commons.wikimedia.org/wiki/File:Common_Zebra.jpg),
CC BY-SA 4.0, fue revisada visualmente. Se conserva como **demostración separada**,
fuera de ambos conjuntos OOD y de todas las métricas estadísticas. Atribución y
hash en `docs/resultados/etapa3/atribucion_cebra.json`. Si se comparten overlays,
atribuir autora, fuente, licencia e indicar superposición/redimensionamiento;
respetar [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Comparación fijada antes de evaluación

Dirección creciente = más atípico. Comparar por separado:

1. `1−max Softmax`.
2. Entropía `−Σ p log p`.
3. Distancia euclidiana mínima a centroides de las clases train en PCA.
4. Distancia euclidiana al vecino train más cercano en PCA.
5. Energía `−logsumexp(z)` con logits reales y temperatura 1.

Cada modelo usa su embedding y PCA ajustado **sólo en train**; CNN conserva el
PCA65 original. Se usan las mismas fotografías para ambos. El preprocesamiento
es Pillow RGB con EXIF y resize TensorFlow bilinear, igual a la interfaz,
tanto en val-ID como en test-ID y OOD. No mezclar con la calibración histórica
del decoder TensorFlow: se conserva como evidencia anterior.

Umbral primario por indicador: cuantil 95% de val-ID, método `higher`, rechazo si
score > umbral. Cuantil 90% sólo señal de advertencia. No elegir umbrales, T,
score ganador ni votación con los resultados de evaluación. OOD-calibración se
reserva para análisis futuros preregistrados; el protocolo primario **no la usa**.
La calibración nueva de interfaz lee únicamente val y referencias train.

## Métricas y ejecución

```bash
uv run python -m scripts.calibrar_interfaz --tipo cnn
uv run python -m scripts.evaluar_ood --manifest datos/ood_manifest_revisado.csv
# Tras activar MobileNetV2 y sus embeddings:
uv run python -m scripts.calibrar_interfaz --tipo mobilenet
uv run python -m scripts.evaluar_ood --manifest datos/ood_manifest_revisado.csv --tipo mobilenet --modelo /ruta/modelo_final.keras
```

El runner rechaza la plantilla pendiente **antes de consultar test**. Presenta
resultados para animales desconocidos, objetos y combinado; **OOD=1** es la
clase positiva. AUROC evalúa ordenación; AUPRC usa average precision y depende
de prevalencia, que se publica. Con 120 OOD y 2.618 ID, la prevalencia OOD del
combinado será 120/2.738≈4,38%; no compararla con un estudio balanceado sin ajuste.

`FPR=FP_ID/N_ID` es rechazo incorrecto de conocidos.
`FNR=FN_OOD/N_OOD` es aceptación incorrecta de desconocidos.
Se exportan ambas tasas, TP/FP/TN/FN, tamaños y hashes. No se define una tasa
sobre población mundial a partir de este piloto. Las ejecuciones finales deben
conservar manifiestos, atribuciones y selección cerrada de cada modelo.
