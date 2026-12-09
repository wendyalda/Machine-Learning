# AnimalLens AI — Laboratorio de inteligencia visual

**Universidad Mayor de San Simón · Grupo 8 · Ciencia de Datos y Machine Learning**

Título académico: **Clasificación y agrupación de imágenes de animales mediante
redes neuronales convolucionales y aprendizaje no supervisado.**

Plataforma experimental local en español que relaciona clasificación, calidad de
las representaciones, agrupamiento, similitud y estabilidad. El aporte propio es
su integración y protocolo experimental; los algoritmos utilizados tienen
autores y referencias identificados.

## Instalación reproducible

Se trabaja en `mejoras-machine-learning`. Requiere [uv](https://docs.astral.sh/uv/)
y Python 3.12; uv puede gestionar ese intérprete sin permisos de administrador.

```bash
git switch mejoras-machine-learning
uv sync --locked
uv run streamlit run app.py
```

Abra la dirección local que imprime Streamlit. El tema claro/oscuro se elige
en Configuración → Apariencia. No se usan fuentes ni imágenes remotas.
`uv.lock` fija las dependencias transitivas. `requerimientos.txt` es una
exportación del lock para instalaciones con pip en Python 3.12.

Las aplicaciones originales continúan disponibles:

```bash
uv run streamlit run app_supervisado.py
uv run streamlit run app_no_supervisado.py
```

La CNN recuperada se coloca en `modelos/modelo_cnn_animales.keras`. No está
incluida en Git por su tamaño. Los PCA/K-Means/Ward históricos están versionados.
Se utiliza scikit-learn **1.6.1**, coincidente con su serialización; no actualice
esa dependencia aisladamente. Los modelos Joblib deben provenir de una fuente
local de confianza.

## Recursos y disponibilidad

| Funcionalidad | Estado en este entorno |
|---|---|
| CNN, probabilidades, embeddings y Grad-CAM | Operativos con una foto subida |
| Nueve perturbaciones y curvas de sensibilidad | Operativas; evaluación etiquetada requiere fotos de val/test |
| PCA/K-Means y Ward históricos | Artefactos/tablas disponibles |
| DBSCAN, HDBSCAN y comparación en PCA65 | Operativos sobre datos existentes |
| Explorador PCA/UMAP 2D/3D | Operativo; UMAP opcional en CPU |
| Búsqueda de vecinos y métricas de recuperación | Operativas en 256D/PCA65, fotos del ranking disponibles |
| Incertidumbre y distancias calibradas | Softmax/entropía/energía y geometría calibrados en val-ID; OOD final pendiente |
| Detector OOD evaluado con desconocidos | Pendiente de corpus independiente |
| MobileNetV2 | Entrenada en CPU; test accuracy 94,54%, F1 macro 93,89%; activa en la interfaz |
| Comparación de embeddings originales y PCA | Regenerados y verificados 26.179×256; experimentos comparativos ejecutados |
| Diagnóstico integrado | Operativo con CNN, PCA, vecinos y perturbaciones |

Animals-10 se recuperó del ZIP local verificado por SHA-256, MD5 y CRC,
sin volver a descargarlo. Está en `datos/animals10/raw-img` (ignorado por Git).
Las 26.179 fotos corresponden a las particiones originales: train 20.943,
val 2.618 y test 2.618. No hay faltantes, corruptas ni duplicados exactos.

Para reproducir desde una copia del repositorio con el ZIP original disponible:

```bash
uv run python -m scripts.preparar_dataset --zip /ruta/Animals-10.zip
uv run python -m scripts.extraer_embeddings --pca-original --activar
```

La configuración local usa rutas relativas en `datos/recursos_locales.json`
(ignorado), y detecta automáticamente el corpus. Para otra ubicación:

```bash
export ANIMALLENS_DATASET="/ruta/Animals-10/raw-img"
```

En PowerShell: `$env:ANIMALLENS_DATASET = 'C:\datos\Animals-10\raw-img'`.
Las etiquetas mantienen el orden cane, cavallo, elefante, farfalla, gallina,
gatto, mucca, pecora, ragno y scoiattolo.

## Resultados y reproducción

Accuracy histórica de prueba: **64,90%**; precisión macro **62,44%**;
recall macro **63,44%**; F1 macro **62,09%**; precisión ponderada **67,06%**;
F1 ponderado **65,16%**; loss **1,0216**. Son resultados del informe original.
La etapa 2 reprodujo exactamente accuracy, macros, ponderadas y matriz de
confusión desde las fotos; la pérdida sólo difiere 2,38e-7. Las aplicaciones
distinguen históricos y reproducciones.

```bash
uv run python -m scripts.auditar
uv run python -m scripts.experimentos_features --muestra 1500 --consultas 100 --umap
uv run pytest -q
uv run ty check app.py app_pages modulos scripts app_supervisado.py app_no_supervisado.py
```

Cada ejecución escribe una carpeta nueva en `experimentos/` con versiones,
identidades, parámetros y resultados. No sobrescribe modelos originales. El
primer experimento de recuperación obtuvo Precision@10=0,635 en 100 consultas
de validación. La etapa 2 comparó 300 consultas pareadas: P@10 coseno 0,6393
en 256D y 0,6247 en PCA65; mAP completa 0,4499 y 0,4380. No son accuracy de
clasificación ni una prueba de superioridad general. Consulte
[EXPERIMENTOS](docs/EXPERIMENTOS.md) para las condiciones y resultados adversos.

## MobileNetV2 entrenada y evaluación

La corrida completa local terminó: once épocas congeladas por EarlyStopping y
cinco de fine-tuning, selección por validación antes de test, **37,38 minutos**
de fit en CPU. Las 52 BatchNormalization quedaron congeladas. Test final:
accuracy **94,5378%**, F1 macro **93,8917%**, frente a **64,8969% / 62,0914%**
de la CNN en las mismas 2.618 fotos. Es una comparación de una corrida con
transferencia ImageNet; no aísla arquitectura de preentrenamiento ni demuestra
generalización a otros dominios.

El modelo está en `experimentos/mobilenet_etapa3_cpu/mobilenetv2_animales.keras`
y los nuevos embeddings en `experimentos/etapa3_embeddings_mobilenet`. Se
activaron mediante la configuración local, conservando la CNN original.
Consulte [comparación completa](docs/COMPARACION_MODELOS.md),
[síntesis previa](docs/SINTESIS_RESULTADOS.md) y [experimentos](docs/EXPERIMENTOS.md).
No hace falta volver a entrenar para usar los resultados locales.

Para una nueva corrida o reproducir en otro equipo:

```bash
# Sólo train y val. Puede descargar pesos ImageNet oficiales de Keras.
uv run python -m scripts.entrenar_mobilenet --epochs 20 --fine-tune 20 --fine-epochs 5

# Sustituya RUTA_RUN por el directorio de SU ejecución terminada.
uv run python -m scripts.evaluar_modelo --modelo RUTA_RUN/mobilenetv2_animales.keras --tipo mobilenet --split val
uv run python -m scripts.extraer_embeddings --modelo RUTA_RUN/mobilenetv2_animales.keras --tipo mobilenet

# Evaluación final: sólo después de cerrar la selección con validación.
uv run python -m scripts.evaluar_modelo --tipo cnn --split test
uv run python -m scripts.evaluar_modelo --modelo RUTA_RUN/mobilenetv2_animales.keras --tipo mobilenet --split test

uv run python -m scripts.robustez_dataset --split val --n 100 --transformacion Brillo
uv run python -m scripts.evaluar_ood --manifest /ruta/corpus_ood.csv
```

Para usar el modelo alternativo y las nuevas representaciones en la interfaz:

```bash
export ANIMALLENS_MOBILENET="/ruta/ejecucion/mobilenetv2_animales.keras"
export ANIMALLENS_EMBEDDINGS_MOBILENET="/ruta/ejecucion_embeddings_mobilenet"
# Opcional: extracción nueva de la CNN para comparar embeddings vs PCA.
export ANIMALLENS_EMBEDDINGS_CNN="/ruta/ejecucion_embeddings_cnn"
uv run streamlit run app.py
```

Reinicie Streamlit después de cambiar modelos o directorios para invalidar las
cachés. No copie MobileNet sobre la CNN histórica. La interfaz verifica la huella
del modelo al ubicar una imagen en representaciones nuevas.

CPU es la opción predeterminada (4 hilos intraop y 2 interop de TensorFlow).
Para GPU opcional, establezca `CUDA_VISIBLE_DEVICES=0` **antes** de iniciar el
proceso. El nuevo [notebook autónomo MobileNetV2](codigo/AnimalLens_MobileNetV2_autonomo.ipynb)
incorpora código y particiones originales; no necesita clonar ni subir el
repositorio. Una sola celda configura dispositivo, persistencia y opciones.
Verifica dataset y categorías, entrena por fases, selecciona con val, evalúa test
y exporta modelo, checkpoints, historiales, métricas y embeddings en un ZIP con
hashes. Al reejecutar recupera el último checkpoint y estado de callbacks.

```bash
uv run python -m scripts.importar_resultados --zip /ruta/AnimalLens_resultados.zip --activar
```

La importación valida hashes, categorías y particiones antes de cargar el
modelo y crea una carpeta nueva. Reinicie Streamlit al activar. El notebook
anterior [AnimalLens_Colab](codigo/AnimalLens_Colab.ipynb) se conserva. El nuevo
se validó localmente (sintaxis, bundle y particiones autónomas); su sesión GPU
remota aún no se ha ejecutado.

## Documentación

- [Auditoría inicial](docs/AUDITORIA_INICIAL.md), [inventario original](docs/INVENTARIO_ORIGINAL.json)
  y [recursos recuperados](docs/INVENTARIO_RECURSOS.md).
- [Arquitectura](docs/ARQUITECTURA.md) y [metodología](docs/METODOLOGIA.md).
- [Experimentos reales](docs/EXPERIMENTOS.md) y [estado para continuar](docs/ESTADO_DESARROLLO.md).
- [Aporte propio](docs/APORTE_ORIGINAL.md), [guía de defensa](docs/GUIA_DEFENSA.md)
  y [referencias](docs/REFERENCIAS.md).
- [Síntesis cuantitativa](docs/SINTESIS_RESULTADOS.md), [auditoría científica](docs/AUDITORIA_CIENTIFICA.md)
  y [protocolo OOD y fotos pendientes](docs/PROTOCOLO_OOD.md).

Verificación final de etapa3: **49 pruebas aprobadas, ninguna omitida**, diez
páginas verificadas en servidor real, Ty/compileall correctos. En la barra lateral
puede elegir un caso de defensa o conservar una foto entre páginas; el botón
Quitar fotografía permite volver al caso seleccionado.

Resultados reales exportados e importados de prueba:
`experimentos/AnimalLens_resultados_CPU_99aba8b899bc.zip` (35 archivos).
Figuras para informe/defensa: [clasificación y robustez](docs/resultados/etapa3/clasificacion_robustez.png)
y [matrices comparadas](docs/resultados/etapa3/matrices_comparadas.pdf).
La evaluación estadística OOD sigue pendiente del corpus externo; véase su
[protocolo y lista exacta de fotografías](docs/PROTOCOLO_OOD.md).
