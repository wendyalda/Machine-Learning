# Estado de desarrollo — etapa 2 completada

Fecha local: 8 de diciembre de 2026, America/La_Paz. Las carpetas de ejecución
usan UTC (`20261209` corresponde todavía al 8 de diciembre en Bolivia).

Rama: `mejoras-machine-learning`, base `5385671`. Cambios locales sin commit,
push ni merge. Main no se modificó. La CNN, los cuatro Joblib, CSV históricos,
tres notebooks iniciales y el borrador del usuario `modulos/gradcacm.py` se
conservaron. La etapa 1 está archivada en [historial/ESTADO_ETAPA1.md](historial/ESTADO_ETAPA1.md).

## Entrega de la segunda etapa

| Solicitud | Resultado real |
|---|---|
| Integridad del dataset | ZIP local 614087302 bytes, SHA/MD5 verificados con Drive, CRC correcto; extracción exclusiva y segura |
| Particiones originales | 20.943 train, 2.618 val y 2.618 test; cero faltantes, corruptas, etiquetas erróneas, archivos sin referencia o duplicados exactos |
| Embeddings originales | 26.179×256 desde `dense_2`, lotes de 32 en CPU, 48,71 s; matrices incrementales y metadatos/hashes/versiones guardados |
| Compatibilidad PCA/clustering | Error máximo PCA 7,91e-6; ambos K-Means coinciden al 100% en todos los splits; PCA original conservado |
| Métricas históricas | Accuracy/macros/ponderadas y matriz de confusión idénticas; delta loss -2,38e-7. Once registros clustering reproducidos con Silhouette máximo 10.000 |
| Funciones con fotografías | Dataset descubierto automáticamente; ranking muestra fotos; consulta renombrada se excluye por SHA; Grad-CAM y diagnóstico con imágenes reales probados |
| Prueba antes omitida | Ejecutada y aprobada con la primera fotografía real de validación |
| Robustez | Nueve perturbaciones × cinco niveles en idénticas 100 imágenes val; CSV, tiempos, accuracy, F1, cambios, confianza y Grad-CAM antes/después |
| Recuperación | 300 consultas val, galería train completa; 256D/PCA65, coseno/euclidiana, K=5/10/20 y mAP del ranking completo |
| Agrupamiento comparativo | Misma muestra Ward de 5.000 train, dos representaciones, K-Means/Ward/DBSCAN/HDBSCAN; cobertura/ruido/tamaños y métricas adicionales en espacio común PCA65 |
| MobileNetV2 preparada | ImageNet oficial descargado; entrenamiento, fine-tuning, BN congelada, callbacks y guardado/recarga validados en muestra. No es candidato entrenado final |
| CPU frente a Colab | Ryzen 7 4800H: lote 32 mediano 0,1204 s congelado y 0,1453 s fine-tuning; pico 2.142 MiB. CPU viable; Colab GPU no medido |
| Documentación | Inventario de 40 recursos, notebooks canónicos preservados y copias sin salidas, reportes pequeños y metodología actualizados |
| Pruebas | **37 aprobadas, ninguna omitida**; ty y compileall correctos. Tres FutureWarning de UMAP/sklearn conocidos |

## Recursos activos y reproducción

El ZIP original permanece en `/home/fabri/Downloads/Animals-10.zip`; no se
volvió a descargar. Las fotografías están en `datos/animals10/raw-img`, excluidas
por Git. `datos/recursos_locales.json`, también ignorado, registra rutas relativas
para la extracción 256D, el índice SHA de imágenes y la calibración ID.
Las variables de entorno del README tienen prioridad para las representaciones.

```bash
uv run streamlit run app.py
uv run python -m scripts.preparar_dataset --zip /home/fabri/Downloads/Animals-10.zip
uv run python -m scripts.extraer_embeddings --pca-original --activar
uv run python -m scripts.reproducir_historicos
uv run python -m scripts.experimentos_robustez --n 100
uv run python -m scripts.evaluar_recuperacion
uv run python -m scripts.evaluar_recuperacion --ranking-completo
uv run python -m scripts.benchmark_mobilenet --pasos 12
uv run python -m scripts.calibrar_incertidumbre
uv run pytest -q
uv run ty check app.py app_pages modulos scripts app_supervisado.py app_no_supervisado.py
```

No hace falta repetir estas ejecuciones para continuar. Reinicie Streamlit al
activar nuevos artefactos para renovar las cachés. La instancia de verificación
usa un puerto temporal y no constituye publicación de la aplicación.

## Evidencia y archivos principales

- [INVENTARIO_RECURSOS](INVENTARIO_RECURSOS.md): fuentes Drive/Downloads,
  hashes, variantes y acciones; JSON completo en `docs/resultados/`.
- [EXPERIMENTOS](EXPERIMENTOS.md): registro separado de ambas etapas, tablas
  comparativas, sensibilidad, límites y estimaciones de CPU.
- `scripts/preparar_dataset.py`, `modulos/recursos.py`: validación ZIP, fotos,
  hashes de contenido y remapeo de las referencias originales.
- `modulos/lotes.py`, extracción y reproducción: procesamiento por lotes sin
  cargar el corpus de fotografías en RAM ni cambiar el modelo base.
- `scripts/experimentos_robustez.py`, `evaluar_recuperacion.py`, ampliación del
  runner de agrupamiento: experimentos pareados sobre datos reales.
- `scripts/benchmark_mobilenet.py`: entrenamiento pequeño y medida de coste;
  `entrenar_mobilenet.py` reutiliza el pipeline validado por lotes.
- `scripts/calibrar_incertidumbre.py`: cuantiles val-ID para Softmax, entropía
  y energía; la prueba ID sólo evalúa umbrales ya fijados.
- `docs/resultados/etapa2/`: copias pequeñas de resultados reproducidos y nuevos.
  Modelos, embeddings, fotos y coordenadas masivas siguen en `experimentos/`.
- `codigo/referencias/`: copias nuevas sin salidas de los notebooks 01, 02 y 03;
  originales completos conservados en Downloads o `experimentos/recursos_drive`.

Ejecuciones completas locales:

| Identificador UTC | Contenido |
|---|---|
| `20261209T001959345317Z_dataset` | Auditoría de todas las imágenes e índice SHA |
| `20261209T002258070913Z_embeddings_cnn` | Embeddings, probabilidades y PCA histórico compatible |
| `20261209T002501489826Z_reproduccion_historica` | CNN/test y once métricas de agrupamiento |
| `20261209T002731471507Z_features` | Nuevos agrupamientos sobre PCA65, muestra Ward train |
| `20261209T002740328303Z_features` | Nuevos agrupamientos sobre embedding256, mismas filas |
| `20261209T002821332031Z_robustez_nueve` | 45 condiciones y mapas Grad-CAM reales |
| `20261209T002949772634Z_recuperacion_comparativa` | Top-K en 300 consultas val |
| `20261209T003112397075Z_benchmark_mobilenet_NO_candidato` | Pipeline/tiempos CPU, modelo sólo de prueba |
| `20261209T003309466634Z_recuperacion_comparativa` | mAP completa en las mismas consultas |
| `20261209T003311216068Z_calibracion_ID_probabilidades` | Umbrales val-ID y rechazo ID test |

## Hallazgos y límites

CNN original SHA256:
`c3cc07a8ecb46d6b1e14ce8be412ac659bcc2f5a19599286595924883e7bca96`.
Los archivos de Downloads con sklearn 1.8.0 se probaron en entorno efímero;
no se cambiaron los modelos 1.6.1 ni las dependencias del proyecto.

La muestra Ward original es **sólo train**, verificado con su máscara y
notebooks; NaN fuera de ella es esperado. El protocolo histórico de Silhouette
usa máximo 10.000; el de exploración nueva usa 1.500 y lo registra. No confundir
sus valores ni comparar conjuntos asignados con distinta cobertura sin señalarlo.

P@10 coseno fue 0,6393 en 256D frente a 0,6247 en PCA65 sobre las mismas 300
consultas. El intervalo bootstrap exploratorio de esa diferencia incluye cero;
no se afirma superioridad general. mAP completa: 0,4499 frente a 0,4380.

La robustez tiene 100 imágenes val y niveles predefinidos; no representa una
prueba de seguridad. Los cuantiles OOD son calibración de rechazo ID, no una
validación de detección de desconocidos. Falta un corpus OOD trazable.

El benchmark MobileNetV2 no se activa en la interfaz ni participa en comparaciones
de accuracy. No se entrenó un candidato completo. La proyección CPU por época
excluye IO, validación y guardado; Colab no se midió y su GPU no está garantizada.

Se corrigió un fallo real detectado por las pruebas: las carpetas de notebooks
sin CSV/JSON aparecían como ejecuciones y rompían Resultados. Ahora se filtran y
hay una prueba de regresión. También se añadió prueba de foto train renombrada
para impedir su recuperación por contenido.

Persisten avisos de terceros: UMAP usa `force_all_finite` deprecado; TensorFlow
sondea CUDA y algunos PNG tienen un perfil ICC antiguo. Las 26.179 fotografías
se decodificaron y todas las inferencias terminaron en CPU. No se instalaron
controladores ni se requirieron privilegios de administrador.

## Siguiente etapa

1. Revisar este estado, los reportes y Git. No repetir recuperación ni extracción.
2. Ejecutar una corrida completa MobileNetV2 en CPU o Colab mediante los scripts
   validados; seleccionar exclusivamente con val. Su benchmark ya existe.
3. Evaluar el candidato congelado y definitivo sobre los mismos test-ID; extraer
   embeddings MobileNet y comparar representación/clasificación/robustez con CNN.
4. Aportar corpus OOD independiente con origen/licencia; evaluar AUROC/AUPRC y
   errores de aceptación/rechazo sin ajustar con prueba final.
5. Actualizar resultados y defensa. No realizar push ni merge sin autorización.
