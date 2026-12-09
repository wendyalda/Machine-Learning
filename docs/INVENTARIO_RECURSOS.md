# Inventario de recursos recuperados — etapa 2

Fecha local: 8 de diciembre de 2026 (America/La_Paz). Los nombres de ejecución
usan UTC y por eso algunos comienzan con `20261209`.

El [inventario completo JSON](resultados/inventario_recursos.json) contiene
40 recursos: ubicación original/local, tamaño, SHA-256, contenido, validación,
compatibilidad, utilidad y acción realizada. Se genera con
`uv run python -m scripts.inventariar_recursos`. No se eliminaron originales.

## Fuentes y recursos principales

| Recurso | Procedencia | Ubicación utilizada | Validación y utilidad |
|---|---|---|---|
| Animals-10.zip | [Drive original](https://drive.google.com/file/d/1fIXSMdMmoJgKjM5jlEHigflY2kEx3gWY/view), ya en `/home/fabri/Downloads/Animals-10.zip` | `datos/animals10/raw-img` | Tamaño, SHA, MD5 y CRC correctos; 26.179 fotos decodificadas; habilita experimentos reales |
| train/val/test.csv | [Drive 1](https://drive.google.com/drive/folders/1RNpeEn_BRMkJHA6wK1-UX-igv8OpyJQ1), copias existentes en repositorio | `datos/` sin cambios | 20.943/2.618/2.618; todas las rutas y etiquetas corresponden al corpus; particiones conservadas |
| CNN original | Modelo ya recuperado; enlace documentado en notebook de extracción | `modelos/modelo_cnn_animales.keras` | SHA conservado, inferencia y métricas históricas reproducidas; nunca reentrenada |
| PCA original y features_pca.csv | Drive 1 y repositorio | `modelos/pca_model.joblib`, `datos/features_pca.csv` | Regeneración 256D→PCA65 coincide a tolerancia 1e-4; error máximo 7,91e-6 |
| K-Means/Ward del repositorio | Repositorio de partida | `modelos/` sin cambios | sklearn 1.6.1; K-Means coincide en las 26.179 asignaciones; Ward sólo en 5.000 train |
| K-Means/Ward alternativos y config | `/home/fabri/Downloads/Parte2_Animals10` | Se conservan en Downloads | Config declara sklearn 1.8.0; prueba aislada confirma coincidencia de asignaciones; no sustituyen los modelos actuales |
| resultados_clustering.csv | Parte2 local y [Drive 2](https://drive.google.com/drive/folders/1sfFubrGZLryqI00dwqbnBCTllKiZb0ew) | `datos/` sin cambios | Copia local idéntica por SHA; máscara Ward contiene exactamente 5.000 filas train |
| resultados_comparacion.csv | Parte2 local | Conservado en Downloads | 5.000×72; referencia de comparación Ward, no una partición nueva |
| Métricas, matriz y reporte supervisados | Drive 1, ZIP de resultados y repositorio | `artefactos/` sin cambios | Accuracy/macros y matriz reproducidas exactamente; loss difiere 2,38e-7 |
| Historial y curvas | Drive 1 y copias locales | `datos/historial_entrenamiento.csv`, `artefactos/` | Históricos; no se reescribieron con la reproducción |
| metricas_clustering.csv y codo | Drive 2 y ZIP `Machine Learning parte 3-20261208T232016Z-1-001.zip` | `datos/` sin cambios | Los tres CSV del ZIP son idénticos a los del repositorio; once registros reproducidos |
| Embeddings originales regenerados | CNN original y corpus verificado | `experimentos/20261209T002258070913Z_embeddings_cnn` | Matriz 26.179×256, metadatos inequívocos, hashes y versiones; lectura incremental y activación local |

## Huellas del dataset

- Bytes: **614087302** (aproximadamente 586 MiB).
- MD5: `ad6bbe93d4544a3a5d53dd075a4003b8`.
- SHA-256: `7cc26ac33a558a3c1e5ab536c1a29e597b48c197e7ed820eb83dc3721f4cfff6`.
- Estructura: 26.179 imágenes bajo `raw-img/` y `translate.py` auxiliar.
- Cero fotografías faltantes, corruptas, sin referencia o con etiqueta de carpeta
  incorrecta. Cero duplicados exactos de contenido, incluso entre particiones.
  Esto no descarta duplicados visuales aproximados, que no se evaluaron.

La extracción valida todos los nombres antes de escribir, rechaza traversal,
rutas absolutas/Windows y enlaces simbólicos, limita el tamaño descomprimido y
abre destinos en modo exclusivo. Una carpeta preexistente ajena no se sobrescribe.
`translate.py` no se ejecutó. ZIP y fotografías están excluidos de Git.

## Notebooks y versiones

Los originales completos descargados con el conector se conservan en
`experimentos/recursos_drive/`, y los de Downloads permanecen intactos.
Las copias nuevas de [codigo/referencias](../codigo/referencias/) omiten salidas
para que puedan compartirse sin imágenes y resultados incrustados pesados:

- `01_extraccion_caracteristicas.ipynb`: fuente canónica
  [Drive](https://colab.research.google.com/drive/1cr3D_LZ63BRglE5JOz-1KDu9fQCuVDC7),
  SHA original `ed8bf467434a9827058c10d39ef62c7855e23f56d8f279551a4966e4dbe020ae`.
- `02_modelado_no_supervisado.ipynb`: paquete local Parte2; se inspeccionó
  semilla, entrenamiento sin etiquetas y selección ordenada de muestra Ward.
- `03_evaluacion_visualizacion.ipynb`: fuente canónica
  [Drive](https://drive.google.com/file/d/1MpLd-Sg6w8BjdCuhArNzE-iLTN9MxeFl/view),
  SHA original `d667867732a8f7dad2e6ffa97802631492f533d5a69a57b7c1d24bdd93279958`.

No se ejecutaron comandos Colab antiguos, apt-get, descargas del dataset ni
sobrescrituras de sus celdas. Los scripts nuevos aplican el protocolo portable.
Los tres notebooks iniciales de `codigo/` no se modificaron.

Los dos ZIP `drive-download-20261122...` y los ZIP de avances/resultados se
inventariaron y conservaron. Las variantes con contenido diferente quedan
separadas. La diferencia de bytes entre algunos CSV puede incluir finales de
línea o precisión decimal; no autoriza reemplazar un histórico.

## Compatibilidad de los modelos de Downloads

Se creó un entorno efímero de sklearn 1.8.0, sin cambiar el lock 1.6.1 del
proyecto. Los centroides difieren como máximo 7,11e-15 (k10) y 2,13e-14 (k7)
respecto a los del repositorio. Las asignaciones coinciden al 100% en todas las
filas; las etiquetas Ward coinciden en sus 5.000 posiciones guardadas.
[Reporte](resultados/compatibilidad_descargas.json).

## Configuración local y pendientes

El dataset se descubre automáticamente en `datos/animals10`. El registro
ignorado `datos/recursos_locales.json` usa rutas relativas para localizar los
embeddings, el índice SHA de fotografías y calibraciones. Las variables del
README permiten apuntar a otros discos o entornos. Reinicie Streamlit después
de activar nuevas representaciones para renovar cachés.

No faltan fotografías ni vectores para los experimentos de la CNN. Siguen
pendientes un corpus OOD independiente con procedencia/licencia y una corrida
completa de entrenamiento de MobileNetV2; su benchmark de pipeline/CPU sí se
ejecutó y no se presenta como un candidato entrenado.
