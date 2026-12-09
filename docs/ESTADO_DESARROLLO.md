# Estado de desarrollo — tercera etapa

Cierre: **8 de diciembre de 2026**, zona America/La_Paz. Los identificadores de
las ejecuciones usan UTC y por eso algunos comienzan por 20261209.
Rama `mejoras-machine-learning`, base `5385671`. No se hizo push ni merge a main.
Los cambios de las tres etapas siguen en el espacio de trabajo, sin descartar
los archivos previos del usuario. Estados anteriores en `historial/`.

## Resultado principal

MobileNetV2 **se entrenó realmente en CPU** y quedó activada junto a la CNN.
Once épocas congeladas (EarlyStopping) y cinco de fine-tuning de últimas veinte
capas, batch32, ImageNet, semilla42. Selección exclusivamente por val_loss;
las 52 BatchNormalization permanecieron congeladas y sus pesos/estadísticas
son idénticos al checkpoint congelado. Tiempo de fit: **37,378 minutos**;
pico observado durante fine-tuning **2,24 GiB**, sin GPU.

Mismas **2.618 fotografías test**, sin reajustar hiperparámetros después:

| Medida | CNN original | MobileNetV2 |
|---|---:|---:|
| Accuracy | 0,648969 | 0,945378 |
| Precision macro | 0,624439 | 0,938823 |
| Recall macro | 0,634387 | 0,939266 |
| F1 macro | 0,620914 | 0,938917 |
| F1 ponderado | 0,651593 | 0,945567 |
| Parámetros | 1.423.306 | 2.588.490 |
| Latencia mediana CPU, tensor batch1 | 5,215 ms | 10,941 ms |

806 errores de CNN corregidos; 30 errores nuevos de MobileNetV2. La mejora
incluye conocimiento externo de ImageNet, una sola semilla y este dataset;
no es una comparación causal aislada de arquitectura ni garantía fuera de dominio.

Modelo final local:
`experimentos/mobilenet_etapa3_cpu/mobilenetv2_animales.keras`.
SHA256 `99aba8b899bcb396a0d47e84e246bb52b869ea9492549b30c63aa598b833e150`.
Checkpoints mejor/último, optimizador, CSV y estado callbacks por fase se conservan.
La reanudación recupera ese estado, sin prometer trayectoria RNG idéntica bit a bit.

## Representación, robustez y recuperación

- Embeddings MobileNetV2 **26.179×256**, extracción CPU 90,24s; PCA nuevo ajustado
  sólo con train: **103 componentes**, 95,0629% de varianza. Directorio
  `experimentos/etapa3_embeddings_mobilenet`. La CNN conserva PCA65 y modelos propios.
- Agrupamiento en idénticas **5.000 train** históricas de Ward: Ward/PCA103 Mobile
  ARI **0,857344**, pureza **0,9224**, cobertura completa; CNN/PCA65 ARI **0,228439**.
  HDBSCAN Mobile/PCA103 ARI0,988118 con sólo38,46% asignados. DBSCAN ε3/5 deja
  todo como ruido en Mobile; se publica sin ocultar ni retocar con test.
- Robustez final: mismas **100 test**, seed42, nueve transformaciones y cinco
  niveles fijados. Baseline CNN0,62/Mobile0,94. Oclusión35%: **0,21/0,51**;
  desenfoque5: **0,27/0,58**. Las 100 val de etapa2 siguen como desarrollo.
- Recuperación final: mismas **300 test** y galería20.943 train. Coseno256D:
  P@10 **0,608333/0,934333**, mAP completa **0,435061/0,890667**, CNN/Mobile.
  Se calculan K5/10/20 y ranking completo para ambos espacios y distancias;
  bootstrap por consulta pareada y fuentes/huellas quedan registrados.
- Los casos ilustrativos se seleccionan en val: acierto/error, sensibilidad,
  estabilidad, vecindario mixto, Grad-CAM y desacuerdos reales entre modelos.
  Rutas, hashes, métricas y mapas: `resultados/etapa3/casos_defensa.json`.

La clasificación final, los experimentos test y el análisis transductivo train
se distinguen expresamente. Ruido −1 se excluye de métricas de agrupamiento;
la cobertura impide interpretar un subconjunto limpio como mejora universal.

## Interfaz y resultados compartibles

Las diez páginas de `app.py` y ambos puntos de entrada originales funcionan.
La barra lateral permite subir/conservar/quitar una fotografía o elegir un caso
de defensa, persistente entre páginas. Una foto subida tiene prioridad.
Clasificación muestra modelos y métricas reales; Entrenamiento incluye historiales
por fase; Diagnóstico combina ambas predicciones/mapas con vecinos y estabilidad.
Cinco scores de incertidumbre por modelo usan calibración val-ID con el decoder
Pillow/EXIF/bilinear de la interfaz. La calibración canónica anterior se conserva.

Notebook autónomo:
`codigo/AnimalLens_MobileNetV2_autonomo.ipynb`. Código/manifiestos incorporados,
un único bloque de opciones, ImageNet, entrenamiento recuperable, selección val,
test final, exportación de modelo/historiales/métricas/embeddings y ZIP verificable.
Sintaxis, bundle y recuperación exacta de particiones sin repositorio externo
probados localmente. **No se ejecutó una sesión remota Colab GPU** ni se inventó
un tiempo de aceleración; CPU resultó viable para esta corrida.

ZIP real exportado e importado con éxito en un destino nuevo:
`experimentos/AnimalLens_resultados_CPU_99aba8b899bc.zip`, 35 archivos, sin fotos
ni credenciales. Copia de prueba en
`experimentos/20261209T020106835431Z_importado_mobilenet`. Modelo/particiones/hashes
y arquitectura se verificaron antes de activar; la copia importada no sustituyó
la configuración principal ni los originales.

## Verificación final

**49 pruebas aprobadas, cero fallos y cero omitidas**, 41,79s en la corrida final.
Tres FutureWarning conocidos de UMAP0.5.7/sklearn1.6.1, sin fallos. Ty,
compileall y git diff --check correctos. JUnit y registro en `resultados/etapa3/`.

Servidor Streamlit real temporal en localhost: diez páginas `ready`, caso real
persistente, clasificación CNN/Mobile, diez imágenes en diagnóstico (mapas y
vecinos), historiales/evaluación/comparación y cinco indicadores Mobile verificados.
El agent API se habilitó sólo por argumento para esta prueba, sin cambiar config
permanente. AppTest verifica uploads y eliminación; no se afirma una inspección
DOM completa en navegador.

La revisión real detectó que el selector perdía su estado al navegar aunque
AppTest pasaba. Se corrigió con persistencia de sesión; también se conserva la
foto subida en estado independiente y se permite quitarla sin modificar el valor
del widget de carga. Otra optimización evita recompilar el grafo por cada caso;
se comprobó equivalencia de logits/probabilidades entre lotes e interfaz.

## Preservación y límites pendientes

Se reutilizó la auditoría exhaustiva del ZIP local **614.087.302 bytes** y las
26.179 fotografías; no se descargó nuevamente ni se rehizo la partición.
Modelos Joblib, CSV, artefactos y tres notebooks originales coinciden con el
inventario Git. CNN original SHA256:
`c3cc07a8ecb46d6b1e14ce8be412ac659bcc2f5a19599286595924883e7bca96`.
Los borradores `.agents/` y `modulos/gradcacm.py` del usuario se conservan.

**OOD estadístico pendiente**: faltan 240 fotos externas revisadas, según
`PROTOCOLO_OOD.md` y `datos/ood_manifest_plantilla.csv`. No hay AUROC/AUPRC OOD
reales. Los umbrales sólo calibran rechazo ID. La cebra ilustrativa con licencia
es aceptada por los cinco scores CNN; Mobile la señala con los tres scores
probabilísticos, mientras las dos distancias quedan compatibles. Es un ejemplo
individual, sin ajustar umbrales ni convertirlo en tasa estadística.

Falta estudiar duplicados aproximados/sujetos compartidos, más semillas y otros
dominios, y localización Grad-CAM con máscaras. No afectan la disponibilidad de
los resultados actuales, pero limitan la generalización de sus conclusiones.

## Cómo continuar sin repetir trabajo

```bash
uv run streamlit run app.py
uv run pytest -q
uv run python -m scripts.auditoria_cientifica
# Importar únicamente si se reciben resultados de otra corrida terminada:
uv run python -m scripts.importar_resultados --zip /ruta/resultados.zip --activar
```

La configuración activa está en `datos/recursos_locales.json` (local, ignorada).
Reinicie una instancia antigua de Streamlit para renovar modelos/cachés. No hace
falta reentrenar, regenerar embeddings ni repetir las etapas anteriores.

Leer [síntesis](SINTESIS_RESULTADOS.md), [comparación](COMPARACION_MODELOS.md),
[experimentos](EXPERIMENTOS.md), [auditoría](AUDITORIA_CIENTIFICA.md) y
[guía de defensa](GUIA_DEFENSA.md). Figuras científicas exportables:
`resultados/etapa3/matrices_comparadas.png/.pdf` y
`resultados/etapa3/clasificacion_robustez.png/.pdf`.
