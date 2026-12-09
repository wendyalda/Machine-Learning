# Estado de desarrollo — 8 de diciembre de 2026

## Contexto para continuar

Repositorio `/home/fabri/Proyectos/Machine-Learning`, rama
`mejoras-machine-learning`, partida `5385671`. Los cambios de esta ampliación
están en el árbol de trabajo, sin commit ni push ni merge. No se modificó main.
`.agents/` y `modulos/gradcacm.py` ya estaban sin seguimiento: se conservaron.
El borrador `gradcacm.py` se excluye del chequeo ty porque no forma parte de
los módulos nuevos y se decidió no editarlo.

CNN original conservada, sin entrenamiento ni sobrescritura:
`c3cc07a8ecb46d6b1e14ce8be412ac659bcc2f5a19599286595924883e7bca96`.
Se conservaron los cuatro Joblib, los CSV y los tres notebooks originales.
Las aplicaciones originales siguen ejecutándose con rutas y métricas corregidas.

## Fases, archivos y verificación

| Fase | Implementación y archivos principales | Comprobación realizada | Recursos pendientes |
|---|---|---|---|
| 1 Auditoría | `config.py`, `datos.py`, `metricas.py`, adaptadores de inferencia, `scripts/auditar.py`, lock, auditoría/inventario | CNN→256→65→K-Means real sobre entrada técnica; Joblib sin advertencia de versión; particiones y etiquetas alineadas | Fotos originales para evaluación completa |
| 2 Grad-CAM | `modulos/gradcam.py`, página explicabilidad | 12×12 finito, clases inválidas, mapa cero, pesos/probabilidades intactos; grafo MobileNet también probado | Prueba con fotografía Animals-10 omitida por ausencia |
| 3 Robustez | `robustez.py`, página y runner de dataset | Nueve transformaciones, identidades, semilla, métricas pareadas; UI con foto sintética | Curvas poblacionales etiquetadas |
| 4 Transferencia | `transferencia.py`, entrenar/evaluar/extraer, `AnimalLens_Colab.ipynb` | Grafo con pesos aleatorios, congelamiento y fine-tuning de capas; preprocesamiento y Grad-CAM | ImageNet al ejecutar entrenamiento; Animals-10; modelo alternativo entrenado |
| 5 Agrupamiento | `agrupamiento.py`, `experimentos_features.py` | K-Means, Ward, DBSCAN y HDBSCAN en muestra real; ruido explícito; PCA/UMAP y transformación val | Mayor sensibilidad; comparación con embeddings alternativos |
| 6 Explorador | `app_pages/explorador.py`, representaciones y cachés | PCA2D/3D, filtros, centroides, composición; UMAP real por script; incorporación de asignaciones nuevas | Fotos para probar selección visual sobre corpus real; inspección de navegador |
| 7 Recuperación | `similitud.py`, página | Ranking train, exclusión de ruta, métricas y denominadores; 100 consultas val reales | Fotos del ranking; embeddings originales 256D para comparar espacios |
| 8 OOD | `incertidumbre.py`, `ood_referencia.py`, página, runner y plantilla manifiesto | Scores, energía con logits, distancias train, cuantiles val, rechazo de calibración test | Corpus OOD trazable; AUROC/AUPRC finales; calibración de scores de probabilidad |
| 9 Diagnóstico | `diagnostico.py`, página | Reglas medibles, vecinos, clúster/PCA, brillo, Grad-CAM, incertidumbre; sin API externa | Comparación de dos modelos entrenados |
| 10 Interfaz | `app.py`, diez páginas, `interfaz.py`, tema dual local | Navegación/AppTest y servidor real; upload técnico probado en AppTest; alt/etiquetas revisados | Inspección visual en navegador, prueba real de fotografías recuperadas |
| 11 Pruebas | Cuatro archivos en `tests/`; ty y compileall | Última suite registrada: 27 pasaron, 1 omitida por fotos ausentes; chequeo de tipos correcto | CI remota no configurada; repetir tras cambios funcionales posteriores |
| 12 Documentación | README, arquitectura, metodología, experimentos, aporte, defensa, referencias, estado y reportes pequeños | Resultados históricos separados de nuevos; comandos reproducibles | Actualizar sólo al ejecutar nuevos experimentos |

Las fases con recursos pendientes tienen implementación disponible, pero no se
declaran experimentos completados ni mejoras de desempeño demostradas.

## Entorno y comandos

Python 3.12.16; TensorFlow 2.22.0; Keras 3.16.0; sklearn 1.6.1;
Streamlit 1.68.0; NumPy 2.5.5; pandas 3.1.2; Pillow 13.0.0;
joblib 1.6.0; Plotly 7.2.0; umap-learn 0.5.7; pytest 9.2.0; ty 1.3.0.
Se instaló sklearn 1.6.1 para coincidir con los Joblib, y se añadieron UMAP,
pytest y ty. Streamlit no se actualizó. `uv lock` resolvió 80 paquetes.
Un dry-run de `uv sync --locked` sólo retiraría opencv-python-headless, un
paquete extra preexistente no utilizado; no se retiró del entorno del usuario.

```bash
uv sync --locked
uv run streamlit run app.py
uv run pytest -q
uv run ty check app.py app_pages modulos scripts app_supervisado.py app_no_supervisado.py
uv run python -m compileall -q app.py app_pages modulos scripts tests
uv run python -m scripts.auditar
uv run python -m scripts.experimentos_features --muestra 1500 --consultas 100 --umap
```

La aplicación no queda publicada ni se inicia un servidor permanente por esta
verificación. Se utilizó una instancia temporal en 127.0.0.1:8765 con agent API;
el flag no se añadió al archivo de configuración.

## Evidencia persistida

- `docs/INVENTARIO_ORIGINAL.json`: archivos y blobs del commit de partida,
  más huella del borrador del usuario.
- `docs/resultados/auditoria.json`: versiones, SHA CNN, inferencia y Joblib.
- `docs/resultados/clustering.csv`: resultados nuevos train/val con identidad.
- `docs/resultados/recuperacion.csv` y resumen: 100 consultas val, P@10=0,635.
- `docs/resultados/calibracion_distancias.json`: umbrales empíricos val-ID.
- `docs/resultados/protocolo.json`: muestra y coincidencia de artefactos.
- `docs/resultados/servidor_streamlit.json`: páginas y acciones verificadas con
  el servidor real (incluye comparación de densidad y exploración de resultados nuevos).
- `experimentos/20261208T234900910607Z_features/`: ejecución completa local,
  coordenadas y modelo UMAP incluidos; no versionada por su contenido binario.
- `experimentos/20261208T235646092042Z_auditoria/`: auditoría local.

Los K-Means originales coinciden con el CSV en las 1.500 filas comprobadas.
Los ajustes nuevos no sustituyen sus modelos. HDBSCAN con los parámetros
probados produjo 100% ruido. Son resultados reales, no cifras simuladas.

## Límites y decisiones importantes

No se encontró `raw-img` en las rutas revisadas de `/home/fabri`. No se descargó
el dataset ni se buscaron credenciales. Configure `ANIMALLENS_DATASET` cuando lo
disponga. Sin fotos no se repite accuracy ni se entrena MobileNetV2. Tampoco
existen embeddings originales persistidos, modelo MobileNet entrenado o corpus OOD.

Las proyecciones históricas ya están reducidas a PCA65: no se pueden reconstruir
exactamente los 256 valores descartados, y no se usa inverse_transform para
simularlos. La procedencia de fit train del PCA histórico se documenta como
protocolo original; no se ha verificado de nuevo desde el dataset.

Se alineó el resize de inferencia con el bilineal de entrenamiento. La UI
anterior usaba BICUBIC; pueden variar predicciones de la interfaz antigua.
El modelo no cambió. Los scripts de evaluación usan decodificación TensorFlow;
la UI usa Pillow con EXIF antes del resize, lo que se documenta separadamente.

Advertencias de terceros: UMAP 0.5.7 emite FutureWarning por force_all_finite;
TensorFlow imprime un fallo de sondeo CUDA 303, pero las pruebas CPU pasan.
No se instalaron controladores ni se hicieron cambios de sistema. No se afirma
conformidad WCAG; se revisaron etiquetas, alt, título y contraste de los colores
definidos, sin sustituir componentes nativos por HTML/CSS.

## Próxima sesión con los recursos presentes

1. Leer este estado y `EXPERIMENTOS.md`; revisar Git sin descartar cambios.
2. Configurar dataset y ejecutar auditoría. El resolver mantiene los CSV originales.
3. Ejecutar evaluación CNN completa con `scripts.evaluar_modelo`; registrar
   diferencias respecto al histórico sin reemplazarlo.
4. Entrenar MobileNetV2 en CPU/Colab y seleccionar sólo con val. Usar una carpeta
   de ejecución nueva. No entrenar otra vez la CNN original.
5. Extraer embeddings de ambos modelos con `scripts.extraer_embeddings`; configurar
   las variables de representación del README. Los SHA deben coincidir con el modelo.
6. Comparar recuperación/agrupamiento mediante el runner `--carpeta-embeddings`
   y espacios original/PCA sobre idénticas huellas; registrar sensibilidad train/val.
7. Preparar corpus OOD local con origen/licencia y separación de evaluación;
   ejecutar `scripts.evaluar_ood` sólo cuando se cierre el protocolo.
8. Realizar prueba final con test tras cerrar la selección, sin retroalimentarlo
   en entrenamiento. Actualizar resultados y defensa con evidencia nueva.

No se requiere rehacer la auditoría inicial ni volver a implementar estos módulos.
