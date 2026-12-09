# Aporte propio y alcance académico

## Punto de partida

El proyecto original ya tenía particiones Animals-10, CNN entrenada, evaluación
supervisada, embeddings reducidos mediante PCA y agrupamientos K-Means/Ward.
Existían dos aplicaciones separadas y notebooks de preprocesamiento,
entrenamiento y evaluación. Ese trabajo constituye la línea base y se conserva.

## Qué aporta la ampliación

| Problema investigable | Integración añadida | Evidencia disponible |
|---|---|---|
| Una predicción aislada no permite estudiar su fragilidad | Perturbaciones pareadas, misma clase objetivo en Grad-CAM y curvas de sensibilidad | 45 condiciones sobre 100 val y Grad-CAM real |
| Clase supervisada y vecindario pueden discrepar | Diagnóstico combina clase, clúster, composición de vecinos y estabilidad | Diagnóstico funcional con foto subida y PCA histórico |
| Algoritmos de densidad pueden mejorar una métrica rechazando casi todos los puntos | Cobertura y ruido junto a métricas sobre asignados | HDBSCAN: 100% ruido en 1.500 train (etapa 1), 93,14% en 5.000 PCA65 (etapa 2) |
| Visualizaciones pueden inducir conclusiones equivocadas | Se separa espacio completo de ajuste de proyección 2D/3D | UI y registros explicitan esa distinción |
| No toda probabilidad alta equivale a pertenencia conocida | Scores probabilísticos y geométricos, umbrales ID y corpus OOD independiente | Geometría y scores probabilísticos calibrados en val-ID; validación OOD pendiente |
| Comparaciones pueden mezclar observaciones o subconjuntos | Identidades, huellas y splits persistidos; galería sólo train | Resultados reproducibles con muestra y consulta registradas |
| Dependencias y rutas dificultan reproducir el trabajo | Entorno fijado, remapeo Colab/Windows y scripts comunes | Auditoría y pruebas de carga/inferencia |

El elemento diferenciador es un **diagnóstico experimental reproducible** que
conecta los enfoques del curso. Las observaciones salen de cantidades calculadas:
porcentaje de vecinos que coincide, clase dominante del clúster, desacuerdo de
modelos y fracción de perturbaciones que cambia la clase. No se generan relatos
causales con una API de lenguaje.

## Qué no se reclama

No se inventaron Grad-CAM, PCA, UMAP, K-Means, Ward, DBSCAN, HDBSCAN,
MobileNetV2 ni los indicadores OOD. La interfaz por sí sola no constituye
una contribución científica. La mejora MobileNetV2 se midió en este test y con
una corrida; no se reclama superioridad universal, que el detector reconozca
todos los desconocidos o que los clústeres representen categorías biológicas.
Se documentan técnicas y bibliotecas en REFERENCIAS.

## Experimento integrador diseñado y ejecutado

Se extrajeron representaciones de ambos modelos sobre idénticas particiones,
se midieron clasificación, recuperación y robustez con las mismas observaciones
test y se ajustaron agrupamientos en train. La selección se cerró con val antes
de test. Se relacionan representación, pureza/vecindario y errores, incluyendo
resultados negativos. El corpus OOD estadístico sigue pendiente; su estructura
y criterios están preparados sin fingir que esa evaluación ya ocurrió.

## Evidencia integradora recuperada en la etapa 2

Las mismas representaciones 256D/PCA65 se compararon en clasificación reproducida,
recuperación y agrupamiento. La búsqueda muestra un compromiso medido entre
P@10, mAP y latencia; el bootstrap evita confundir una pequeña diferencia con
una mejora general. El agrupamiento se mide también en un espacio común y
expone la cobertura baja de densidad. Las curvas de perturbación revelan errores
observados y permiten acompañarlos de mapas reales, sin relatos causales.

Se verificó toda la cadena de procedencia: ZIP→identidades→fotos→Dense2→PCA→
asignaciones→métricas históricas. Esto respalda la comparación experimental y
no constituye invención de los algoritmos empleados.

## Extensión de la tercera etapa

La ampliación añade una comparación verificable entre modelos fijados: mismas
identidades test, métricas macro/ponderadas y por clase, transiciones de
acierto/error, latencia bajo un protocolo común y separación de evaluaciones
train/val/test. La representación de ImageNet se reconoce como conocimiento
externo; no se atribuye una diferencia observada únicamente a la arquitectura.

La corrida CPU completa, checkpoints recuperables y notebook autónomo permiten
pasar de un benchmark a un modelo realmente entrenado. Exportar/importar con
manifiestos y hashes evita perder la correspondencia entre fotos, vectores y
métricas. Son aportes de ingeniería y reproducibilidad del proyecto, sin reclamar
un algoritmo nuevo de transferencia.

El protocolo OOD explicita también resultados negativos: la cebra externa de
defensa es aceptada por los cinco indicadores CNN. Se conserva sin ajustar los
umbrales después de observarla. La plantilla de corpus independiente y los
casos seleccionados de validación permiten defender tanto resultados favorables
como limitaciones; una demostración no sustituye una evaluación estadística.

Resultados cuantitativos finales y límites de la comparación se documentan en
`COMPARACION_MODELOS.md` y `resultados/etapa3/`; la síntesis de evidencia previa
en `SINTESIS_RESULTADOS.md`. Ninguno prueba generalización a toda fotografía ni
validez biológica de los clústeres.
