# Referencias y procedencia

Consulta técnica: 8 de diciembre de 2026. Se utilizan fuentes primarias y
documentación oficial; no se atribuye autoría propia a los siguientes métodos.

1. Selvaraju et al. (2017), **Grad-CAM: Visual Explanations from Deep Networks
   via Gradient-based Localization**, ICCV.
   [Artículo](https://arxiv.org/abs/1610.02391).
   Base de los gradientes sobre logits y combinación de mapas de activación.
2. Sandler et al. (2018), **MobileNetV2: Inverted Residuals and Linear
   Bottlenecks**, CVPR.
   [Artículo](https://arxiv.org/abs/1801.04381).
   Arquitectura alternativa; no se ha demostrado una mejora en este proyecto.
3. Keras, [Transfer learning & fine-tuning](https://keras.io/guides/transfer_learning/)
   y [MobileNetV2](https://keras.io/api/applications/mobilenet/).
   Congelamiento, callbacks y preprocesamiento específico; BatchNormalization
   permanece congelada durante el fine-tuning de esta implementación.
4. McInnes, Healy y Melville (2018), **UMAP: Uniform Manifold Approximation
   and Projection for Dimension Reduction**.
   [Artículo](https://arxiv.org/abs/1802.03426),
   [reproducibilidad](https://umap-learn.readthedocs.io/en/latest/reproducibility.html),
   [transformación de datos nuevos](https://umap-learn.readthedocs.io/en/latest/transform.html).
   En el código se fija umap-learn 0.5.7, semilla 42 y un hilo; la documentación
   latest puede describir versiones posteriores.
5. scikit-learn 1.6.1, [Clustering](https://scikit-learn.org/1.6/modules/clustering.html).
   Implementaciones de K-Means, Ward, DBSCAN, HDBSCAN y sus criterios de
   evaluación. Las referencias fundacionales se enumeran en cada apartado.
6. scikit-learn 1.6.1, [PCA](https://scikit-learn.org/1.6/modules/generated/sklearn.decomposition.PCA.html)
   y [métricas](https://scikit-learn.org/1.6/modules/model_evaluation.html).
   Reducción lineal y evaluación formal supervisada.
7. scikit-learn 1.6.1, [Model persistence](https://scikit-learn.org/1.6/model_persistence.html).
   Motiva mantener la versión usada en los Joblib. Cambiar de versión no
   constituye una migración validada del modelo.
8. Liu, Wang, Owens y Li (2020), **Energy-based Out-of-distribution Detection**,
   NeurIPS. [Artículo](https://arxiv.org/abs/2010.03759).
   Motiva el indicador de energía sobre logits. No se trasladan sus resultados
   a Animals-10 ni se afirma superioridad de energía en este proyecto.
9. Streamlit, [App testing](https://docs.streamlit.io/develop/api-reference/app-testing),
   [navegación](https://docs.streamlit.io/develop/api-reference/navigation)
   y documentación local de la versión 1.68.0.
10. Plotly, [gráficos de dispersión en Python](https://plotly.com/python/line-and-scatter/).
    Exploración 2D/3D y selección de observaciones.
11. Repositorio académico [wendyalda/Machine-Learning](https://github.com/wendyalda/Machine-Learning),
    commit local de partida `5385671`. Notebooks, particiones, modelo recuperado
    y artefactos originales constituyen la fuente primaria de la línea base.

La distribución Animals-10 fue aportada por el proyecto original. Esta ampliación
no descargó ni redistribuyó sus fotografías; antes de obtener o distribuir un
corpus adicional debe registrarse su procedencia/licencia en el manifiesto.

## Recursos primarios recuperados en la etapa 2

- [Drive 1: extracción y preprocesamiento](https://drive.google.com/drive/folders/1RNpeEn_BRMkJHA6wK1-UX-igv8OpyJQ1).
- [Drive 2: evaluación no supervisada](https://drive.google.com/drive/folders/1sfFubrGZLryqI00dwqbnBCTllKiZb0ew).
- [ZIP original Animals-10](https://drive.google.com/file/d/1fIXSMdMmoJgKjM5jlEHigflY2kEx3gWY/view).
  Se utilizó el archivo local ya descargado; sus hashes coinciden con metadatos Drive.
- [FAQ oficial de Colab](https://research.google.com/colaboratory/faq.html):
  recursos variables y sin garantía de disponibilidad. No se midió su velocidad
  en este proyecto; la comparación de viabilidad usa mediciones reales de CPU
  y distingue las proyecciones de tiempos observados.

Los notebooks canónicos y sus hashes figuran en
[INVENTARIO_RECURSOS.md](INVENTARIO_RECURSOS.md).
