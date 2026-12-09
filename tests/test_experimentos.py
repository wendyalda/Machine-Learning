import numpy as np
import pandas as pd
import pytest
from PIL import Image
from modulos.robustez import transformar, experimentar, NIVELES
from modulos.agrupamiento import ajustar_agrupamiento, metricas_clusters, proyector, predecir_dbscan, composicion
from modulos.similitud import BuscadorVisual
from modulos.incertidumbre import scores_probabilidades, calibrar, estado, evaluar_ood, DistanciasReferencia
from modulos.diagnostico import diagnosticar


def test_transformaciones_y_ruido():
    im = Image.fromarray(np.arange(32 * 40 * 3, dtype=np.uint8).reshape(32, 40, 3))
    for tipo, niveles in NIVELES.items():
        for nivel in niveles:
            changed = transformar(im, tipo, nivel)
            assert changed.size == im.size and changed.mode == "RGB"
    a = transformar(im, "Ruido gaussiano", 20, 42)
    np.testing.assert_array_equal(a, transformar(im, "Ruido gaussiano", 20, 42))
    assert not np.array_equal(a, transformar(im, "Ruido gaussiano", 20, 43))
    for tipo, nivel in [("Brillo", 1), ("Oclusión", 0), ("Ruido gaussiano", 0), ("Escala de grises", 0), ("Resolución", 1)]:
        np.testing.assert_array_equal(im, transformar(im, tipo, nivel))
    with pytest.raises(ValueError):
        transformar(im, "Oclusión", 2)


def test_experimento_pareado():
    def predict(im):
        v = np.asarray(im).mean() / 255
        return [v, 1 - v]
    images = [Image.new("RGB", (8, 8), (200, 200, 200)), Image.new("RGB", (8, 8), (50, 50, 50))]
    df, detail = experimentar(images, predict, "Brillo", [1, 0], [0, 1])
    assert df.iloc[0].tasa_cambio == 0 and df.iloc[0].accuracy == 1
    assert df.iloc[1].tasa_cambio == 0.5
    assert len(detail) == 4


@pytest.fixture
def grupos():
    rng = np.random.default_rng(42)
    x = np.r_[rng.normal(-4, 0.1, (30, 5)), rng.normal(4, 0.1, (30, 5))]
    return x, np.repeat([0, 1], 30)


@pytest.mark.parametrize("algoritmo", ["K-Means", "Ward", "DBSCAN", "HDBSCAN"])
def test_clusters(grupos, algoritmo):
    x, y = grupos
    model, labels, elapsed = ajustar_agrupamiento(x, algoritmo, k=2, eps=0.8, min_cluster_size=10, min_samples=5)
    m = metricas_clusters(x, labels, y)
    assert m["grupos"] == 2 and m["ARI"] == 1 and m["pureza"] == 1 and elapsed >= 0
    if algoritmo == "DBSCAN":
        assert predecir_dbscan(model, [[100] * 5])[0] == -1


def test_ruido_y_proyeccion_train(grupos):
    x, y = grupos
    m = metricas_clusters(x, np.full(len(x), -1), y)
    assert m["cobertura"] == 0 and m["silhouette"] is None and m["ARI"] is None
    p = proyector(x[:40], "PCA", 3)
    assert p.n_samples_ == 40 and p.transform(x[40:]).shape == (20, 3)
    counts, purity = composicion([0, 0, 1], pd.Series([0, 1, 1], index=[20, 40, 60]))
    assert counts.to_numpy().sum() == 3 and purity.loc[0] == 0.5


def test_recuperacion_y_denominadores():
    meta = pd.DataFrame({"ruta": ["a", "b", "c"], "etiqueta": [0, 0, 1], "conjunto": "train"})
    search = BuscadorVisual([[1, 0], [0.9, 0.1], [0, 1]], meta)
    result, _ = search.buscar([1, 0], 2, excluir="a")
    assert result.ruta.tolist() == ["b", "c"]
    assert result.similitud_coseno.iloc[0] > result.similitud_coseno.iloc[1]
    qmeta = pd.DataFrame({"ruta": ["q"], "etiqueta": [0], "conjunto": "val"})
    r = search.evaluar([[1, 0]], qmeta, k=1).iloc[0]
    assert r.precision_at_k == 1 and r.recall_at_k == 0.5 and r.ap_at_k == 0.5
    with pytest.raises(ValueError):
        BuscadorVisual([[1, 0]], qmeta)


def test_ood_calibracion_sin_fuga(grupos):
    p = [[0.99, 0.01], [0.5, 0.5]]
    scores = scores_probabilidades(p, np.log(p))
    assert scores["entropia"][0] < scores["entropia"][1]
    cal = calibrar(np.linspace(0, 1, 100), "distancia", "fixture-val")
    assert "fuera" in estado(2, cal)
    assert "compatible" in estado(0, cal)
    assert "Sin calibración" in estado(2)
    with pytest.raises(ValueError):
        calibrar(np.arange(100), "x", "test", particion="test")
    m = evaluar_ood([0, 0.1], [1, 2], 0.5)
    assert m["AUROC"] == 1 and m["aceptacion_incorrecta_OOD"] == 0
    x, y = grupos
    ref = DistanciasReferencia().fit(x, y)
    assert ref.scores([[100] * 5])["distancia_vecino"][0] > 50
    with pytest.raises(ValueError):
        DistanciasReferencia().fit(x, y, "test")


def test_diagnostico_cuantificable():
    neighbors = pd.DataFrame({"etiqueta": [0, 1, 1]})
    r = diagnosticar([0.8, 0.2], neighbors, alternativa=[0.1, 0.9])
    assert any("Desacuerdo" in x["observacion"] for x in r)
    assert any("33.3%" in x["observacion"] for x in r)


def test_umap_ajuste_train_y_transformacion(grupos):
    x, _ = grupos
    first = proyector(x[:40], "UMAP", 2, n_neighbors=5)
    np.testing.assert_allclose(first._raw_data, x[:40].astype(np.float32))
    z = first.transform(x[40:])
    assert first.embedding_.shape == (40, 2) and z.shape == (20, 2)
    assert np.isfinite(z).all()
    second = proyector(x[:40], "UMAP", 2, n_neighbors=5)
    np.testing.assert_array_equal(first.embedding_, second.embedding_)
