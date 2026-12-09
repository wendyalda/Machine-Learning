import io
import numpy as np
import pytest
from PIL import Image
from modulos.cnn_inference import CNNInferencia
from modulos.config import CNN_PATH, resolver_imagen
from modulos.datos import abrir_imagen, verificar_particiones, cargar_features, columnas_pca
from modulos.metricas import metricas_historicas, evaluar_clasificacion
from modulos.gradcam import GradCAM
from modulos.unsupervised_inference import UnsupervisedInference


@pytest.fixture(scope="module")
def predictor():
    if not CNN_PATH.is_file():
        pytest.skip("CNN original opcional ausente")
    return CNNInferencia()


@pytest.fixture
def imagen():
    # Patrón técnico explícitamente sintético; no mide accuracy con animales.
    x = np.indices((173, 211)).sum(axis=0) % 256
    return Image.fromarray(np.stack([x, x // 2, 255 - x], axis=-1).astype("uint8"))


def test_ausencia_e_imagen_invalida(tmp_path):
    p = CNNInferencia(tmp_path / "ausente.keras")
    assert p.predecir(Image.new("RGB", (16, 16))) is None
    with pytest.raises(ValueError):
        abrir_imagen(io.BytesIO(b"no es imagen"))
    with pytest.raises(ValueError):
        p.preprocesar_imagen(None)


def test_preprocesamiento_prediccion_embeddings(predictor, imagen):
    x = predictor.preprocesar_imagen(imagen.convert("L"))
    assert x.shape == (1, 128, 128, 3) and x.dtype == np.float32
    assert 0 <= x.min() <= x.max() <= 1
    p = predictor.probabilidades(imagen)
    np.testing.assert_allclose(p.sum(), 1, atol=1e-6)
    assert np.isfinite(p).all() and (p >= 0).all()
    assert predictor.extraer(imagen).shape == (1, 256)
    import tensorflow as tf
    np.testing.assert_allclose(tf.nn.softmax(predictor.logits(imagen)), p, atol=1e-6)


def test_gradcam_inmutable(predictor, imagen):
    p = predictor.probabilidades(imagen)
    weights = [v.numpy().copy() for v in predictor.modelo.weights]
    cam = GradCAM(predictor.modelo)
    for cls in [None, 0, 9]:
        r = cam.generar(predictor.preprocesar_imagen(imagen), cls)
        assert r["mapa"].shape == (12, 12)
        assert np.isfinite(r["mapa"]).all()
        assert 0 <= r["mapa"].min() <= r["mapa"].max() <= 1
        np.testing.assert_allclose(r["probabilidades"], p, atol=1e-7)
        assert cam.visualizar(imagen, r["mapa"])[1].size == imagen.size
    for cls in [-1, 10, 0.5, True]:
        with pytest.raises(ValueError):
            cam.generar(predictor.preprocesar_imagen(imagen), cls)
    for old, current in zip(weights, predictor.modelo.weights):
        np.testing.assert_array_equal(old, current.numpy())
    np.testing.assert_array_equal(p, predictor.probabilidades(imagen))


def test_gradcam_sin_positivos():
    import tensorflow as tf
    m = tf.keras.Sequential([tf.keras.Input((8, 8, 3)),
        tf.keras.layers.Conv2D(2, 3, kernel_initializer="zeros", bias_initializer="zeros"),
        tf.keras.layers.GlobalAveragePooling2D(), tf.keras.layers.Dense(10, activation="softmax")])
    r = GradCAM(m).generar(np.zeros((1, 8, 8, 3), np.float32))
    assert r["sin_activaciones"] and np.count_nonzero(r["mapa"]) == 0


def test_pca_kmeans(predictor, imagen):
    motor = UnsupervisedInference(predictor=predictor)
    r = motor.procesar_e_inferir(imagen)
    assert r["features_pca"].shape == (1, 65)
    assert 0 <= r["cluster_k10"] < 10 and 0 <= r["cluster_k7"] < 7
    assert np.isfinite(r["distancias_todas"]).all()


def test_datos_historicos_y_particiones():
    frames = verificar_particiones()
    assert [len(frames[s]) for s in ("train", "val", "test")] == [20943, 2618, 2618]
    df = cargar_features()
    assert len(df) == 26179 and len(columnas_pca(df)) == 65
    m = metricas_historicas()
    assert m["Accuracy"] == pytest.approx(0.6489686783804431)
    assert m["F1_ponderado"] > m["F1_macro"]


def test_resolver_colab_windows(tmp_path):
    folder = tmp_path / "cane"
    folder.mkdir()
    p = folder / "a.jpg"
    p.touch()
    assert resolver_imagen("/content/animals10/raw-img/cane/a.jpg", tmp_path) == p
    assert resolver_imagen(r"C:\datos\raw-img\cane\a.jpg", tmp_path) == p
    assert resolver_imagen("cane/no.jpg", tmp_path) is None


def test_metricas_sin_datos_inventados():
    r = evaluar_clasificacion([0, 1], [[0.8, 0.2], [0.7, 0.3]])
    assert r["Accuracy"] == 0.5
    assert r["F1_macro"] == pytest.approx(1 / 3)
    assert "Precision_ponderada" in r
    with pytest.raises(ValueError):
        evaluar_clasificacion([0], [[0.8, 0.8]])


def test_gradcam_fotografia_real_si_existe(predictor):
    from modulos.datos import cargar_particion
    row = cargar_particion("val").iloc[0]
    path = resolver_imagen(row.ruta)
    if path is None:
        pytest.skip("Fotografías Animals-10 ausentes; no se sustituye por una imagen simulada")
    image = abrir_imagen(path)
    r = GradCAM(predictor.modelo).generar(predictor.preprocesar_imagen(image))
    assert np.isfinite(r["mapa"]).all()
    np.testing.assert_allclose(r["probabilidades"], predictor.probabilidades(image), atol=1e-6)


def test_representaciones_alineadas_y_modelo_correspondiente(tmp_path, monkeypatch):
    import hashlib
    import json
    import joblib
    import pandas as pd
    from sklearn.decomposition import PCA
    from modulos.datos import huella_filas
    from modulos.representaciones import cargar_representacion, verificar_modelo_representacion
    frames = {s: pd.DataFrame({"ruta": [f"{s}/{i}.jpg" for i in range(n)],
                               "etiqueta": np.arange(n) % 2}) for s, n in [("train", 4), ("val", 2), ("test", 2)]}
    monkeypatch.setattr("modulos.representaciones.verificar_particiones", lambda: frames)
    metadata = pd.concat([f.assign(conjunto=s) for s, f in frames.items()], ignore_index=True)
    raw = np.random.default_rng(42).normal(size=(8, 3)).astype(np.float32)
    pca = PCA(n_components=2).fit(raw[:4])
    metadata.to_csv(tmp_path / "metadata.csv", index=False)
    np.savez_compressed(tmp_path / "embeddings.npz", features=raw)
    joblib.dump(pca, tmp_path / "pca_nuevo.joblib")
    model_file = tmp_path / "modelo_de_prueba.keras"
    model_file.write_bytes(b"fixture de procedencia, no modelo entrenado")
    provenance = {"tipo": "mobilenet", "filas": huella_filas(metadata),
                  "modelo_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest()}
    (tmp_path / "procedencia.json").write_text(json.dumps(provenance))
    df, reduced, _, kind = cargar_representacion(tmp_path)
    np.testing.assert_allclose(reduced, pca.transform(raw))
    assert kind == "mobilenet" and df.ruta.tolist() == metadata.ruta.tolist()
    np.testing.assert_array_equal(cargar_representacion(tmp_path, False)[1], raw)
    verificar_modelo_representacion(tmp_path, model_file)
    model_file.write_bytes(b"otro modelo")
    with pytest.raises(ValueError, match="no corresponde"):
        verificar_modelo_representacion(tmp_path, model_file)
    metadata.iloc[::-1].to_csv(tmp_path / "metadata.csv", index=False)
    with pytest.raises(ValueError, match="huella"):
        cargar_representacion(tmp_path)
