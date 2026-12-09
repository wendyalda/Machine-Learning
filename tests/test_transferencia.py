import numpy as np
import pytest
from PIL import Image
from modulos.transferencia import crear_mobilenet, habilitar_fine_tuning
from modulos.cnn_inference import CNNInferencia
from modulos.gradcam import GradCAM


def test_mobilenet_sin_descarga_y_gradcam():
    # pesos=None comprueba el grafo, no representa un modelo entrenado.
    import keras
    model, backbone = crear_mobilenet(pesos=None, tamano=32)
    assert all(not model.get_layer(name).trainable for name in backbone)
    habilitar_fine_tuning(model, backbone, 20)
    assert any(model.get_layer(n).trainable for n in backbone[-20:])
    assert all(not l.trainable for l in model.layers if isinstance(l, keras.layers.BatchNormalization))
    im = Image.new("RGB", (32, 32), (40, 180, 80))
    p = CNNInferencia(tipo="mobilenet", modelo=model)
    before = p.probabilidades(im)
    assert p.extraer(im).shape == (1, 256)
    x = p.preprocesar_imagen(im)
    assert -1 <= x.min() <= x.max() <= 1
    r = GradCAM(model).generar(x)
    assert r["mapa"].shape == (1, 1) and np.isfinite(r["mapa"]).all()
    np.testing.assert_allclose(before, p.probabilidades(im), atol=1e-7)


def test_mobilenet_cantidad_capas_invalida():
    with pytest.raises(ValueError):
        habilitar_fine_tuning(None, [], 1)
