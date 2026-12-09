import numpy as np
from PIL import Image
from modulos.cnn_inference import CNNInferencia
from modulos.evaluacion import analizar_rutas_interfaz
from modulos.datos import abrir_imagen


def test_salidas_batched_equivalen_a_interfaz_y_logit_real(tmp_path):
    paths=[]
    for i in range(3):
        path=tmp_path/f'{i}.png';Image.new('RGB',(45+i*9,51),(30+i*70,90,130)).save(path);paths.append(path)
    model=CNNInferencia()
    e,p,z=analizar_rutas_interfaz(model,paths,batch_size=2)
    ee,pp,zz=analizar_rutas_interfaz(model,paths,batch_size=1)
    np.testing.assert_allclose(e,ee,atol=2e-5)
    np.testing.assert_allclose(p,pp,atol=2e-5)
    np.testing.assert_allclose(z,zz,atol=2e-5)
    for i,path in enumerate(paths):
        image=abrir_imagen(path)
        np.testing.assert_allclose(p[i],model.probabilidades(image),atol=2e-5)
        np.testing.assert_allclose(z[i],model.logits(image),atol=2e-5)
