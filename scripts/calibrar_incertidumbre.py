"""Cuantiles de scores ID en val; prueba ID sólo evalúa umbrales ya fijados."""
import numpy as np
import pandas as pd
from modulos.config import CNN_PATH, recurso_local, guardar_recurso_local
from modulos.cnn_inference import CNNInferencia
from modulos.incertidumbre import scores_probabilidades, calibrar
from modulos.datos import huella_filas
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def main():
    root = recurso_local('embeddings_cnn')
    if root is None:
        raise FileNotFoundError('Faltan representaciones de la CNN.')
    metadata = pd.read_csv(root/'metadata.csv')
    raw = np.load(root/'features.npy',mmap_mode='r')
    probs = np.load(root/'probabilidades.npy',mmap_mode='r')
    predictor = CNNInferencia()
    if predictor.modelo is None:
        raise FileNotFoundError(predictor.error or 'CNN no disponible.')
    final = predictor.modelo.layers[-1]
    # Dropout desactivado: Dense2 es también la entrada efectiva de Dense3.
    logits = raw @ final.kernel.numpy() + final.bias.numpy()
    from scipy.special import softmax
    max_error = float(np.abs(softmax(logits,axis=1)-probs).max())
    if max_error > 1e-5:
        raise ValueError('Los logits reconstruidos no coinciden con las probabilidades guardadas.')
    val = metadata.conjunto.to_numpy()=='val'
    test = metadata.conjunto.to_numpy()=='test'
    values = scores_probabilidades(probs[val],logits[val])
    final_values = scores_probabilidades(probs[test],logits[test])
    calibrations = {name:calibrar(scores,name,huella_filas(metadata.loc[val])) for name,scores in values.items()}
    out = nueva_ejecucion('calibracion_ID_probabilidades')
    guardar_json(out/'calibracion.json',{'modelo_sha256':sha256(CNN_PATH),'max_error_softmax_logits':max_error,
        'particion_calibracion':'val','n':int(val.sum()),'indicadores':{name:c.to_dict() for name,c in calibrations.items()},
        'rechazo_ID_test':{name:float((final_values[name]>c.rechazo).mean()) for name,c in calibrations.items()},
        'test_ID_filas':huella_filas(metadata.loc[test]),'OOD_evaluado':False})
    guardar_recurso_local('calibracion_probabilidades_cnn',out)
    print(out,flush=True)


if __name__=='__main__':
    main()
