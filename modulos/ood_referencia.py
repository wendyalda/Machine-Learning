"""Referencia geométrica reutilizable sobre el PCA histórico disponible."""
import numpy as np
from .datos import cargar_features, columnas_pca, huella_filas
from .incertidumbre import DistanciasReferencia, calibrar
from .incertidumbre import Calibracion
from .config import recurso_local, CNN_PATH, MOBILE_PATH, MODELOS_DIR
import json
import hashlib


def calibraciones_probabilidades(tipo='cnn'):
    root = recurso_local('calibracion_interfaz_'+tipo) or (recurso_local('calibracion_probabilidades_cnn') if tipo=='cnn' else None)
    if root is None:
        return {}
    values = json.loads((root/'calibracion.json').read_text())
    model_path=CNN_PATH if tipo=='cnn' else MOBILE_PATH
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != values['modelo_sha256']:
        raise ValueError('La calibración no corresponde al modelo CNN actual.')
    return {name:Calibracion(**item) for name,item in values['indicadores'].items()
            if name in {'1-max_softmax','entropia','energia'}}


def preparar_referencia(tipo='cnn',modelo=None):
    import joblib
    import pandas as pd
    from .representaciones import verificar_modelo_representacion
    root=recurso_local('embeddings_'+tipo)
    if root is None:raise FileNotFoundError('Faltan embeddings train del modelo.')
    verificar_modelo_representacion(root,modelo or (CNN_PATH if tipo=='cnn' else MOBILE_PATH))
    df=pd.read_csv(root/'metadata.csv')
    x=np.load(root/'features.npy',mmap_mode='r');mask=df.conjunto=='train'
    pca=joblib.load(MODELOS_DIR/'pca_model.joblib' if tipo=='cnn' else root/'pca_nuevo.joblib')
    reference=DistanciasReferencia().fit(pca.transform(x[mask]),df.loc[mask,'etiqueta'])
    return reference,pca


def cinco_scores(features,probabilidades,logits,referencia,pca):
    from .incertidumbre import scores_probabilidades
    return {**scores_probabilidades(probabilidades,logits),**referencia.scores(pca.transform(features))}


def referencia_geometrica(tipo='cnn'):
    root=recurso_local('calibracion_interfaz_'+tipo)
    if root is not None:
        values=json.loads((root/'calibracion.json').read_text())
        path=CNN_PATH if tipo=='cnn' else MOBILE_PATH
        if hashlib.sha256(path.read_bytes()).hexdigest()!=values['modelo_sha256']:
            raise ValueError('La calibración geométrica no corresponde al modelo.')
        reference,_=preparar_referencia(tipo)
        return reference,{name:Calibracion(**item) for name,item in values['indicadores'].items() if name.startswith('distancia_')}
    if tipo!='cnn':raise FileNotFoundError('Falta calibración geométrica val-ID de MobileNetV2; ejecute scripts.calibrar_interfaz.')
    df = cargar_features()
    cols = columnas_pca(df)
    train, val = [df[df.conjunto == s] for s in ("train", "val")]
    ref = DistanciasReferencia().fit(train[cols].to_numpy(np.float32), train.etiqueta.to_numpy())
    scores = ref.scores(val[cols].to_numpy(np.float32))
    calibration = {name: calibrar(values, name, huella_filas(val)) for name, values in scores.items()}
    return ref, calibration
