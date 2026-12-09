import argparse
from pathlib import Path
from datetime import datetime, timezone
import keras
import numpy as np
from modulos.config import EXPERIMENTOS_DIR, guardar_recurso_local
from modulos.paquetes import importar_paquete, hash_file


def main():
    p=argparse.ArgumentParser(description='Importa resultados propios verificados, sin reemplazar originales.')
    p.add_argument('--zip',required=True);p.add_argument('--activar',action='store_true')
    a=p.parse_args()
    dest=EXPERIMENTOS_DIR/f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_importado_mobilenet'
    manifest=importar_paquete(a.zip,dest)
    path=dest/'entrenamiento/mobilenetv2_animales.keras'
    if hash_file(path)!=manifest['modelo_sha256']:
        raise ValueError('Modelo diferente del declarado.')
    model=keras.models.load_model(path,compile=False)
    if model.input_shape[1:]!=(128,128,3) or model.output_shape[-1]!=10 or model.get_layer('embedding').units!=256:
        raise ValueError('Arquitectura importada incompatible.')
    probs=model(np.zeros((1,128,128,3),np.float32),training=False).numpy()
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(1),1):raise ValueError('Salida inválida.')
    if a.activar:
        guardar_recurso_local('modelo_mobilenet',path)
        guardar_recurso_local('embeddings_mobilenet',dest/'embeddings')
    print(f'Paquete importado: {dest}. Reinicie Streamlit si lo activó.')


if __name__=='__main__':main()
