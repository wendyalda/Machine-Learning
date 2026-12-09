"""Contrato trazable de corpus OOD independiente; no crea etiquetas ficticias."""
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
import pandas as pd
from .config import CLASES,CLASES_ORIGEN
from .datos import abrir_imagen
from .recursos import hashes_archivo

COLUMNAS_OOD=['ruta','tipo','categoria','origen','autor','licencia','licencia_url','grupo_fuga','particion','sha256','revisado_visual']
TIPOS_OOD=['animal_desconocido','objeto']


def validar_corpus_ood(manifest,base,hashes_id,min_eval_por_grupo=20):
    if manifest.empty or not set(COLUMNAS_OOD)<=set(manifest):
        raise ValueError('Corpus vacío o incompleto: faltan columnas de procedencia/revisión.')
    if manifest[COLUMNAS_OOD].isna().any().any() or any(manifest[c].astype(str).str.strip().eq('').any() for c in COLUMNAS_OOD):
        raise ValueError('Hay imágenes pendientes sin ruta, fuente, autor, licencia, hash o revisión.')
    if not manifest.tipo.isin(TIPOS_OOD).all() or not manifest.particion.isin(['calibracion','evaluacion']).all():
        raise ValueError('Tipos/particiones OOD inválidos; demostraciones no se usan para estimar métricas.')
    if not manifest.revisado_visual.astype(str).str.casefold().isin(['true','si','sí','1']).all():
        raise ValueError('Falta revisar visualmente alguna imagen.')
    known={s.casefold() for s in CLASES+CLASES_ORIGEN}
    if manifest.categoria.astype(str).str.casefold().isin(known).any():
        raise ValueError('Se declaró una categoría conocida como OOD.')
    for column in ['origen','licencia_url']:
        if any(urlparse(str(v)).scheme!='https' or not urlparse(str(v)).netloc for v in manifest[column]):
            raise ValueError('Las fuentes y licencias requieren URLs HTTPS verificables.')
    if (manifest.groupby('grupo_fuga').particion.nunique()>1).any():
        raise ValueError('Una misma serie/sujeto/fuente agrupada aparece en calibración y evaluación.')
    for kind in TIPOS_OOD:
        if int(((manifest.tipo==kind)&(manifest.particion=='evaluacion')).sum())<min_eval_por_grupo:
            raise ValueError(f'Faltan imágenes de evaluación del grupo {kind}; mínimo piloto {min_eval_por_grupo}.')
    seen=set();paths=[]
    for row in manifest.itertuples():
        path=(Path(base)/row.ruta).resolve()
        if not path.is_file():raise FileNotFoundError(f'Fotografía ausente: {row.ruta}')
        abrir_imagen(path)
        digest=hashes_archivo(path)['sha256']
        if digest!=row.sha256:raise ValueError('Hash de imagen diferente del declarado.')
        if digest in hashes_id:raise ValueError('El corpus OOD contiene una imagen ID del proyecto.')
        if digest in seen:raise ValueError('Fotografía duplicada en el corpus OOD, incluso entre grupos/particiones.')
        seen.add(digest);paths.append(str(path))
    return manifest.assign(ruta_local=paths)
