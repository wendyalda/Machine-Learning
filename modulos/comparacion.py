"""Comparaciones pareadas: identidad y etiquetas antes que cifras de rendimiento."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from .metricas import validar_probabilidades


def alinear_predicciones(meta_a,probs_a,meta_b,probs_b):
    required={'ruta','etiqueta','conjunto'}
    if not required<=set(meta_a) or not required<=set(meta_b):raise ValueError('Metadatos incompletos.')
    if meta_a.ruta.duplicated().any() or meta_b.ruta.duplicated().any():raise ValueError('Identidades duplicadas.')
    if set(meta_a.ruta)!=set(meta_b.ruta):raise ValueError('Los modelos no se evaluaron sobre las mismas observaciones.')
    order=pd.Series(np.arange(len(meta_b)),index=meta_b.ruta).loc[meta_a.ruta].to_numpy()
    other=meta_b.iloc[order].reset_index(drop=True)
    base=meta_a.reset_index(drop=True)
    if not np.array_equal(base.etiqueta,other.etiqueta) or not np.array_equal(base.conjunto,other.conjunto):
        raise ValueError('Etiquetas o particiones incompatibles entre modelos.')
    a,b=validar_probabilidades(probs_a),validar_probabilidades(probs_b)[order]
    if len(a)!=len(base) or len(b)!=len(base):raise ValueError('Cantidad de predicciones incompatible.')
    return base,a,b


def cambios_pareados(y,p_a,p_b):
    y=np.asarray(y)
    a,b=np.asarray(p_a).argmax(1),np.asarray(p_b).argmax(1)
    correct_a,correct_b=a==y,b==y
    fixed=int((~correct_a&correct_b).sum());new_errors=int((correct_a&~correct_b).sum())
    discordant=fixed+new_errors
    return {'n':len(y),'corrige_CNN':fixed,'nuevos_errores_mobile':new_errors,
        'ambos_correctos':int((correct_a&correct_b).sum()),'ambos_incorrectos':int((~correct_a&~correct_b).sum()),
        'desacuerdos_clase':int((a!=b).sum()),
        'McNemar_binomial_exacto_p':float(binomtest(fixed,discordant,0.5).pvalue) if discordant else 1.0}
