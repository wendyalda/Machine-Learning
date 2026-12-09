"""Salidas conjuntas sobre fotografías con el mismo preprocesamiento de la UI."""
import numpy as np
import tensorflow as tf
from .datos import abrir_imagen
from .metricas import validar_probabilidades


def analizar_rutas_interfaz(predictor,rutas,batch_size=32):
    if predictor.modelo is None:raise ValueError('Modelo ausente.')
    infer=getattr(predictor,'_analisis_interfaz_compilado',None)
    if infer is None:
        analysis=predictor.modelo_analisis()
        infer=tf.function(lambda x:analysis(x,training=False),
            input_signature=[tf.TensorSpec([None,*predictor.modelo.input_shape[1:]],tf.float32)])
        predictor._analisis_interfaz_compilado=infer
    blocks_e,blocks_p=[],[]
    paths=list(rutas)
    if not paths:raise ValueError('No hay fotografías para analizar.')
    for start in range(0,len(paths),batch_size):
        batch=np.concatenate([predictor.preprocesar_imagen(abrir_imagen(p)) for p in paths[start:start+batch_size]])
        e,p=infer(batch)
        blocks_e.append(e.numpy());blocks_p.append(p.numpy())
    features=np.concatenate(blocks_e);probs=validar_probabilidades(np.concatenate(blocks_p))
    final=predictor.modelo.layers[-1]
    logits=features@final.kernel.numpy()
    if final.use_bias:logits+=final.bias.numpy()
    from scipy.special import softmax
    if not np.allclose(softmax(logits,axis=1),probs,atol=1e-5):raise ValueError('Logits y probabilidades incompatibles.')
    return features,probs,logits
