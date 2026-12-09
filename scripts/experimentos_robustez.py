"""Nueve curvas pareadas sobre una muestra fija val/test, con Grad-CAM real."""
import argparse
import numpy as np
import pandas as pd
from modulos.cnn_inference import CNNInferencia
from modulos.config import CNN_PATH
from modulos.datos import cargar_particion, abrir_imagen, huella_filas
from modulos.robustez import experimentar, NIVELES, transformar
from modulos.gradcam import GradCAM
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--modelo',default=str(CNN_PATH))
    p.add_argument('--tipo',choices=['cnn','mobilenet'],default='cnn')
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--compilado',action='store_true',help='tf.function y cinco calentamientos; usar igual en ambos modelos')
    args = p.parse_args()
    df = cargar_particion(args.split, exigir_imagenes=True).sample(args.n, random_state=42)
    images = [abrir_imagen(path) for path in df.ruta_local]
    model = CNNInferencia(args.modelo,args.tipo)
    predict=model.probabilidades
    if args.compilado:
        import tensorflow as tf
        network=model.modelo
        if network is None:raise FileNotFoundError(model.error)
        infer=tf.function(lambda batch:network(batch,training=False),reduce_retracing=True)
        def predict(image):return infer(model.preprocesar_imagen(image)).numpy()[0]
    for image in images[:5]:predict(image)
    out = nueva_ejecucion('robustez_nueve')
    df[['ruta','etiqueta']].to_csv(out / f'muestra_{args.split}.csv', index=False)
    summaries, details = [], []
    for name in NIVELES:
        print(f'Robustez: {name}, {len(images)} imágenes', flush=True)
        result, detail = experimentar(images, predict, name, etiquetas=df.etiqueta.to_numpy(), ids=df.ruta.tolist(), particion=args.split)
        summaries.append(result)
        details.append(detail.assign(transformacion=name))
        pd.concat(summaries).to_csv(out / 'robustez.csv', index=False)
    pd.concat(details).to_csv(out / 'detalle.csv', index=False)
    cam = GradCAM(model.modelo)
    demonstrations = []
    # Selección predefinida: primera imagen de la muestra, dos perturbaciones.
    image = images[0]
    target = int(model.probabilidades(image).argmax())
    for name, level in [('Original', None), ('Brillo', 0.5), ('Oclusión', 0.2)]:
        changed = image if level is None else transformar(image, name, level)
        r = cam.generar(model.preprocesar_imagen(changed), target)
        _, overlay = cam.visualizar(changed, r['mapa'])
        overlay.save(out / (name.lower()+'_gradcam.png'))
        demonstrations.append({'transformacion':name, 'nivel':level, 'clase_objetivo':target,
            'capa':r['capa'], 'dimensiones':r['dimensiones'], 'sin_activaciones':r['sin_activaciones'],
            'mapa_finito':bool(np.isfinite(r['mapa']).all()),
            'max_error_probabilidades':float(np.abs(r['probabilidades']-model.probabilidades(changed)).max())})
    guardar_json(out / 'gradcam_real.json', {'ruta':df.ruta.iloc[0], 'casos':demonstrations})
    guardar_json(out / 'protocolo.json', {'n':len(df), 'particion':args.split, 'semilla':42,
        'filas_sha256':huella_filas(df), 'modelo_sha256':sha256(args.modelo),'tipo':args.tipo,
        'ejecucion':'tf.function' if args.compilado else 'eager','calentamientos':5,
        'preprocesamiento':'Pillow RGB con EXIF; perturbaciones en resolución original; resize TensorFlow bilinear',
        'diseno':'Misma muestra y niveles predefinidos para todas las perturbaciones; sin ajuste con test'})
    print(out, flush=True)


if __name__ == '__main__':
    main()
