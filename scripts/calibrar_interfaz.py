"""Calibra cinco indicadores sólo con val-ID usando el preprocesamiento de UI."""
import argparse
from modulos.config import CNN_PATH,MOBILE_PATH,guardar_recurso_local
from modulos.cnn_inference import CNNInferencia
from modulos.datos import cargar_particion,huella_filas
from modulos.evaluacion import analizar_rutas_interfaz
from modulos.ood_referencia import preparar_referencia,cinco_scores
from modulos.incertidumbre import calibrar
from scripts.comun import nueva_ejecucion,guardar_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tipo',choices=['cnn','mobilenet'],default='cnn')
    args=p.parse_args();path=CNN_PATH if args.tipo=='cnn' else MOBILE_PATH
    model=CNNInferencia(path,args.tipo);ref,pca=preparar_referencia(args.tipo,path)
    val=cargar_particion('val',exigir_imagenes=True)
    values=cinco_scores(*analizar_rutas_interfaz(model,val.ruta_local),ref,pca)
    out=nueva_ejecucion('calibracion_interfaz_'+args.tipo)
    guardar_json(out/'calibracion.json',{'modelo_sha256':sha256(path),'n':len(val),
        'indicadores':{name:calibrar(v,name,huella_filas(val)).to_dict() for name,v in values.items()},
        'preprocesamiento':'Pillow RGB/EXIF y resize TensorFlow bilinear, igual a UI',
        'test_consultado':False,'OOD_evaluado':False,'referencia_geometrica':'train, PCA original para CNN / PCA train para MobileNetV2'})
    guardar_recurso_local('calibracion_interfaz_'+args.tipo,out);print(out,flush=True)


if __name__=='__main__':main()
