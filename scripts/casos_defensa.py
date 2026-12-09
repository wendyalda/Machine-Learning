"""Casos ilustrativos deterministas; selección en val, sin inferencia poblacional."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from modulos.config import BASE_DIR,CLASES,CNN_PATH,MOBILE_PATH,recurso_local,guardar_recurso_local
from modulos.cnn_inference import CNNInferencia
from modulos.datos import cargar_particion,abrir_imagen,resolver_imagen,huella_filas
from modulos.similitud import BuscadorVisual
from modulos.representaciones import cargar_representacion
from modulos.gradcam import GradCAM
from modulos.evaluacion import analizar_rutas_interfaz
from modulos.ood_referencia import calibraciones_probabilidades,preparar_referencia,cinco_scores
from modulos.incertidumbre import estado
from scripts.comun import nueva_ejecucion,guardar_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--robustez',required=True)
    args=p.parse_args();robust=Path(args.robustez)
    details=pd.read_csv(robust/'detalle.csv')
    rates=details.assign(cambio=lambda d:d.original!=d.transformada).groupby('id',sort=True).cambio.mean()
    val=cargar_particion('val',exigir_imagenes=True)
    cohort=pd.read_csv(robust/'muestra_val.csv')
    sample=val.set_index('ruta',drop=False).loc[cohort.ruta].reset_index(drop=True)
    cnn=CNNInferencia();features,prob,logits=analizar_rutas_interfaz(cnn,sample.ruta_local)
    correct=prob.argmax(1)==sample.etiqueta.to_numpy()
    identities={'correcta':sample.ruta.iloc[np.flatnonzero(correct)[0]],
                'incorrecta':sample.ruta.iloc[np.flatnonzero(~correct)[0]],
                'sensible':rates.idxmax(),'estable':rates.idxmin()}
    df,x,pca,_=cargar_representacion(recurso_local('embeddings_cnn'),True)
    train=df[df.conjunto=='train'];search=BuscadorVisual(x[train.index],train)
    mixed=[]
    for i,row in enumerate(sample.itertuples()):
        neighbors,_=search.buscar(pca.transform(features[[i]]),8)
        mixed.append((neighbors.etiqueta.nunique(),row.ruta))
    identities['vecinos_mixtos']=sorted(mixed,key=lambda a:(-a[0],a[1]))[0][1]
    identities['gradcam']=identities['incorrecta']
    mobile=CNNInferencia(MOBILE_PATH,'mobilenet') if MOBILE_PATH.is_file() else None
    if mobile is not None:
        _,mobile_p,_=analizar_rutas_interfaz(mobile,sample.ruta_local)
        different=np.flatnonzero(prob.argmax(1)!=mobile_p.argmax(1))
        if len(different):identities['desacuerdo_modelos']=sample.ruta.iloc[different[0]]
        for label,mask in [('mobile_corrige_cnn',(~correct)&(mobile_p.argmax(1)==sample.etiqueta.to_numpy())),
                           ('mobile_nuevo_error',correct&(mobile_p.argmax(1)!=sample.etiqueta.to_numpy()))]:
            positions=np.flatnonzero(mask)
            if len(positions):identities[label]=sample.ruta.iloc[positions[0]]
    out=nueva_ejecucion('casos_defensa');cases=[]
    ref,original_pca=preparar_referencia()
    cals=calibraciones_probabilidades()
    mobile_reference=preparar_referencia('mobilenet') if mobile is not None else None
    mobile_calibrations={}
    mobile_calibration_root=recurso_local('calibracion_interfaz_mobilenet')
    if mobile_calibration_root is not None:
        from modulos.incertidumbre import Calibracion
        mobile_calibrations={k:Calibracion(**v) for k,v in json.loads((mobile_calibration_root/'calibracion.json').read_text())['indicadores'].items()}
    geometry_root=recurso_local('calibracion_interfaz_cnn')
    from modulos.incertidumbre import Calibracion
    if geometry_root:
        cals.update({k:Calibracion(**v) for k,v in json.loads((geometry_root/'calibracion.json').read_text())['indicadores'].items()})
    external=BASE_DIR/'datos/ood/demostracion/cebra_commons.jpg'
    if external.is_file():identities['desconocida_experimental']=str(external.relative_to(BASE_DIR))
    for name,identity in identities.items():
        path=resolver_imagen(identity)
        if path is None:raise FileNotFoundError(identity)
        image=abrir_imagen(path)
        e,probs,z=analizar_rutas_interfaz(cnn,[path]);probs=probs[0]
        target=int(probs.argmax());known=name!='desconocida_experimental'
        truth=int(val.set_index('ruta').loc[identity,'etiqueta']) if known else None
        neighbors,_=search.buscar(original_pca.transform(e),8,excluir_sha256=sha256(path))
        scores=cinco_scores(e,probs[None],z,ref,original_pca)
        record={'id':name,'ruta':identity,'sha256':sha256(path),'particion':'val' if known else 'externa_demostracion',
                'clase_real':CLASES[truth] if truth is not None else 'Cebra; categoría ausente de Animals-10',
                'cnn':{'prediccion':CLASES[target],'max_softmax':float(probs.max()),'correcta':bool(target==truth) if known else None},
                'incertidumbre_cnn':{k:{'score':float(v[0]),'estado':estado(float(v[0]),cals.get(k))} for k,v in scores.items()},
                'vecinos':neighbors.to_dict(orient='records'),'categorias_vecinos':int(neighbors.etiqueta.nunique()),
                'interpretacion':'Ejemplo seleccionado para ilustrar un comportamiento; no estima rendimiento general.'}
        if known:
            part=details[details.id==identity]
            record['robustez']={'n_condiciones':len(part),'tasa_cambio':float((part.original!=part.transformada).mean()),
                'cambios':part[part.original!=part.transformada][['transformacion','nivel','original','transformada','caida_confianza']].to_dict(orient='records')}
        else:
            record['atribucion']=json.loads((external.parent/'atribucion.json').read_text())
            record['interpretacion']='Cebra revisada visualmente; una sola demostración OOD, excluida de calibración/evaluación estadística. Un score compatible no la convierte en clase conocida.'
        cams=[]
        for model_name,model in [('cnn',cnn),('mobilenet',mobile)]:
            if model is None:continue
            pr=model.probabilidades(image);pred=int(pr.argmax())
            if model_name=='mobilenet' and mobile_reference is not None:
                me,mp,mz=analizar_rutas_interfaz(model,[path])
                mr,m_pca=mobile_reference
                ms=cinco_scores(me,mp,mz,mr,m_pca)
                record['incertidumbre_mobilenet']={k:{'score':float(v[0]),'estado':estado(float(v[0]),mobile_calibrations.get(k))} for k,v in ms.items()}
            record[model_name]={'prediccion':CLASES[pred],'max_softmax':float(pr.max()),'correcta':bool(pred==truth) if known else None}
            for objective in sorted({pred,truth} if truth is not None else {pred}):
                cam=GradCAM(model.modelo);result=cam.generar(model.preprocesar_imagen(image),objective)
                _,overlay=cam.visualizar(image,result['mapa']);filename=f'{name}_{model_name}_clase{objective}.png';overlay.save(out/filename)
                cams.append({'modelo':model_name,'objetivo':CLASES[objective],'capa':result['capa'],
                    'dimensiones':result['dimensiones'],'finito':bool(np.isfinite(result['mapa']).all()),
                    'sin_activaciones':result['sin_activaciones'],'overlay':str((out/filename).relative_to(BASE_DIR)),
                    'lectura':'Activaciones positivas para el logit elegido; no prueba causal ni segmentación validada.'})
        record['gradcam']=cams;cases.append(record)
    report={'criterio':'Primer acierto/error en la muestra val seed42; extremos de cambio en las 45 condiciones predefinidas; máximo número de categorías entre ocho vecinos con desempate por ruta; primer desacuerdo val.',
        'cohorte_val_sha256':huella_filas(sample),'modelo_cnn_sha256':sha256(CNN_PATH),
        'modelo_mobile_sha256':sha256(MOBILE_PATH) if mobile else None,'casos':cases}
    guardar_json(out/'casos.json',report)
    target=BASE_DIR/'docs/resultados/etapa3/casos_defensa.json';guardar_json(target,report)
    guardar_recurso_local('casos_defensa',target);print(out,flush=True)


if __name__=='__main__':main()
