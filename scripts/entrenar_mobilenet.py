"""Entrenamiento completo recuperable; selección sólo val y test sin consultar."""
import argparse
import json
from pathlib import Path
import shutil
from typing import Any
import keras
import tensorflow as tf
from modulos.config import DATOS_DIR, CLASES, CLASES_ORIGEN
from modulos.lotes import dataset_etiquetado
from modulos.datos import verificar_particiones, cargar_particion, huella_filas
from modulos.transferencia import crear_mobilenet, habilitar_fine_tuning, compilar
from modulos.entrenamiento import entrenar_fase, escribir_estado
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--fine-tune',type=int)
    parser.add_argument('--fine-epochs',type=int)
    parser.add_argument('--batch-size',type=int)
    paths=parser.add_mutually_exclusive_group()
    paths.add_argument('--output')
    paths.add_argument('--reanudar',type=Path)
    args=parser.parse_args()
    verificar_particiones()
    frames={s:cargar_particion(s,exigir_imagenes=True) for s in ['train','val']}
    manifest_hashes={s:sha256(DATOS_DIR/f'{s}.csv') for s in ['train','val','test']}
    defaults={'epochs':20,'fine_tune':20,'fine_epochs':5,'batch_size':32}
    if args.reanudar:
        output=args.reanudar.resolve()
        cfg=json.loads((output/'configuracion.json').read_text())
        if cfg['manifiestos_sha256']!=manifest_hashes:
            raise ValueError('Las particiones cambiaron; no se puede reanudar esta ejecución.')
        for k in defaults:
            if getattr(args,k) is not None and getattr(args,k)!=cfg[k]:
                raise ValueError(f'Configuración {k} diferente de la guardada.')
    else:
        cfg={k:getattr(args,k) if getattr(args,k) is not None else v for k,v in defaults.items()}
        if cfg['epochs']<1 or cfg['fine_epochs']<1 or cfg['batch_size']<1 or cfg['fine_tune']<0:
            raise ValueError('Hiperparámetros inválidos.')
        output=nueva_ejecucion('mobilenet_completo',args.output)
        cfg.update({'semilla':42,'pesos':'ImageNet','preprocesamiento':'TensorFlow RGB bilinear 128; MobileNetV2 [-1,1]',
            'lr_congelado':0.001,'lr_fine_tuning':0.00001,'clases':CLASES,'clases_origen':CLASES_ORIGEN,
            'particiones':{s:huella_filas(d) for s,d in frames.items()},'manifiestos_sha256':manifest_hashes})
        guardar_json(output/'configuracion.json',cfg)
    keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    statepath=output/'entrenamiento.json'
    state: dict[str, Any]=json.loads(statepath.read_text()) if statepath.is_file() else {'fases_completadas':[]}
    if state.get('estado')=='completo':
        print(f'Ejecución ya terminada: {output}',flush=True)
        return
    print(f'Directorio de entrenamiento: {output}',flush=True)
    augment=keras.Sequential([keras.layers.RandomFlip('horizontal',seed=42),keras.layers.RandomRotation(0.1,seed=43)])
    train=dataset_etiquetado(frames['train'],'mobilenet',cfg['batch_size'],entrenamiento=True,augment=augment)
    val=dataset_etiquetado(frames['val'],'mobilenet',cfg['batch_size'])
    namespath=output/'backbone_capas.json'
    if 'congelado' not in state['fases_completadas']:
        last=output/'ultimo_congelado.keras'
        if last.is_file():
            model=keras.models.load_model(last)
        else:
            model,names=crear_mobilenet()
            guardar_json(namespath,names)
            compilar(model,cfg['lr_congelado'])
        state['estado']='entrenando_congelado';escribir_estado(statepath,state)
        best=entrenar_fase(model,train,val,output,'congelado',cfg['epochs'])
        shutil.copy2(best,output/'mobilenetv2_congelada.keras')
        state['fases_completadas'].append('congelado');escribir_estado(statepath,state)
    if cfg['fine_tune'] and 'fine_tuning' not in state['fases_completadas']:
        last=output/'ultimo_fine_tuning.keras'
        if last.is_file():
            model=keras.models.load_model(last)
        else:
            model=keras.models.load_model(output/'mejor_congelado.keras',compile=False)
            habilitar_fine_tuning(model,json.loads(namespath.read_text()),cfg['fine_tune'])
            compilar(model,cfg['lr_fine_tuning'])
        state['estado']='entrenando_fine_tuning';escribir_estado(statepath,state)
        entrenar_fase(model,train,val,output,'fine_tuning',cfg['fine_epochs'])
        state['fases_completadas'].append('fine_tuning');escribir_estado(statepath,state)
    scores: dict[str,float]={}
    for phase in state['fases_completadas']:
        phase_state=json.loads((output/f'estado_{phase}.json').read_text())
        scores[phase]=phase_state['callbacks']['checkpoint']['best']
    chosen=min(scores,key=lambda phase:scores[phase])
    shutil.copy2(output/f'mejor_{chosen}.keras',output/'mobilenetv2_animales.keras')
    guardar_json(output/'seleccion_modelo.json',{'criterio':'menor val_loss entre mejores checkpoints de ambas fases',
        'val_loss':scores,'fase_elegida':chosen,'test_consultado':False,'modelo_sha256':sha256(output/'mobilenetv2_animales.keras')})
    state['estado']='completo';escribir_estado(statepath,state)
    print(f'Modelo guardado en {output}. Test final todavía no consultado.',flush=True)


if __name__=='__main__':
    main()
