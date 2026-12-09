import hashlib
import pandas as pd
import pytest
from PIL import Image
from modulos.corpus_ood import validar_corpus_ood
from modulos.incertidumbre import evaluar_ood


def corpus(tmp_path):
    rows=[]
    for i,kind in enumerate(['animal_desconocido','objeto']):
        path=tmp_path/f'{i}.png';Image.new('RGB',(8,8),(20+i*70,40,50)).save(path)
        rows.append(dict(ruta=path.name,tipo=kind,categoria=['cebra','silla'][i],
            origen='https://example.org/foto',autor='Fixture',licencia='CC0',
            licencia_url='https://creativecommons.org/publicdomain/zero/1.0/',
            grupo_fuga=str(i),particion='evaluacion',sha256=hashlib.sha256(path.read_bytes()).hexdigest(),revisado_visual=True))
    return pd.DataFrame(rows)


def test_orientacion_ood_y_tasas():
    m=evaluar_ood([0.1,0.8],[0.9,0.2],0.5)
    assert m['FPR_ID_rechazado']==m['FNR_OOD_aceptado']==0.5
    assert (m['TP_OOD'],m['FP_ID'],m['TN_ID'],m['FN_OOD'])==(1,1,1,1)
    assert m['AUROC']==0.75 and m['prevalencia_OOD']==0.5
    assert evaluar_ood([0.1,0.2],[0.8,0.9],0.5)['AUPRC_OOD_positivo']==1


def test_corpus_rechaza_fuga_y_revision_pendiente(tmp_path):
    df=corpus(tmp_path)
    assert len(validar_corpus_ood(df,tmp_path,set(),min_eval_por_grupo=1))==2
    with pytest.raises(ValueError,match='ID'):
        validar_corpus_ood(df,tmp_path,{df.sha256.iloc[0]},min_eval_por_grupo=1)
    for column,value,match in [('revisado_visual',False,'visualmente'),('categoria','Perro','conocida'),
                               ('autor','','pendientes'),('origen','sin fuente','HTTPS')]:
        changed=df.copy();changed.loc[0,column]=value
        with pytest.raises(ValueError,match=match):validar_corpus_ood(changed,tmp_path,set(),min_eval_por_grupo=1)
    changed=pd.concat([df,df.iloc[[0]].assign(particion='calibracion')],ignore_index=True)
    with pytest.raises(ValueError,match='serie'):
        validar_corpus_ood(changed,tmp_path,set(),min_eval_por_grupo=1)
    changed=df.copy();changed.loc[1,['ruta','sha256']]=df.loc[0,['ruta','sha256']].values
    with pytest.raises(ValueError,match='duplicada'):validar_corpus_ood(changed,tmp_path,set(),min_eval_por_grupo=1)


def test_plantilla_no_se_considera_corpus():
    from modulos.config import DATOS_DIR
    df=pd.read_csv(DATOS_DIR/'ood_manifest_plantilla.csv')
    assert len(df)==240
    with pytest.raises(ValueError,match='pendientes'):validar_corpus_ood(df,DATOS_DIR,set())
