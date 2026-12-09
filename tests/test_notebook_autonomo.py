import ast
import base64
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from modulos.config import BASE_DIR
from scripts.generar_notebook_colab import construir_bundle


def test_notebook_codigo_sintaxis_y_bundle_actual():
    notebook=json.loads((BASE_DIR/'codigo/AnimalLens_MobileNetV2_autonomo.ipynb').read_text())
    assert notebook['nbformat']==4 and notebook['metadata']['animallens']['autonomo']
    bundle=None
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        assert cell['outputs']==[] and cell['execution_count'] is None
        tree=ast.parse(''.join(cell['source']))
        for node in tree.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BUNDLE_B64' for t in node.targets):
                bundle=base64.b64decode(ast.literal_eval(node.value))
    assert bundle is not None
    assert hashlib.sha256(bundle).hexdigest()==notebook['metadata']['animallens']['bundle_sha256']
    assert bundle==construir_bundle(),'Regenerar notebook tras cambiar código incorporado'
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        names=z.namelist()
        assert {'scripts/entrenar_mobilenet.py','modulos/entrenamiento.py','scripts/exportar_resultados.py','uv.lock','pyproject.toml'}<=set(names)
        assert not any(n.endswith(('.keras','.jpg','.jpeg','.png')) or 'gradcacm' in n for n in names)
        for name in names:
            if name.endswith('.py'):ast.parse(z.read(name),filename=name)
        for split in ['train','val','test']:
            assert z.read(f'datos/{split}.csv')==(BASE_DIR/f'datos/{split}.csv').read_bytes()


def test_bundle_recupera_particiones_sin_repositorio_externo(tmp_path):
    with zipfile.ZipFile(io.BytesIO(construir_bundle())) as z:z.extractall(tmp_path)
    program="from pathlib import Path; from modulos.config import BASE_DIR; from modulos.datos import verificar_particiones; assert BASE_DIR==Path.cwd(); assert {s:len(d) for s,d in verificar_particiones().items()}=={'train':20943,'val':2618,'test':2618}; print('particiones autónomas correctas')"
    result=subprocess.run([sys.executable,'-c',program],cwd=tmp_path,text=True,capture_output=True,check=True)
    assert 'autónomas correctas' in result.stdout
