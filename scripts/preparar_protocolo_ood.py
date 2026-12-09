"""Plantilla de recolección: declara pendientes, nunca inventa fotografías."""
import pandas as pd
from modulos.config import DATOS_DIR,BASE_DIR
from modulos.corpus_ood import COLUMNAS_OOD
from scripts.comun import guardar_json


def main():
    categories={'animal_desconocido':['cebra','leon','tigre','oso','jirafa','hipopotamo'],
                'objeto':['automovil','avion','barco','silla','taza','edificio']}
    rows=[]
    for kind,cats in categories.items():
        for category in cats:
            for split in ['calibracion','evaluacion']:
                for i in range(10):
                    row:dict[str,object]={c:'' for c in COLUMNAS_OOD}
                    row.update(ruta=f'ood/corpus/{kind}/{category}/{split}/{i+1:02}.jpg',tipo=kind,categoria=category,particion=split,
                               revisado_visual=False)
                    rows.append(row)
    target=DATOS_DIR/'ood_manifest_plantilla.csv'
    body=pd.DataFrame(rows).to_csv(index=False)
    if target.exists() and target.read_text()!=body:
        raise FileExistsError('La plantilla fue modificada; se conserva. Use otro nombre para un manifiesto revisado.')
    if not target.exists():target.write_text(body,encoding='utf-8')
    report={'estado':'pendiente de recolección, no corpus validado','objetivo_fotografias':len(rows),
        'por_grupo_y_particion':60,'calibracion_ID':'val original 2618; referencias geométricas sólo train',
        'prueba_ID':'test original 2618','OOD_calibracion':'120 fotos separadas; no usadas por los umbrales ID primarios',
        'OOD_evaluacion':'120 fotos; animales y objetos por separado y combinados',
        'clase_positiva':'OOD=1','umbral_primario':'cuantil 95% val-ID fijado antes de prueba',
        'fuentes_verificables':['https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia',
          'https://storage.googleapis.com/openimages/web/factsfigures_v7.html'],
        'requisitos':['Fuente y licencia por imagen, atribución conservada','Inspección visual: ningún animal de las diez clases, tampoco en el fondo',
          'Sujetos/series y duplicados separados por grupo_fuga','Revisar similitudes aproximadas además de SHA exacto',
          'La cebra ilustrativa de defensa no cuenta como corpus ni se incluye en calibración/evaluación']}
    guardar_json(BASE_DIR/'docs/resultados/etapa3/protocolo_ood.json',report)
    print(f'Plantilla de {len(rows)} posiciones pendientes: {target}')


if __name__=='__main__':main()
