import argparse
from modulos.paquetes import exportar_paquete


def main():
    p=argparse.ArgumentParser(description='Exporta un ZIP verificable de MobileNet entrenada, prueba y embeddings.')
    p.add_argument('--entrenamiento',required=True);p.add_argument('--evaluacion',required=True)
    p.add_argument('--embeddings',required=True);p.add_argument('--zip',required=True)
    a=p.parse_args()
    manifest=exportar_paquete(a.entrenamiento,a.evaluacion,a.embeddings,a.zip)
    print(f'Paquete terminado: {a.zip}; {len(manifest["archivos"])} archivos. Sin fotografías ni credenciales.')


if __name__=='__main__':main()
