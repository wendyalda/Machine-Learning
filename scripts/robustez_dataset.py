import argparse
from modulos.cnn_inference import CNNInferencia
from modulos.config import CNN_PATH
from modulos.datos import cargar_particion, verificar_particiones, abrir_imagen, huella_filas
from modulos.robustez import experimentar, NIVELES
from scripts.comun import nueva_ejecucion, guardar_json, sha256


def main():
    p = argparse.ArgumentParser(description="Robustez sobre muestra etiquetada, sin reajustar modelos")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--modelo", default=str(CNN_PATH))
    p.add_argument("--tipo", choices=["cnn", "mobilenet"], default="cnn")
    p.add_argument("--transformacion", choices=list(NIVELES), default="Brillo")
    args = p.parse_args()
    verificar_particiones()
    df = cargar_particion(args.split, exigir_imagenes=True)
    df = df.sample(min(args.n, len(df)), random_state=42)
    images = [abrir_imagen(r) for r in df.ruta_local]
    model = CNNInferencia(args.modelo, args.tipo)
    rows, details = experimentar(images, model.probabilidades, args.transformacion,
                                etiquetas=df.etiqueta.to_numpy(), ids=df.ruta.tolist(), particion=args.split)
    out = nueva_ejecucion("robustez_" + args.tipo)
    rows.to_csv(out / "robustez.csv", index=False)
    details.to_csv(out / "detalle.csv", index=False)
    guardar_json(out / "protocolo.json", {**vars(args), "filas_sha256": huella_filas(df),
                                        "modelo_sha256": sha256(args.modelo), "semilla": 42})
    print(out)


if __name__ == "__main__":
    main()
