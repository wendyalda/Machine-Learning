"""MobileNetV2 opcional; sólo se descarga ImageNet al pedir crearla con esos pesos."""
import tensorflow as tf
import keras


def crear_mobilenet(pesos="imagenet", tamano=128):
    base = keras.applications.MobileNetV2(include_top=False, weights=pesos,
                                            input_shape=(tamano, tamano, 3))
    base.trainable = False
    # Grafo plano: conserva Add/residuos y permite Grad-CAM por nombre de capa.
    x = keras.layers.GlobalAveragePooling2D(name="pooling_embedding")(base.output)
    x = keras.layers.Dense(256, activation="relu", name="embedding")(x)
    x = keras.layers.Dropout(0.5)(x)
    out = keras.layers.Dense(10, activation="softmax", name="clasificador")(x)
    model = keras.Model(base.input, out, name="AnimalLens_MobileNetV2")
    # trainable del contenedor base no se propaga al grafo plano al cambiarlo
    # posteriormente: el fine-tuning habilita capas individuales de forma explícita.
    for layer in base.layers:
        layer.trainable = False
    return model, [layer.name for layer in base.layers]


def habilitar_fine_tuning(model, backbone_names, ultimas=20):
    if ultimas < 1 or ultimas > len(backbone_names):
        raise ValueError("Cantidad de capas de fine-tuning inválida.")
    selected = set(backbone_names[-ultimas:])
    for layer in model.layers:
        if layer.name in backbone_names:
            # BN congeladas: no cambian estadísticas de ImageNet.
            layer.trainable = layer.name in selected and not isinstance(layer, keras.layers.BatchNormalization)


def compilar(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def callbacks_entrenamiento(output, fase):
    return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
            keras.callbacks.ModelCheckpoint(str(output / f"mejor_{fase}.keras"), monitor="val_loss", save_best_only=True),
            keras.callbacks.CSVLogger(str(output / f"historial_{fase}.csv"))]
