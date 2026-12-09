import json
import numpy as np
import keras
import tensorflow as tf
from modulos.entrenamiento import entrenar_fase


def test_checkpoints_y_reanudacion_sin_red_completa(tmp_path):
    keras.utils.set_random_seed(42)
    model=keras.Sequential([keras.Input((3,)),keras.layers.Dense(2,activation='softmax')])
    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy')
    x=np.array([[0,0,1],[1,0,0],[0,1,0],[1,1,0]],np.float32)
    y=np.array([0,1,0,1])
    data=tf.data.Dataset.from_tensor_slices((x,y)).batch(2)
    opt=tf.data.Options();opt.threading.private_threadpool_size=1
    data=data.with_options(opt)
    best=entrenar_fase(model,data,data,tmp_path,'prueba',1)
    assert best.is_file() and (tmp_path/'ultimo_prueba.keras').is_file()
    checkpoint=json.loads((tmp_path/'estado_prueba.json').read_text())
    assert checkpoint['ultima_epoca']==1
    restored=keras.models.load_model(tmp_path/'ultimo_prueba.keras')
    iterations=int(restored.optimizer.iterations.numpy())
    entrenar_fase(restored,data,data,tmp_path,'prueba',2)
    assert int(restored.optimizer.iterations.numpy())>iterations
    assert json.loads((tmp_path/'estado_prueba.json').read_text())['ultima_epoca']==2
    assert not list(tmp_path.glob('*.tmp.keras'))
