"""Checkpoints completos y estado de callbacks para una reanudación funcional."""
import json
from pathlib import Path
from time import perf_counter
import keras


def escribir_estado(path, data):
    path = Path(path)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


class CheckpointAtomico(keras.callbacks.ModelCheckpoint):
    def __init__(self, destino, **kwargs):
        self.destino = Path(destino)
        super().__init__(str(self.destino.with_suffix('.tmp.keras')), **kwargs)

    def on_epoch_end(self, epoch, logs=None):
        super().on_epoch_end(epoch, logs)
        temp = self.destino.with_suffix('.tmp.keras')
        if temp.is_file():
            temp.replace(self.destino)


def callbacks_recuperables(output, fase):
    output = Path(output)
    path = output / f'estado_{fase}.json'
    previous = json.loads(path.read_text()) if path.is_file() else {}
    early = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=False)
    reduce = keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)
    best = CheckpointAtomico(output / f'mejor_{fase}.keras', monitor='val_loss',save_best_only=True)
    last = CheckpointAtomico(output / f'ultimo_{fase}.keras', save_best_only=False)

    class EstadoCallbacks(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.start = perf_counter()
            for name, callback in [('early',early),('reduce',reduce),('checkpoint',best)]:
                for attribute, value in previous.get('callbacks',{}).get(name,{}).items():
                    if value is not None:
                        setattr(callback, attribute, value)

        def on_epoch_end(self, epoch, logs=None):
            state = {'ultima_epoca':int(epoch+1),'segundos_acumulados':previous.get('segundos_acumulados',0)+perf_counter()-self.start,
                'callbacks':{},'logs':{k:float(v) for k,v in (logs or {}).items()},
                'limite_reanudacion':'Se restauran pesos, optimizador, época y callbacks; RNG/orden de tf.data no son equivalentes bit a bit tras una interrupción.'}
            for name, callback, attrs in [('early',early,['best','wait','stopped_epoch']),
                                         ('reduce',reduce,['best','wait','cooldown_counter']),('checkpoint',best,['best'])]:
                state['callbacks'][name] = {a:float(getattr(callback,a)) if a=='best' else int(getattr(callback,a)) for a in attrs}
            escribir_estado(path,state)
            print(f'[{fase}] época {epoch+1}: val_loss={float((logs or {})["val_loss"]):.6f}; checkpoints guardados.',flush=True)

    return [early,reduce,best,last,keras.callbacks.CSVLogger(str(output/f'historial_{fase}.csv'),append=bool(previous)),EstadoCallbacks()]


def entrenar_fase(model, train, val, output, fase, epochs):
    path = Path(output)/f'estado_{fase}.json'
    state = json.loads(path.read_text()) if path.is_file() else {}
    initial_epoch = int(state.get('ultima_epoca',0))
    stopped = state.get('callbacks',{}).get('early',{}).get('stopped_epoch',0)>0
    if initial_epoch < epochs and not stopped:
        model.fit(train,validation_data=val,epochs=epochs,initial_epoch=initial_epoch,shuffle=False,
                  callbacks=callbacks_recuperables(output,fase),verbose=2)
    return Path(output)/f'mejor_{fase}.keras'
