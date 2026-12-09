"""Figuras científicas exportables desde los informes finales existentes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from modulos.config import BASE_DIR,CLASES


def main():
    root=BASE_DIR/'docs/resultados/etapa3'
    fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained')
    for ax,kind,title in zip(axes,['cnn','mobilenet'],['CNN original','MobileNetV2 · ImageNet + fine-tuning']):
        matrix=pd.read_csv(root/'comparacion_modelos'/kind/'matriz_confusion.csv',index_col=0).to_numpy()
        proportions=matrix/matrix.sum(1,keepdims=True)
        image=ax.imshow(proportions,vmin=0,vmax=1,cmap='Blues')
        ax.set(xticks=np.arange(10),yticks=np.arange(10),xticklabels=CLASES,yticklabels=CLASES,
               xlabel='Predicción',ylabel='Categoría real',title=title)
        plt.setp(ax.get_xticklabels(),rotation=65,ha='right')
        for i,j in np.ndindex(matrix.shape):
            ax.text(j,i,f'{proportions[i,j]:.0%}',ha='center',va='center',fontsize=7,
                    color='white' if proportions[i,j]>.5 else 'black')
    fig.colorbar(image,ax=axes,shrink=.65,label='Proporción dentro de cada clase real')
    fig.suptitle('Mismas 2.618 imágenes test · selección cerrada con validación',fontsize=13)
    for extension in ['png','pdf']:fig.savefig(root/f'matrices_comparadas.{extension}',dpi=180)
    plt.close(fig)
    comparison=pd.read_csv(root/'comparacion_modelos/comparacion.csv').set_index('tipo')
    robust=pd.read_csv(root/'robustez_comparada.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    metrics=['Accuracy','Precision_macro','Recall_macro','F1_macro']
    x=np.arange(len(metrics))
    for offset,(kind,label,color) in zip([-.18,.18],[('cnn','CNN','#2166ac'),('mobilenet','MobileNetV2','#b35806')]):
        values=comparison.loc[kind,metrics].to_numpy(dtype=float)
        bars=axes[0].bar(x+offset,values,width=.36,label=label,color=color)
        axes[0].bar_label(bars,fmt='%.3f',padding=3,fontsize=8)
    axes[0].set(xticks=x,xticklabels=['Accuracy','Precision\nmacro','Recall\nmacro','F1 macro'],ylim=(0,1.06),title='Clasificación final · test completo',ylabel='Métrica [0,1]')
    subset=robust[robust.transformacion=='Oclusión'].sort_values('nivel')
    for kind,label,color in [('cnn','CNN','#2166ac'),('mobile','MobileNetV2','#b35806')]:
        axes[1].plot(subset.nivel,subset['accuracy_'+kind],marker='o',label=label,color=color)
    axes[1].set(xlabel='Fracción de área central ocluida',ylabel='Accuracy',ylim=(0,1.05),title='Robustez final · mismas 100 test')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False)
    axes[1].grid(alpha=.2)
    for extension in ['png','pdf']:fig.savefig(root/f'clasificacion_robustez.{extension}',dpi=180)
    plt.close(fig);print(root,flush=True)


if __name__=='__main__':main()
