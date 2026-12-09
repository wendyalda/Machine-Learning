import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

NOMBRES_CLASES = [
    "cane", "cavallo", "elefante", "farfalla", "gallina", 
    "gatto", "mucca", "pecora", "ragno", "scoiattolo"
]

def graficar_curva_codo_df(df_codo):
    fig = go.Figure()
    
    # Línea de inercia
    fig.add_trace(go.Scatter(
        x=df_codo['k'], 
        y=df_codo['inercia'],
        mode='lines+markers',
        name='Inercia (Suma de Distancias Cuadráticas)',
        line=dict(color='#2980b9', width=3),
        marker=dict(size=8, color='#e74c3c')
    ))
    
    # Destacar el codo en k=7
    if 7 in df_codo['k'].values:
        inercia_k7 = df_codo[df_codo['k'] == 7]['inercia'].values[0]
        fig.add_trace(go.Scatter(
            x=[7], y=[inercia_k7],
            mode='markers+text',
            name='Codo sugerido (k=7)',
            text=["  k=7 (Codo)"],
            textposition="top right",
            marker=dict(size=14, color='#2ecc71', symbol='star')
        ))

    fig.update_layout(
        title="<b>Método del Codo (Elbow Method) para K-Means</b>",
        xaxis_title="Número de Clústeres (k)",
        yaxis_title="Inercia (suma de distancias cuadráticas)",
        template="plotly_white",
        hovermode="x unified"
    )
    return fig

def graficar_scatter_2d(df_features, color_by='etiqueta'):
    # Detectar automáticamente si la columna es 'etiqueta' o 'clase_real'
    if color_by not in df_features.columns:
        if 'etiqueta' in df_features.columns:
            color_by = 'etiqueta'
        elif 'clase_real' in df_features.columns:
            color_by = 'clase_real'
        else:
            color_by = None

    title_text = "Proyección 2D (PC1 vs PC2) - Clases Reales" if color_by else "Proyección 2D (PC1 vs PC2)"
    
    fig = px.scatter(
        df_features, 
        x='PC1', 
        y='PC2', 
        color=color_by,
        hover_data=[color_by] if color_by else None,
        title=f"<b>{title_text}</b>",
        color_discrete_sequence=px.colors.qualitative.Vivid,
        opacity=0.75
    )
    fig.update_layout(template="plotly_white", legend_title="Categoría")
    return fig


def graficar_scatter_3d(df_features, color_by='etiqueta'):
    # Detectar automáticamente si la columna es 'etiqueta' o 'clase_real'
    if color_by not in df_features.columns:
        if 'etiqueta' in df_features.columns:
            color_by = 'etiqueta'
        elif 'clase_real' in df_features.columns:
            color_by = 'clase_real'
        else:
            color_by = None

    title_text = "Espacio Tridimensional (PC1, PC2, PC3) - Clases Reales" if color_by else "Espacio 3D"
    
    fig = px.scatter_3d(
        df_features, 
        x='PC1', 
        y='PC2', 
        z='PC3',
        color=color_by,
        title=f"<b>{title_text}</b>",
        color_discrete_sequence=px.colors.qualitative.Bold,
        opacity=0.7
    )
    fig.update_layout(margin=dict(l=0, r=0, b=0, t=40))
    return fig

def graficar_distancias_centroides(distancias):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    clusters = [f"Clúster {i}" for i in range(len(distancias))]
    
    colores = ['#2ecc71' if d == min(distancias) else '#34495e' for d in distancias]
    bars = ax.bar(clusters, distancias, color=colores)
    
    ax.set_ylabel("Distancia Euclidiana", fontweight='bold')
    ax.set_title("Distancia del Vector de Imagen a los Centroides de K-Means (k=10)", fontweight='bold')
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig
