"""Capítulo 5: predicción académica de pedidos lentos de Starbucks.

Uso: python modelo_predictivo_starbucks.py ruta/al/starbucks.csv
Dependencias: pandas, numpy, scikit-learn y matplotlib.
Los datos son simulados. Las predicciones no describen operaciones reales.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

def ejecutar(ruta, carpeta_salida='resultados_starbucks'):
    """Entrena con el pasado, ajusta el umbral y evalúa en fechas posteriores."""
    df = pd.read_csv(ruta)
    df['fecha'] = pd.to_datetime(df.order_date, errors='raise')
    df['hora'] = pd.to_datetime(df.order_time, format='%H:%M', errors='raise').dt.hour
    # Esta etiqueta utiliza el resultado real solo para enseñar y evaluar al modelo.
    df['lento'] = (df.fulfillment_time_min > 6).astype(int)
    # Solo usamos características conocidas cuando se registra el pedido.
    cat = [
        'order_channel', 'store_location_type', 'region', 'day_of_week',
        'drink_category', 'has_food_item', 'order_ahead',
    ]
    num = ['hora', 'cart_size', 'num_customizations']
    X = df[cat + num].copy()
    for columna in cat:
        X[columna] = X[columna].astype(str)
    y = df.lento
    # Dividimos por fecha para evaluar el modelo con pedidos posteriores.
    train = df.fecha < '2025-10-01'
    val = (df.fecha >= '2025-10-01') & (df.fecha < '2025-11-01')
    test = df.fecha >= '2025-11-01'
    if not all(m.any() for m in (train, val, test)):
        raise ValueError('Faltan registros en uno de los periodos de análisis.')
    transformador = ColumnTransformer([
        ('categorias', OneHotEncoder(handle_unknown='ignore'), cat),
        ('numeros', StandardScaler(), num),
    ])
    modelo = Pipeline([
        ('preparacion', transformador),
        ('logistica', LogisticRegression(max_iter=1000, random_state=42)),
    ])
    modelo.fit(X.loc[train], y.loc[train])
    # El umbral se elige solo en validación. La prueba queda reservada hasta el final.
    pv = modelo.predict_proba(X.loc[val])[:,1]
    candidatos = np.arange(.05,.71,.01)
    umbral = float(max(candidatos, key=lambda u: f1_score(y.loc[val], pv >= u, zero_division=0)))
    prob = modelo.predict_proba(X.loc[test])[:,1]
    actual = y.loc[test].to_numpy()
    pred = (prob >= umbral).astype(int)
    # Dos referencias: tasa general y tasa histórica específica de cada canal.
    tasa_general = y.loc[train].mean()
    tasa_canal = df.loc[train].groupby('order_channel').lento.mean()
    p_general = np.full(len(actual), tasa_general)
    p_canal = df.loc[test, 'order_channel'].map(tasa_canal).fillna(tasa_general).to_numpy()
    pv_canal = df.loc[val, 'order_channel'].map(tasa_canal).fillna(tasa_general).to_numpy()
    umbral_canal = float(max(candidatos, key=lambda u: f1_score(y.loc[val], pv_canal >= u, zero_division=0)))
    def resumen(nombre, probs, corte):
        prediccion = probs >= corte
        return {'Modelo': nombre, 'AUC ROC': roc_auc_score(actual,probs),
                'Brier': brier_score_loss(actual,probs),
                'Precisión': precision_score(actual,prediccion,zero_division=0),
                'Detección': recall_score(actual,prediccion,zero_division=0),
                'F1': f1_score(actual,prediccion,zero_division=0)}
    resultados = pd.DataFrame([resumen('Tasa general',p_general,.5),
                               resumen('Solo canal',p_canal,umbral_canal),
                               resumen('Regresión logística',prob,umbral)])
    matriz = confusion_matrix(actual,pred)
    salida = Path(carpeta_salida)
    salida.mkdir(parents=True, exist_ok=True)
    resultados.to_csv(salida/'comparacion_modelos.csv', index=False)
    print('Datos:',len(df),'| nulos originales:',df.drop(columns=['fecha','hora','lento']).isna().sum().sum())
    print('Entrenamiento:',int(train.sum()),'| validación:',int(val.sum()),'| prueba:',int(test.sum()))
    print('Umbral modelo:',round(umbral,2),'| umbral canal:',round(umbral_canal,2))
    print(resultados.to_string(index=False, float_format=lambda v:f'{v:.3f}'))
    print('Matriz de confusión [[TN, FP], [FN, TP]]:',matriz.tolist())
    # Guardamos una matriz de aciertos y errores para el informe.
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matriz, cmap='Greens')
    for i in range(2):
        for j in range(2):
            color = 'white' if matriz[i, j] > matriz.max() / 2 else 'black'
            ax.text(j, i, f'{matriz[i, j]:,}', ha='center', va='center',
                    fontsize=16, color=color)
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=['No lento', 'Lento'], yticklabels=['No lento', 'Lento'],
        xlabel='Predicción', ylabel='Resultado real',
        title='Aciertos y errores: prueba final',
    )
    fig.tight_layout()
    fig.savefig(salida / 'matriz_prediccion.png', dpi=180)
    plt.close(fig)

    # Comparamos el riesgo calculado con las demoras observadas por canal.
    resumen_canal = df.loc[test, ['order_channel', 'lento']].copy()
    resumen_canal['probabilidad'] = prob
    por_canal = resumen_canal.groupby('order_channel')[['lento', 'probabilidad']].mean()
    por_canal = por_canal.rename(columns={
        'lento': 'Lentos reales', 'probabilidad': 'Riesgo estimado',
    })
    por_canal.plot.bar(color=['#1e3932', '#d88b39'], figsize=(8, 4))
    plt.title('Proporción observada y riesgo estimado por canal')
    plt.ylabel('Proporción')
    plt.xlabel('Canal')
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout()
    plt.savefig(salida / 'riesgo_por_canal.png', dpi=180)
    plt.close()
    return modelo, resultados, umbral, X.loc[test], df.loc[test], matriz

if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Indica la ruta del CSV como primer argumento.')
    ejecutar(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else 'resultados_starbucks')
