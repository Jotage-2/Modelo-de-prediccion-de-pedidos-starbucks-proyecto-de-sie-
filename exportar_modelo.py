"""Entrena el modelo validado y exporta sus parámetros a JSON para Flask.

Ejecutar con el CSV original. El servidor no necesita guardar pedidos históricos.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from modelo_predictivo_starbucks import ejecutar

BASE = Path(__file__).resolve().parent


def exportar(csv):
    """Entrena y guarda los parámetros que Flask necesita para predecir."""
    modelo, resultados, umbral, prueba, pedidos, matriz = ejecutar(csv, BASE / 'static')
    pre = modelo.named_steps['preparacion']
    regresion = modelo.named_steps['logistica']
    encoder = pre.named_transformers_['categorias']
    scaler = pre.named_transformers_['numeros']
    categorias = pre.transformers_[0][2]
    numericas = pre.transformers_[1][2]
    coef = regresion.coef_[0].tolist()
    # Guardamos los pesos que corresponden a cada categoría del formulario.
    pesos = {}
    pos = 0
    for columna, opciones in zip(categorias, encoder.categories_):
        pesos[columna] = dict(zip(map(str, opciones), coef[pos:pos + len(opciones)]))
        pos += len(opciones)
    # También guardamos cómo se estandarizó cada variable numérica.
    valores_num = {
        columna: {
            'peso': coef[pos + i],
            'media': float(scaler.mean_[i]),
            'escala': float(scaler.scale_[i]),
        }
        for i, columna in enumerate(numericas)
    }
    pred = modelo.predict_proba(prueba)[:, 1]
    # Comprobación independiente: el modelo exportado reproduce sklearn.
    z = np.full(len(prueba), regresion.intercept_[0])
    for c, dic in pesos.items():
        z += prueba[c].map(dic).fillna(0).to_numpy()
    for c, v in valores_num.items():
        z += (prueba[c].to_numpy() - v['media']) / v['escala'] * v['peso']
    error = float(np.max(np.abs(pred - 1 / (1 + np.exp(-z)))))
    assert error < 1e-10, f'Exportación incorrecta: {error}'
    canales = pedidos.assign(probabilidad=pred).groupby('order_channel').agg(
        reales=('lento', 'mean'),
        estimados=('probabilidad', 'mean'),
        pedidos=('lento', 'size'),
    )
    # Los límites de los controles corresponden al rango del dataset entregado.
    datos = pd.read_csv(csv, usecols=['cart_size', 'num_customizations'])
    salida = {
        'intercepto': float(regresion.intercept_[0]),
        'categorias': pesos,
        'numericas': valores_num,
        'umbral': float(umbral),
        'limites': {c: [int(datos[c].min()), int(datos[c].max())] for c in datos.columns},
        'evaluacion': resultados.to_dict(orient='records'),
        'matriz': matriz.tolist(),
        'canales': canales.to_dict(orient='index'),
        'total_prueba': len(prueba),
        'error_exportacion': error,
    }
    contenido = json.dumps(salida, ensure_ascii=False, indent=2)
    (BASE / 'modelo.json').write_text(contenido, encoding='utf-8')
    print(f'Exportación validada; diferencia máxima: {error:.3g}')


if __name__ == '__main__':
    exportar(sys.argv[1])
