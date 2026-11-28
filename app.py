"""Demostración académica Flask. No almacena los pedidos del formulario."""
from pathlib import Path
import json
import math
from flask import Flask, render_template, request

BASE = Path(__file__).resolve().parent
MODELO = json.loads((BASE / 'modelo.json').read_text(encoding='utf-8'))
app = Flask(__name__)

ETIQUETAS = {
    'Drive-Thru': 'Drive-Thru', 'Mobile App': 'Aplicativo móvil',
    'In-Store Cashier': 'Caja en tienda', 'Kiosk': 'Kiosco',
    'Urban': 'Urbana', 'Suburban': 'Suburbana', 'Rural': 'Rural',
    'Northeast': 'Noreste', 'Southeast': 'Sureste', 'Midwest': 'Medio Oeste',
    'Southwest': 'Suroeste', 'West': 'Oeste',
    'Mon': 'Lunes', 'Tue': 'Martes', 'Wed': 'Miércoles', 'Thu': 'Jueves',
    'Fri': 'Viernes', 'Sat': 'Sábado', 'Sun': 'Domingo', 'True': 'Sí', 'False': 'No',
    'Refresher': 'Refresher', 'Brewed Coffee': 'Café filtrado', 'Espresso': 'Espresso',
    'Frappuccino': 'Frappuccino', 'Tea': 'Té', 'Other': 'Otra bebida',
}
NOMBRES = {
    'order_channel': 'Canal de pedido', 'store_location_type': 'Tipo de tienda',
    'region': 'Región', 'day_of_week': 'Día de la semana', 'drink_category': 'Tipo de bebida',
    'has_food_item': 'Incluye alimento', 'order_ahead': 'Pedido anticipado',
    'hora': 'Hora (0–23)', 'cart_size': 'Cantidad de artículos',
    'num_customizations': 'Personalizaciones',
}


def opciones():
    """Traduce las categorías del modelo para mostrarlas en el formulario."""
    return {
        campo: [(valor, ETIQUETAS.get(valor, valor)) for valor in valores]
        for campo, valores in MODELO['categorias'].items()
    }


def predecir(datos):
    """Aplica los parámetros de la misma regresión entrenada en Python."""
    # Partimos del intercepto y sumamos la contribución de cada característica.
    z = MODELO['intercepto']

    for campo, valores in MODELO['categorias'].items():
        valor = datos.get(campo)
        if valor not in valores:
            raise ValueError(f'Selecciona una opción válida para {NOMBRES[campo]}.')
        z += valores[valor]
    # El pedido anticipado aparece únicamente en el canal móvil de este dataset.
    if datos['order_channel'] != 'Mobile App' and datos['order_ahead'] == 'True':
        raise ValueError('En este dataset, el pedido anticipado solo aparece en el aplicativo móvil.')

    for campo, valores in MODELO['numericas'].items():
        try:
            numero = int(datos.get(campo, ''))
        except (TypeError, ValueError):
            raise ValueError(f'Ingresa un número entero en {NOMBRES[campo]}.') from None
        minimo, maximo = [0, 23] if campo == 'hora' else MODELO['limites'][campo]
        if not minimo <= numero <= maximo:
            raise ValueError(f'{NOMBRES[campo]} debe estar entre {minimo} y {maximo}.')
        z += (numero - valores['media']) / valores['escala'] * valores['peso']
    # La función logística transforma el resultado en una probabilidad entre 0 y 1.
    return 1 / (1 + math.exp(-z))


@app.route('/', methods=['GET', 'POST'])
def inicio():
    # Estos valores aparecen al abrir la página por primera vez.
    valores = {campo: next(iter(opciones)) for campo, opciones in MODELO['categorias'].items()}
    valores.update(
        order_channel='Drive-Thru',
        order_ahead='False',
        hora='8',
        cart_size='3',
        num_customizations='1',
    )
    probabilidad = None
    error = None
    if request.method == 'POST':
        valores = request.form.to_dict()
        try:
            probabilidad = predecir(valores)
        except ValueError as exc:
            error = str(exc)
    limites = {'hora': [0, 23], **MODELO['limites']}

    return render_template(
        'index.html',
        modelo=MODELO,
        nombres=NOMBRES,
        etiquetas=ETIQUETAS,
        opciones=opciones(),
        valores=valores,
        limites=limites,
        probabilidad=probabilidad,
        error=error,
    )


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5055, debug=False)
