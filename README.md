# Simulador Starbucks · Proyecto SIE

Demostración académica del capítulo 5. La página calcula la probabilidad de que un pedido supere seis minutos. Los datos son simulados y los parámetros corresponden al modelo validado con el CSV.

## Abrir localmente

Desde esta carpeta, con Python instalado:

```bash
python -m pip install -r requirements.txt
python app.py
```

Abre `http://127.0.0.1:5055`. No necesitas cargar el CSV en la página porque el modelo ya está entrenado. El servidor no almacena los pedidos ingresados.

## Publicar en un servicio compatible con Flask

Sube esta carpeta a un repositorio privado. En un alojamiento Python/Linux (por ejemplo, un servicio web que acepte Gunicorn), selecciona el directorio de esta carpeta y configura `pip install -r requirements.txt` como instalación y `gunicorn app:app` como comando de inicio. El servicio asignará una URL. No se incluye el dataset original ni se necesita una cuenta en el formulario.

## Reentrenar (opcional)

Instala también `pandas`, `numpy`, `scikit-learn` y `matplotlib`. Luego ejecuta `python exportar_modelo.py ruta/al/starbucks.csv`. El script compara las predicciones exportadas con las de sklearn y guarda el modelo y los gráficos actualizados.
# Modelo-de-prediccion-de-pedidos-starbucks-proyecto-de-sie-
