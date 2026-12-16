# Predicción de energía eólica con series temporales

Predicción de la producción diaria del parque eólico de Sotavento (Galicia) a 1-7 días vista, comparando un modelo de persistencia, ARIMA y una red LSTM.

Práctica de *Tecnologías de Inteligencia Artificial* del Máster en Big Data e IA (UAM).

## Datos

`eolica.csv`: tres años de datos diarios con velocidad y dirección del viento y energía producida. Paso la energía a porcentaje sobre la máxima diaria posible (17.560 kW instalados × 24 h) para trabajar con un valor más interpretable.

## Qué hay en el notebook

1. **Análisis de la serie**: huecos (interpolación lineal), descomposición con distintos periodos, tests de estacionariedad ADF y KPSS, ACF y PACF.
2. **Modelo de persistencia** como referencia: mañana igual que hoy.
3. **ARIMA**: primero un (3,0,0) y después búsqueda en rejilla del orden, que da (5,0,5).
4. **LSTM** de una capa (200 unidades, dropout 0,4) con ventanas de 24 días, un modelo por horizonte. El escalado se ajusta solo con 2016, 2017 sirve de validación con parada temprana para elegir las épocas y después se reentrena con 2016+2017.
5. **Comparativa** de los tres modelos por horizonte sobre el test (2018).

## Resultados

MAE medio sobre los 7 horizontes, en % de la producción máxima:

| Modelo | MAE |
|---|---|
| Persistencia | 14,30 % |
| ARIMA (5,0,5) | 12,33 % |
| LSTM | 11,97 % |

Todos aciertan bastante mejor a un día (el LSTM, en torno al 10 %) y a partir del tercer día las predicciones se aplanan hacia la media. Tiene sentido: la producción depende del tiempo meteorológico, y con solo el histórico de la propia serie es difícil anticipar un temporal con varios días de antelación. El siguiente paso sería meter variables meteorológicas como entrada.

## Ejecución

```bash
pip install -r requirements.txt
jupyter notebook prediccion_eolica.ipynb
```

`auxiliary.py` contiene funciones de apoyo para entrenar y predecir con SARIMAX facilitadas en la asignatura. Las predicciones se cachean en ficheros `.npy` para no reentrenar cada vez.
