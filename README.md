# Práctica 2: EDA y preparación de datos

Práctica 2 de Inteligencia Artificial (ESCOM-IPN). Aquí reviso a fondo dos datasets antes de entrenar nada: el **Titanic** (¿el pasajero sobrevivió?) y **Telco Customer Churn** (¿el cliente se da de baja?). Busco problemas de calidad, hago el análisis exploratorio y comparo formas de imputar, recortar valores extremos y balancear clases, midiendo qué tanto le ayuda cada decisión a una regresión logística.

El reporte completo está en `Practica2_EDA.docx`.

## Qué hay en cada carpeta

```
practica2_eda/
├── data/raw/           # los dos CSV originales, sin tocar (fuentes en data/FUENTES.md)
├── src/
│   ├── datos.py            # cargar, corregir tipos y separar 80/20
│   ├── perfilado.py        # perfil de columnas, duplicados, identificadores, correlaciones
│   ├── preprocesamiento.py # imputación y winsorización dentro de un pipeline
│   ├── modelado.py         # regresión logística, balanceo y validación cruzada
│   └── graficas.py         # las gráficas del EDA
├── notebooks/
│   ├── 01_Titanic.ipynb    # todo el proceso del Titanic, ya ejecutado
│   └── 02_Telco.ipynb      # todo el proceso de Telco, ya ejecutado
├── figuras/            # gráficas que generan los notebooks
├── resultados/         # tablas CSV y un resumen JSON por dataset
├── requirements.txt
└── ai_log.md           # declaración de uso de IA
```

## Instalación

Se necesita Python 3.10 o más nuevo.

```bash
python -m venv venv
venv\Scripts\activate          # en Windows
# source venv/bin/activate     # en Linux o Mac
pip install -r requirements.txt
```

## Cómo correrlo

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_Titanic.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_Telco.ipynb
```

Cada uno tarda menos de 30 segundos. Todo usa la semilla 42, así que los números salen iguales cada vez.

## Cómo está armado

- Primero se separa 80 % entrenamiento y 20 % prueba, y **después** se imputa, se recorta y se balancea. Así el conjunto de prueba nunca "se cuela" en las decisiones.
- Todo va dentro de un pipeline, para que cada fold de la validación cruzada aprenda sus propios valores de imputación y sus propios límites.
- Las comparaciones se hacen con validación cruzada estratificada 5×3 sobre el entrenamiento.
- El conjunto de prueba se usa una sola vez, al final.
