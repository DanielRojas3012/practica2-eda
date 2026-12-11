"""
datos.py — Carga de los datasets (carpeta data/raw) y definición de variables.

Solo se hacen correcciones de TIPO y de FORMATO que no dependen de los datos
(no se calcula nada con estadísticas, para no filtrar información de prueba).
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEMILLA = 42


def cargar_titanic(crudo=False):
    df = pd.read_csv(os.path.join(RAIZ, "data", "raw", "titanic.csv"))
    if crudo:
        return df
    df = df.copy()
    df["Pclass"] = df["Pclass"].map({1: "1ra", 2: "2da", 3: "3ra"})       # clase = categoría ordinal
    df["cabina_registrada"] = df["Cabin"].notna().astype(int)             # la ausencia es informativa
    return df


TITANIC = {
    "nombre": "Titanic", "objetivo": "Survived", "positiva": "Sobrevivió (1)",
    "num": ["Age", "Fare", "SibSp", "Parch", "cabina_registrada"],
    "cat": ["Pclass", "Sex", "Embarked"],
    "descartadas": {"PassengerId": "identificador único, no aporta información",
                    "Name": "texto libre casi único (identificador)",
                    "Ticket": "código casi único (681 valores en 891 filas)",
                    "Cabin": "77% ausente; se reemplaza por el indicador 'cabina_registrada'"},
}


def cargar_telco(crudo=False):
    df = pd.read_csv(os.path.join(RAIZ, "data", "raw", "telco_churn.csv"))
    if crudo:
        return df
    df = df.copy()
    # TotalCharges viene como texto; 11 clientes nuevos (tenure = 0) tienen " " (espacio): valor inválido -> NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", np.nan))
    # SeniorCitizen viene como 0/1 mientras que las demás binarias son Yes/No: se homogeniza
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


TELCO = {
    "nombre": "Telco Customer Churn", "objetivo": "Churn", "positiva": "Abandona (1)",
    "num": ["tenure", "MonthlyCharges", "TotalCharges"],
    "cat": ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"],
    "descartadas": {"customerID": "identificador único, no aporta información"},
}


def separar(df, cfg, test_size=0.2):
    """Separación estratificada 80/20 ANTES de cualquier imputación, winsorización o balanceo."""
    X = df[cfg["num"] + cfg["cat"]]
    y = df[cfg["objetivo"]]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEMILLA)
