"""
modelado.py — Clasificador, validación cruzada y estrategias de balanceo.

Clasificador base: Regresión Logística (simple, interpretable y sensible a la escala y a los
outliers, por lo que deja ver el efecto del preprocesamiento).
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate

SEMILLA = 42
METRICAS = {"accuracy": "accuracy", "balanced_acc": "balanced_accuracy", "precision": "precision",
            "recall": "recall", "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}


def modelo_base(class_weight=None):
    return LogisticRegression(max_iter=3000, class_weight=class_weight, random_state=SEMILLA)


def pipeline(preprocesador, balanceo="ninguno"):
    """
    balanceo: 'ninguno' | 'ponderacion' | 'sobremuestreo' | 'submuestreo' | 'smote'
    El remuestreo va DENTRO del pipeline de imblearn: solo se aplica al entrenar
    (nunca a los datos de validación o prueba).
    """
    pasos = [("prep", preprocesador)]
    if balanceo == "sobremuestreo":
        pasos.append(("balanceo", RandomOverSampler(random_state=SEMILLA)))
    elif balanceo == "submuestreo":
        pasos.append(("balanceo", RandomUnderSampler(random_state=SEMILLA)))
    elif balanceo == "smote":
        pasos.append(("balanceo", SMOTE(random_state=SEMILLA)))
    pasos.append(("modelo", modelo_base("balanced" if balanceo == "ponderacion" else None)))
    return ImbPipeline(pasos)


def evaluar_cv(pipe, X, y, folds=5, repeticiones=1):
    """Validación cruzada estratificada; regresa promedio y desviación de cada métrica."""
    filas = []
    for r in range(repeticiones):
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEMILLA + r)
        res = cross_validate(pipe, X, y, cv=cv, scoring=METRICAS)
        filas.append({k: res[f"test_{k}"] for k in METRICAS})
    salida = {}
    for k in METRICAS:
        valores = np.concatenate([f[k] for f in filas])
        salida[k] = valores.mean()
        salida[k + "_std"] = valores.std()
    return salida


def comparar(configs, X, y, **kw):
    """configs: dict {nombre: pipeline}. Regresa una tabla con las métricas de CV."""
    return pd.DataFrame({n: evaluar_cv(p, X, y, **kw) for n, p in configs.items()}).T.round(4)


def evaluar_prueba(pipe, X_train, y_train, X_test, y_test):
    """Entrena con todo el entrenamiento y evalúa UNA vez en el conjunto de prueba."""
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {"accuracy": accuracy_score(y_test, pred), "balanced_acc": balanced_accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred), "roc_auc": roc_auc_score(y_test, prob),
            "pr_auc": average_precision_score(y_test, prob), "TP": tp, "FP": fp, "FN": fn, "TN": tn}
