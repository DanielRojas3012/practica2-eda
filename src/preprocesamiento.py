"""
preprocesamiento.py — Imputación, winsorización y armado del pipeline de preprocesamiento.

Regla clave: todo se AJUSTA (fit) solo con el conjunto de entrenamiento y se APLICA (transform)
a entrenamiento y prueba. Por eso todo vive dentro de un Pipeline de scikit-learn: en validación
cruzada, cada fold se ajusta solo con sus datos de entrenamiento (sin fuga de información).
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ===========================================================================
# Winsorización
# ===========================================================================
class Winsorizador(BaseEstimator, TransformerMixin):
    """
    Recorta (no elimina) los valores extremos a un límite inferior y uno superior.
      metodo='iqr': límites = Q1 - k·IQR  y  Q3 + k·IQR   (k = 1.5)
      metodo='pct': límites = percentil p_inf  y  percentil p_sup  (1 y 99)
    Los límites se calculan en fit() con los datos de entrenamiento (ignorando NaN).
    """

    def __init__(self, metodo="iqr", k=1.5, p_inf=0.01, p_sup=0.99):
        self.metodo = metodo
        self.k = k
        self.p_inf = p_inf
        self.p_sup = p_sup

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        if self.metodo == "iqr":
            q1, q3 = X.quantile(0.25), X.quantile(0.75)
            iqr = q3 - q1
            self.inf_, self.sup_ = q1 - self.k * iqr, q3 + self.k * iqr
        elif self.metodo == "pct":
            self.inf_, self.sup_ = X.quantile(self.p_inf), X.quantile(self.p_sup)
        else:
            raise ValueError("metodo debe ser 'iqr' o 'pct'")
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        return X.clip(lower=self.inf_.values, upper=self.sup_.values, axis=1).values

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


def winsorizar_serie(s_train, s, metodo):
    """Versión simple para una sola columna (para comparar antes/después)."""
    w = Winsorizador(metodo=metodo).fit(s_train.to_frame())
    return pd.Series(w.transform(s.to_frame()).ravel(), index=s.index, name=s.name), \
        float(w.inf_.iloc[0]), float(w.sup_.iloc[0])


# ===========================================================================
# Pipeline de preprocesamiento
# ===========================================================================
def _pasos_numericos(imput_num, indicador, winsor):
    pasos = []
    if winsor:
        pasos.append(("winsor", Winsorizador(metodo=winsor)))
    if imput_num == "knn":
        # KNN necesita escalas comparables: primero escalamos (StandardScaler ignora los NaN)
        pasos += [("escala", StandardScaler()), ("imputa", KNNImputer(n_neighbors=5, add_indicator=indicador))]
    else:
        pasos += [("imputa", SimpleImputer(strategy=imput_num, add_indicator=indicador)),
                  ("escala", StandardScaler())]
    return pasos


def construir_preprocesador(num_cols, cat_cols, imput_num="median", imput_cat="most_frequent",
                            indicador=False, winsor=None, cols_winsor=None):
    """
    imput_num:   'mean' | 'median' | 'knn'
    imput_cat:   'most_frequent' (moda) | 'constant' (categoría 'Desconocido')
    indicador:   agrega columnas 0/1 "estaba ausente" para las variables con faltantes
    winsor:      None | 'iqr' | 'pct'  (se aplica ANTES de imputar)
    cols_winsor: numéricas a winsorizar (por defecto, todas). Ojo: en variables discretas con
                 muchos ceros (p. ej. Parch) el IQR vale 0 y la winsorización las aplastaría.
    """
    cols_winsor = list(num_cols) if (winsor and cols_winsor is None) else list(cols_winsor or [])
    resto = [c for c in num_cols if c not in cols_winsor]
    pasos_cat = [
        ("imputa", SimpleImputer(strategy=imput_cat, fill_value="Desconocido", add_indicator=indicador)),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
    transformadores = []
    if cols_winsor:
        transformadores.append(("num_w", Pipeline(_pasos_numericos(imput_num, indicador, winsor)), cols_winsor))
    if resto:
        transformadores.append(("num", Pipeline(_pasos_numericos(imput_num, indicador, None)), resto))
    transformadores.append(("cat", Pipeline(pasos_cat), cat_cols))
    return ColumnTransformer(transformadores)


# ===========================================================================
# Comparación de estrategias de imputación sobre UNA variable
# ===========================================================================
def comparar_imputacion_numerica(train, col, otras_num=None):
    """
    Imputa 'col' con media, mediana y KNN (usando otras numéricas) y mide qué le pasa a la
    distribución: media, desviación, varianza, % de valores idénticos al imputado
    (concentración artificial) y distancia KS respecto a los valores observados.
    """
    obs = train[col].dropna()
    resultados, series = [], {"Observados (sin ausentes)": obs}
    candidatas = {"A: media": train[col].fillna(obs.mean()), "B: mediana": train[col].fillna(obs.median())}
    if otras_num:
        cols = [col] + list(otras_num)
        esc = StandardScaler().fit(train[cols])
        imp = KNNImputer(n_neighbors=5).fit_transform(esc.transform(train[cols]))
        candidatas["Opcional: KNN"] = pd.Series(esc.inverse_transform(imp)[:, 0], index=train.index)
    for nombre, s in [("Observados (sin ausentes)", obs)] + list(candidatas.items()):
        moda_frec = s.round(4).value_counts(normalize=True).iloc[0]
        fila = {"estrategia": nombre, "n": len(s), "media": s.mean(), "mediana": s.median(),
                "desv_est": s.std(), "varianza": s.var(),
                "%valor_mas_repetido": 100 * moda_frec,
                "KS_vs_observados": stats.ks_2samp(obs, s).statistic if nombre != "Observados (sin ausentes)" else 0.0}
        resultados.append(fila)
        series[nombre] = s
    df = pd.DataFrame(resultados).set_index("estrategia").round(3)
    base = df.loc["Observados (sin ausentes)", "varianza"]
    df["cambio_varianza_%"] = (100 * (df["varianza"] / base - 1)).round(2)
    return df, series


def comparar_imputacion_categorica(train, col):
    """Frecuencias de la variable antes y después de imputar con moda o 'Desconocido'."""
    antes = train[col].value_counts(dropna=False, normalize=True).mul(100).round(2)
    moda = train[col].fillna(train[col].mode()[0]).value_counts(normalize=True).mul(100).round(2)
    desc = train[col].fillna("Desconocido").value_counts(normalize=True).mul(100).round(2)
    return pd.DataFrame({"Original (% con NaN)": antes, "A: moda (%)": moda, "B: Desconocido (%)": desc}).fillna(0)
