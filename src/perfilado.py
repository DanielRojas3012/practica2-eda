"""
perfilado.py — Data profiling: radiografía de cada columna y chequeos de calidad.
"""
import numpy as np
import pandas as pd
from scipy import stats


def columnas_por_tipo(df, excluir=()):
    """Separa columnas numéricas y categóricas (texto)."""
    num = [c for c in df.select_dtypes(include="number").columns if c not in excluir]
    cat = [c for c in df.select_dtypes(include=["object", "string", "category"]).columns if c not in excluir]
    return num, cat


def perfil_numericas(df, cols):
    """Tipo, válidos, ausentes, únicos, min, max, media, mediana, desviación, percentiles,
    asimetría y outliers según el rango intercuartílico (IQR)."""
    filas = []
    for c in cols:
        s = df[c]
        v = s.dropna()
        q1, q3 = v.quantile([0.25, 0.75])
        iqr = q3 - q1
        lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        filas.append({
            "variable": c, "tipo": str(s.dtype), "validos": int(v.size), "ausentes": int(s.isna().sum()),
            "%ausentes": round(100 * s.isna().mean(), 2), "unicos": int(v.nunique()),
            "min": v.min(), "p1": v.quantile(.01), "p25": q1, "mediana": v.median(), "media": v.mean(),
            "p75": q3, "p99": v.quantile(.99), "max": v.max(), "desv_est": v.std(),
            "asimetria": stats.skew(v), "outliers_IQR": int(((v < lim_inf) | (v > lim_sup)).sum()),
            "%outliers_IQR": round(100 * ((v < lim_inf) | (v > lim_sup)).mean(), 2),
            "negativos": int((v < 0).sum()),
        })
    return pd.DataFrame(filas).set_index("variable").round(3)


def perfil_categoricas(df, cols, top=5):
    """Tipo, válidos, ausentes, únicos, moda, frecuencia de la moda y categorías raras (<1%)."""
    filas = []
    for c in cols:
        s = df[c]
        v = s.dropna()
        frec = v.value_counts(normalize=True)
        filas.append({
            "variable": c, "tipo": str(s.dtype), "validos": int(v.size), "ausentes": int(s.isna().sum()),
            "%ausentes": round(100 * s.isna().mean(), 2), "unicos": int(v.nunique()),
            "moda": frec.index[0] if len(frec) else None,
            "%moda": round(100 * frec.iloc[0], 2) if len(frec) else None,
            "categorias_raras(<1%)": int((frec < 0.01).sum()),
            "top_frecuencias": ", ".join(f"{k}: {100*p:.1f}%" for k, p in frec.head(top).items()),
        })
    return pd.DataFrame(filas).set_index("variable")


def chequeos_generales(df, umbral_casi_constante=0.95):
    """Duplicados, columnas constantes o casi constantes, identificadores, textos vacíos
    y categorías inconsistentes (mismo valor con distinta mayúscula/espacios)."""
    res = {"filas": len(df), "columnas": df.shape[1], "filas_duplicadas": int(df.duplicated().sum())}
    res["constantes"] = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    res["casi_constantes"] = [c for c in df.columns
                              if df[c].value_counts(normalize=True, dropna=False).iloc[0] >= umbral_casi_constante]
    res["identificadores_unicos"] = [c for c in df.columns if df[c].nunique() == len(df)]
    texto = df.select_dtypes(include=["object", "string"])
    res["celdas_texto_vacio"] = {c: int((texto[c].astype(str).str.strip() == "").sum())
                                 for c in texto.columns if (texto[c].astype(str).str.strip() == "").any()}
    inconsistentes = {}
    for c in texto.columns:
        v = texto[c].dropna().astype(str)
        norm = v.str.strip().str.lower()
        if norm.nunique() < v.nunique():
            inconsistentes[c] = sorted(v.unique())[:10]
    res["categorias_inconsistentes"] = inconsistentes
    return res


def correlaciones_altas(df, cols, umbral=0.8):
    """Pares de variables numéricas con |correlación de Pearson| >= umbral."""
    corr = df[cols].corr()
    pares = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if abs(corr.loc[a, b]) >= umbral:
                pares.append((a, b, round(corr.loc[a, b], 3)))
    return pares


def v_de_cramer(x, y):
    """Asociación entre dos variables categóricas (0 = nada, 1 = total)."""
    tabla = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(tabla, correction=False)[0]
    n = tabla.values.sum()
    r, k = tabla.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1))) if min(r, k) > 1 else 0.0


def asociacion_con_objetivo(df, objetivo, num, cat):
    """
    Qué tan relacionada está cada variable con la clase:
      - numéricas: correlación punto-biserial (|r|)
      - categóricas: V de Cramér
    Valores muy altos (> 0.7) pueden indicar fuga de información.
    """
    y = df[objetivo]
    filas = []
    for c in num:
        m = df[c].notna()
        filas.append({"variable": c, "tipo": "numérica", "medida": "|r punto-biserial|",
                      "asociacion": abs(stats.pointbiserialr(y[m], df.loc[m, c])[0])})
    for c in cat:
        filas.append({"variable": c, "tipo": "categórica", "medida": "V de Cramér",
                      "asociacion": v_de_cramer(df[c].fillna("NA"), y)})
    return pd.DataFrame(filas).sort_values("asociacion", ascending=False).round(3).set_index("variable")


def razon_desbalance(y):
    """IR = N_mayoritaria / N_minoritaria."""
    conteo = y.value_counts()
    return {"conteo": conteo.to_dict(), "porcentaje": (100 * conteo / conteo.sum()).round(2).to_dict(),
            "IR": round(conteo.max() / conteo.min(), 3), "desbalanceado(IR>1.5)": bool(conteo.max() / conteo.min() > 1.5)}
