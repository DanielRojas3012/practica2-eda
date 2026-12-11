"""
graficas.py — Gráficas del EDA. Cada función recibe la PREGUNTA que responde como título.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
COLORES = {0: "#4C72B0", 1: "#DD8452"}
CARPETA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figuras")


def _guardar(fig, archivo):
    os.makedirs(CARPETA, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA, archivo), dpi=130, bbox_inches="tight")
    return fig


def histograma(df, col, objetivo, pregunta, archivo, log=False, bins=30):
    """Histograma + densidad por clase."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for clase in sorted(df[objetivo].unique()):
        datos = df.loc[df[objetivo] == clase, col].dropna()
        if log:
            datos = np.log1p(datos)
        sns.histplot(datos, bins=bins, stat="density", kde=True, alpha=0.45, ax=ax,
                     color=COLORES[clase], label=f"{objetivo} = {clase}")
    ax.set_xlabel(f"log(1 + {col})" if log else col)
    ax.set_title(pregunta, fontsize=11)
    ax.legend()
    return _guardar(fig, archivo)


def boxplot(df, col, por, pregunta, archivo):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x=por, y=col, ax=ax, hue=por, legend=False)
    ax.set_title(pregunta, fontsize=11)
    return _guardar(fig, archivo)


def tasa_por_categoria(df, col, objetivo, pregunta, archivo):
    """Frecuencia de cada categoría (barras) y tasa de la clase positiva (puntos)."""
    tabla = df.groupby(col, observed=True)[objetivo].agg(["count", "mean"]).sort_values("mean")
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.bar(tabla.index.astype(str), tabla["count"], color="#b0c4de")
    ax1.set_ylabel("Número de registros")
    ax2 = ax1.twinx()
    ax2.plot(tabla.index.astype(str), 100 * tabla["mean"], "o-", color="#C44E52", lw=2)
    ax2.set_ylabel(f"% {objetivo} = 1", color="#C44E52")
    ax2.set_ylim(0, 100)
    ax2.grid(False)
    for x, v in zip(tabla.index.astype(str), tabla["mean"]):
        ax2.annotate(f"{100*v:.0f}%", (x, 100 * v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax1.set_title(pregunta, fontsize=11)
    plt.setp(ax1.get_xticklabels(), rotation=15)
    return _guardar(fig, archivo)


def matriz_correlacion(df, cols, pregunta, archivo, metodo="pearson"):
    corr = df[cols].corr(method=metodo)
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 2, 0.9 * len(cols) + 1.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, square=True)
    ax.set_title(pregunta, fontsize=11)
    return _guardar(fig, archivo)


def distribucion_clases(y, pregunta, archivo, etiquetas=None):
    conteo = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    barras = ax.bar([etiquetas.get(i, i) if etiquetas else str(i) for i in conteo.index], conteo.values,
                    color=[COLORES[i] for i in conteo.index])
    for b, v in zip(barras, conteo.values):
        ax.annotate(f"{v}\n({100*v/conteo.sum():.1f}%)", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom")
    ax.set_ylim(0, conteo.max() * 1.2)
    ax.set_title(pregunta, fontsize=11)
    return _guardar(fig, archivo)


def tasa_por_intervalos(df, col, objetivo, bins, pregunta, archivo):
    """Relación posiblemente NO lineal: tasa de la clase positiva por intervalos de una numérica."""
    tmp = df[[col, objetivo]].dropna().copy()
    tmp["intervalo"] = pd.cut(tmp[col], bins=bins, include_lowest=True)
    tabla = tmp.groupby("intervalo", observed=True)[objetivo].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(tabla.index.astype(str), 100 * tabla["mean"], "o-", lw=2, color="#C44E52")
    for i, (m, n) in enumerate(zip(tabla["mean"], tabla["count"])):
        ax.annotate(f"n={n}", (i, 100 * m), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_ylabel(f"% {objetivo} = 1")
    ax.set_xlabel(col)
    ax.set_ylim(0, 100)
    ax.set_title(pregunta, fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=20)
    return _guardar(fig, archivo)


def comparar_distribuciones(series, pregunta, archivo, bins=30):
    """Histogramas superpuestos de una variable con distintas imputaciones/winsorizaciones."""
    fig, axes = plt.subplots(1, len(series), figsize=(4.2 * len(series), 3.6), sharey=True)
    for ax, (nombre, s) in zip(np.atleast_1d(axes), series.items()):
        ax.hist(s.dropna(), bins=bins, color="#4C72B0", alpha=0.8)
        ax.set_title(nombre, fontsize=10)
    fig.suptitle(pregunta, fontsize=11)
    return _guardar(fig, archivo)


def boxplots_antes_despues(series, pregunta, archivo):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([s.dropna() for s in series.values()], tick_labels=list(series.keys()))
    ax.set_title(pregunta, fontsize=11)
    return _guardar(fig, archivo)


def barras_metricas(tabla, metricas, pregunta, archivo):
    fig, ax = plt.subplots(figsize=(9, 4))
    tabla[metricas].plot(kind="bar", ax=ax, rot=15)
    ax.set_ylim(0, 1)
    ax.set_title(pregunta, fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    return _guardar(fig, archivo)
