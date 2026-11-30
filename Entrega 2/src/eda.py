"""Analisis exploratorio (EDA): genera las figuras en figures/ y cuenta codigos anomalos."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventanas: solo guardamos PNG
import matplotlib.pyplot as plt
import numpy as np

from datos import CATEGORICAS, DERIVADAS, NOMBRES, OBJETIVO, cargar_crudo, ingenieria, limpiar

RAIZ = Path(__file__).resolve().parents[1]
FIGURAS = RAIZ / "figures"
RESULTADOS = RAIZ / "results"
PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


def guardar(fig, nombre):
    FIGURAS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURAS / nombre, dpi=150)
    plt.close(fig)


def contar_anomalos(df):
    """Cuenta los codigos no documentados en el dataset crudo."""
    anomalos = {
        "EDUCATION": {str(c): int((df["EDUCATION"] == c).sum()) for c in (0, 5, 6)},
        "MARRIAGE": {"0": int((df["MARRIAGE"] == 0).sum())},
        # PAY_x: -2 y 0 no aparecen en la documentacion original (solo -1 y 1..9)
        "PAY_menos2": {c: int((df[c] == -2).sum()) for c in PAY},
        "PAY_cero": {c: int((df[c] == 0).sum()) for c in PAY},
    }
    anomalos["EDUCATION_total"] = sum(anomalos["EDUCATION"].values())
    return anomalos


def figura_clases(df):
    cuentas = df[OBJETIVO].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    barras = ax.bar(["No impago (0)", "Impago (1)"], cuentas.values, color=["#4c72b0", "#c44e52"])
    for b, v in zip(barras, cuentas.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({100 * v / len(df):.1f} %)",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, cuentas.max() * 1.18)
    ax.set_ylabel("Numero de clientes")
    ax.set_title("Distribucion de la variable objetivo")
    guardar(fig, "clases.png")


def figura_retraso(df):
    tasa = df.groupby("PAY_0")[OBJETIVO].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.bar(tasa.index.astype(str), 100 * tasa["mean"], color="#c44e52")
    for i, (m, n) in enumerate(zip(tasa["mean"], tasa["size"])):
        ax.text(i, 100 * m + 1, f"n={n}", ha="center", fontsize=6, rotation=90)
    ax.axhline(100 * df[OBJETIVO].mean(), color="k", ls="--", lw=1, label="Tasa global")
    ax.set_ylim(0, 112)
    ax.set_xlabel("PAY_0 (estado de pago en septiembre; -2/-1/0 = al dia, >0 = meses de retraso)")
    ax.xaxis.label.set_size(7)
    ax.set_ylabel("Tasa de impago (%)")
    ax.set_title("Tasa de impago segun el retraso reciente (PAY_0)")
    ax.legend(fontsize=8)
    guardar(fig, "retraso_pay0.png")


def figura_correlaciones(df):
    cols = [c for c in NOMBRES + DERIVADAS if c not in CATEGORICAS] + [OBJETIVO]
    corr = df[cols].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=6)
    ax.set_yticklabels(cols, fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Correlacion de Pearson")
    ax.set_title("Correlaciones entre variables numericas y objetivo")
    guardar(fig, "correlaciones.png")


def figura_limite(df):
    fig, ax = plt.subplots(figsize=(5, 3.3))
    datos = [df.loc[df[OBJETIVO] == c, "LIMIT_BAL"] / 1000 for c in (0, 1)]
    ax.boxplot(datos, tick_labels=["No impago", "Impago"], showfliers=False)
    ax.set_ylabel("Limite de credito (miles de NT$)")
    ax.set_title("Limite de credito segun clase")
    guardar(fig, "limite_credito.png")


def ejecutar():
    crudo = cargar_crudo()
    anomalos = contar_anomalos(crudo)
    df = ingenieria(limpiar(crudo))
    figura_clases(df)
    figura_retraso(df)
    figura_correlaciones(df)
    figura_limite(df)
    RESULTADOS.mkdir(exist_ok=True)
    with open(RESULTADOS / "codigos_anomalos.json", "w", encoding="utf-8") as f:
        json.dump(anomalos, f, indent=2)
    return anomalos


if __name__ == "__main__":
    print(ejecutar())
