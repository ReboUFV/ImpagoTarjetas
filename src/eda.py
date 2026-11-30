"""Análisis exploratorio (EDA): figuras en figures/, códigos anómalos y análisis no supervisado."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import silhouette_score

from datos import CATEGORICAS, DERIVADAS, NOMBRES, OBJETIVO, SEMILLA, cargar_crudo, ingenieria, limpiar
from modelos import construir_pipeline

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
    """Cuenta los códigos no documentados en el dataset crudo."""
    anomalos = {
        "EDUCATION": {str(c): int((df["EDUCATION"] == c).sum()) for c in (0, 5, 6)},
        "MARRIAGE": {"0": int((df["MARRIAGE"] == 0).sum())},
        # PAY_x: -2 y 0 no aparecen en la documentación original (solo -1 y 1..9)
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
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({100 * v / len(df):.1f} %)".replace(".", ","),
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, cuentas.max() * 1.18)
    ax.set_ylabel("Número de clientes")
    ax.set_title("Distribución de la variable objetivo")
    guardar(fig, "clases.png")


def figura_retraso(df):
    """Tasa de impago por valor de PAY_0. El tamaño n de cada grupo va en la etiqueta del eje X
    (así no se solapa con la línea de la tasa global)."""
    tasa = df.groupby("PAY_0")[OBJETIVO].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.bar(range(len(tasa)), 100 * tasa["mean"], color="#c44e52")
    ax.set_xticks(range(len(tasa)))
    ax.set_xticklabels([f"{k}\nn={n}" for k, n in zip(tasa.index, tasa["size"])], fontsize=6.5)
    ax.axhline(100 * df[OBJETIVO].mean(), color="k", ls="--", lw=1, label="Tasa global de impago")
    ax.set_ylim(0, 100)
    ax.set_xlabel("PAY_0: estado de pago en septiembre (−2, −1, 0 = al día; >0 = meses de retraso)",
                  fontsize=8)
    ax.set_ylabel("Tasa de impago (%)")
    ax.set_title("Tasa de impago según el retraso reciente (PAY_0)")
    ax.legend(fontsize=8, loc="upper left")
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
    fig.colorbar(im, ax=ax, fraction=0.046, label="Correlación de Pearson")
    ax.set_title("Correlaciones entre variables numéricas y objetivo")
    guardar(fig, "correlaciones.png")


def figura_limite(df):
    fig, ax = plt.subplots(figsize=(5, 3.3))
    datos = [df.loc[df[OBJETIVO] == c, "LIMIT_BAL"] / 1000 for c in (0, 1)]
    ax.boxplot(datos, tick_labels=["No impago", "Impago"], showfliers=False)
    ax.set_ylabel("Límite de crédito (miles de NT$)")
    ax.set_title("Límite de crédito según clase")
    guardar(fig, "limite_credito.png")


def no_supervisado(df):
    """PCA a 2D (variables estandarizadas, categóricas en one-hot) y k-means con k elegido por silueta.

    Se hace sobre las 27 variables de todo el dataset (análisis exploratorio, sin usar la etiqueta
    para ajustar nada). La silueta se calcula sobre una muestra aleatoria de 5000 clientes.
    """
    cols = NOMBRES + DERIVADAS
    y = df[OBJETIVO].to_numpy()
    pre = construir_pipeline(DummyClassifier(), cols).named_steps["pre"]
    Z = pre.fit_transform(df[cols])
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)

    pca = PCA(n_components=2, random_state=SEMILLA)
    P = pca.fit_transform(Z)

    rng = np.random.default_rng(SEMILLA)
    muestra = rng.choice(len(Z), size=5000, replace=False)
    siluetas, modelos = {}, {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(Z)
        modelos[k] = km
        siluetas[k] = float(silhouette_score(Z[muestra], km.labels_[muestra]))
    k_opt = max(siluetas, key=siluetas.get)
    etiquetas = modelos[k_opt].labels_
    # Se renumeran los clusters de menor a mayor tasa de impago
    tasas0 = [y[etiquetas == c].mean() for c in range(k_opt)]
    orden = np.argsort(tasas0)
    mapa = {int(c): i for i, c in enumerate(orden)}
    etiquetas = np.array([mapa[int(c)] for c in etiquetas])
    tasas = [float(y[etiquetas == c].mean()) for c in range(k_opt)]
    tamanos = [int((etiquetas == c).sum()) for c in range(k_opt)]

    fig, ejes = plt.subplots(1, 3, figsize=(13, 3.9))
    for c, color, nombre in ((0, "#4c72b0", "No impago"), (1, "#c44e52", "Impago")):
        m = y == c
        ejes[0].scatter(P[m, 0], P[m, 1], s=3, alpha=0.25, color=color, label=nombre)
    ejes[0].set_title("PCA coloreado por clase")
    ejes[0].legend(markerscale=4, fontsize=8)
    cmap = plt.get_cmap("tab10")
    for c in range(k_opt):
        m = etiquetas == c
        ejes[1].scatter(P[m, 0], P[m, 1], s=3, alpha=0.25, color=cmap(c),
                        label=f"Cluster {c + 1} ({100 * tasas[c]:.1f} % impago)".replace(".", ","))
    ejes[1].set_title(f"PCA coloreado por k-means (k = {k_opt})")
    ejes[1].legend(markerscale=4, fontsize=7)
    for ax in ejes[:2]:
        v1 = f"{100 * pca.explained_variance_ratio_[0]:.1f}".replace(".", ",")
        v2 = f"{100 * pca.explained_variance_ratio_[1]:.1f}".replace(".", ",")
        ax.set_xlabel(f"Componente 1 ({v1} % de la varianza)")
        ax.set_ylabel(f"Componente 2 ({v2} % de la varianza)")
    ejes[2].plot(list(siluetas), list(siluetas.values()), marker="o", color="#55a868")
    ejes[2].axvline(k_opt, color="k", ls=":", lw=1)
    ejes[2].set_xlabel("Número de clusters k")
    ejes[2].set_ylabel("Coeficiente de silueta (muestra de 5000)")
    ejes[2].set_title("Elección de k por silueta")
    ejes[2].grid(alpha=0.3)
    guardar(fig, "pca_kmeans.png")

    return {"varianza_explicada": [float(v) for v in pca.explained_variance_ratio_],
            "siluetas": {str(k): v for k, v in siluetas.items()}, "k": int(k_opt),
            "silueta_k": siluetas[k_opt], "tasas_cluster": tasas, "tamanos_cluster": tamanos}


def ejecutar():
    crudo = cargar_crudo()
    anomalos = contar_anomalos(crudo)
    df = ingenieria(limpiar(crudo))
    figura_clases(df)
    figura_retraso(df)
    figura_correlaciones(df)
    figura_limite(df)
    nosup = no_supervisado(df)
    RESULTADOS.mkdir(exist_ok=True)
    with open(RESULTADOS / "codigos_anomalos.json", "w", encoding="utf-8") as f:
        json.dump(anomalos, f, indent=2)
    return anomalos, nosup


if __name__ == "__main__":
    print(ejecutar())
