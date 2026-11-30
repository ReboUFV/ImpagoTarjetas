"""Equidad en test: TPR y tasa de predicciones positivas por sexo y por grupo de edad."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GRUPOS = ["hombres", "mujeres", "joven", "medio", "mayor"]
ETIQUETAS = {"hombres": "Hombres", "mujeres": "Mujeres", "joven": "< 30 años",
             "medio": "30–45 años", "mayor": "> 45 años"}


def mascaras(Xte):
    """Máscaras booleanas de cada grupo (SEX: 1 hombre, 2 mujer; edad <30, 30-45, >45)."""
    sexo, edad = Xte["SEX"].to_numpy(), Xte["AGE"].to_numpy()
    return {"hombres": sexo == 1, "mujeres": sexo == 2, "joven": edad < 30,
            "medio": (edad >= 30) & (edad <= 45), "mayor": edad > 45}


def tasas_grupos(Xte, yte, prob, umbral):
    """Por grupo: TPR (recall entre los impagos reales) y tasa de predicciones positivas (TPP)."""
    y = np.asarray(yte)
    pred = np.asarray(prob) >= umbral
    out = {}
    for g, m in mascaras(Xte).items():
        real = m & (y == 1)
        out[g] = {"n": int(m.sum()), "n_impago": int(real.sum()),
                  "tpr": float(pred[real].mean()), "tpp": float(pred[m].mean())}
    return out


def figura_equidad(eq_todas, eq_sp, ruta):
    """Barras agrupadas: TPR (izq.) y tasa de predicciones positivas (dcha.) por grupo y modelo."""
    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(GRUPOS))
    w = 0.38
    for ax, clave, titulo in ((ejes[0], "tpr", "Tasa de verdaderos positivos (TPR)"),
                              (ejes[1], "tpp", "Tasa de predicciones positivas")):
        for k, (eq, nombre, color) in enumerate(((eq_todas, "LR con todas las variables", "#4c72b0"),
                                                 (eq_sp, "LR sin atributos protegidos", "#dd8452"))):
            vals = [eq[g][clave] for g in GRUPOS]
            barras = ax.bar(x + (k - 0.5) * w, vals, w, label=nombre, color=color)
            for b, v in zip(barras, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}".replace(".", ","),
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([ETIQUETAS[g] for g in GRUPOS], fontsize=8)
        ax.set_ylim(0, 0.85)
        ax.set_title(titulo)
        ax.grid(alpha=0.3, axis="y")
    ejes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Equidad en el conjunto de test por sexo y edad", y=1.0)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
