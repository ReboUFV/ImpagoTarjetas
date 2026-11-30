"""Robustez y diagnóstico: curvas de aprendizaje, bootstrap del test y repetición de la partición."""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import learning_curve, train_test_split

from datos import SEMILLA
from modelos import construir_pipeline, mlp, regresion_logistica, validacion_cruzada


def curvas_aprendizaje(Xtr, ytr, cols, ruta):
    """learning_curve (AUC, CV-5) de LR y MLP (arquitectura de la Entrega 2). Dos paneles."""
    tamanos = np.linspace(0.1, 1.0, 6)
    fig, ejes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    salida = {}
    for ax, (clave, nombre, modelo) in zip(ejes, (("lr", "Regresión logística", regresion_logistica()),
                                                  ("mlp", "MLP (32, 16)", mlp()))):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            n, tr, va = learning_curve(construir_pipeline(modelo, cols), Xtr[cols], ytr,
                                       train_sizes=tamanos, cv=validacion_cruzada(),
                                       scoring="roc_auc", n_jobs=-1)
        for m, color, et in ((tr, "#4c72b0", "Entrenamiento"), (va, "#c44e52", "Validación (CV-5)")):
            ax.plot(n, m.mean(axis=1), marker="o", ms=3, color=color, label=et)
            ax.fill_between(n, m.mean(axis=1) - m.std(axis=1), m.mean(axis=1) + m.std(axis=1),
                            color=color, alpha=0.2)
        ax.set_title(nombre)
        ax.set_xlabel("Tamaño del conjunto de entrenamiento")
        ax.grid(alpha=0.3)
        salida[clave] = {"n": [int(v) for v in n], "auc_train": tr.mean(axis=1).tolist(),
                         "auc_val": va.mean(axis=1).tolist()}
    ejes[0].set_ylabel("AUC")
    ejes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Curvas de aprendizaje", y=1.0)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return salida


def bootstrap_test(yte, prob_lr, prob_mlp, n_boot=1000, semilla=SEMILLA):
    """IC 95 % bootstrap (percentiles 2,5-97,5) de la AUC de test de LR y MLP y de la diferencia pareada.

    Cada remuestreo (con reemplazo) usa los mismos índices para ambos modelos (diferencia pareada).
    """
    rng = np.random.default_rng(semilla)
    y = np.asarray(yte)
    n = len(y)
    a_lr, a_mlp = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        a_lr[b] = roc_auc_score(y[idx], prob_lr[idx])
        a_mlp[b] = roc_auc_score(y[idx], prob_mlp[idx])
    dif = a_mlp - a_lr

    def ic(v):
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    return {"n_boot": n_boot, "lr_ic": ic(a_lr), "mlp_ic": ic(a_mlp), "dif_ic": ic(dif),
            "dif_media": float(dif.mean()), "dif_puntual": float(roc_auc_score(y, prob_mlp)
                                                                  - roc_auc_score(y, prob_lr)),
            "p_dif_menor_0": float((dif < 0).mean())}


def _una_particion(semilla, X, y, cols):
    """Parte train/test con la semilla dada y devuelve la AUC de test de LR y MLP (Entrega 2)."""
    warnings.filterwarnings("ignore")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=semilla)
    out = []
    for modelo in (regresion_logistica(), mlp()):
        pipe = construir_pipeline(modelo, cols).fit(Xtr[cols], ytr)
        out.append(float(roc_auc_score(yte, pipe.predict_proba(Xte[cols])[:, 1])))
    return out


def repetir_particiones(X, y, cols, semillas=(0, 1, 2, 3, 4)):
    """Repite la partición 80/20 con varias semillas: AUC de test de LR y MLP (media ± sd)."""
    res = Parallel(n_jobs=-1)(delayed(_una_particion)(s, X, y, cols) for s in semillas)
    lr = np.array([r[0] for r in res])
    ml = np.array([r[1] for r in res])
    return {"semillas": list(semillas), "lr": lr.tolist(), "mlp": ml.tolist(),
            "lr_media": float(lr.mean()), "lr_sd": float(lr.std(ddof=1)),
            "mlp_media": float(ml.mean()), "mlp_sd": float(ml.std(ddof=1))}
