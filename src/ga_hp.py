"""GA de hiperparámetros de la MLP (H3) y comparación con búsqueda aleatoria.

Codificación del cromosoma (binario, 18 bits = 4 genes concatenados) y función de mapeo, como en clase:
cada gen es un entero v en [0, 2^b - 1] (binario natural) que se mapea linealmente a su rango:

    valor = mínimo + (máximo - mínimo) * v / (2^b - 1)

    gen                      bits   rango            mapeo
    neuronas capa 1            5    8 .. 128         entero (redondeo)
    neuronas capa 2            5    0 .. 64          entero (redondeo); 0 = una sola capa oculta
    log10(alpha)               4    -5 .. -1         real; alpha = 10^valor
    log10(learning_rate_init)  4    -4 .. -2         real; lr = 10^valor

Aptitud: AUC media de CV (3 particiones) de la MLP sobre un SUBMUESTREO estratificado del train
(para acotar el coste). La MLP usa early_stopping=True y max_iter=200.
"""
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from datos import SEMILLA
from ga import motor_ga
from modelos import construir_pipeline, mlp

# (nombre, bits, mínimo, máximo)
GENES = [("neuronas1", 5, 8, 128), ("neuronas2", 5, 0, 64), ("log_alpha", 4, -5, -1),
         ("log_lr", 4, -4, -2)]
N_BITS = sum(g[1] for g in GENES)  # 18
TAM_POBLACION = 10
MAX_GENERACIONES = 10
PACIENCIA = 4
MAX_ITER = 200


def mapeo(v, bits, minimo, maximo):
    """Función de mapeo: entero de `bits` bits -> valor real en [minimo, maximo]."""
    return minimo + (maximo - minimo) * v / (2 ** bits - 1)


def decodificar(cromosoma):
    """Decodificación del cromosoma -> hiperparámetros de la MLP (diccionario)."""
    valores, pos = {}, 0
    for nombre, bits, lo, hi in GENES:
        trozo = cromosoma[pos:pos + bits]
        v = int("".join(str(int(b)) for b in trozo), 2)  # bits -> entero (binario natural)
        valores[nombre] = mapeo(v, bits, lo, hi)
        pos += bits
    n1, n2 = int(round(valores["neuronas1"])), int(round(valores["neuronas2"]))
    return {"neuronas1": n1, "neuronas2": n2,
            "capas": (n1,) if n2 == 0 else (n1, n2),
            "alpha": float(10 ** valores["log_alpha"]), "lr": float(10 ** valores["log_lr"]),
            "log_alpha": float(valores["log_alpha"]), "log_lr": float(valores["log_lr"])}


def construir_mlp(hp, max_iter=MAX_ITER):
    return mlp(capas=hp["capas"], alpha=hp["alpha"], lr_init=hp["lr"], max_iter=max_iter)


def submuestra(Xtr, ytr, n_sub, semilla=SEMILLA):
    """Submuestreo estratificado del train sobre el que se evalúa la aptitud."""
    if n_sub >= len(Xtr):
        return Xtr, ytr
    Xs, _, ys, _ = train_test_split(Xtr, ytr, train_size=n_sub, stratify=ytr, random_state=semilla)
    return Xs, ys


def _aptitud_individuo(clave, Xs, ys, cols):
    """Aptitud de un cromosoma: AUC media CV-3 de la MLP decodificada (sin penalización)."""
    warnings.filterwarnings("ignore")  # avisos de convergencia en los procesos hijos
    hp = decodificar(clave)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMILLA)
    pipe = construir_pipeline(construir_mlp(hp), cols)
    return float(cross_val_score(pipe, Xs[cols], ys, cv=cv, scoring="roc_auc", n_jobs=1).mean())


def crear_evaluador(Xs, ys, cols):
    """evaluar_lote que reparte los individuos del lote entre los núcleos disponibles."""
    def evaluar_lote(lote):
        return Parallel(n_jobs=-1)(delayed(_aptitud_individuo)(c, Xs, ys, cols) for c in lote)
    return evaluar_lote


def ga_hiperparametros(Xs, ys, cols, semilla=SEMILLA, max_generaciones=MAX_GENERACIONES,
                       paciencia=PACIENCIA, verbose=True):
    """GA sobre el cromosoma de hiperparámetros (población 10, torneo 2, cruce 0,7, mutación 1/18)."""
    res = motor_ga(N_BITS, crear_evaluador(Xs, ys, cols), semilla=semilla, tam_poblacion=TAM_POBLACION,
                   max_generaciones=max_generaciones, paciencia=paciencia, etiqueta=f"GA-HP s{semilla}",
                   verbose=verbose)
    res["hiperparametros"] = decodificar(res["cromosoma"])
    return res


def busqueda_aleatoria(Xs, ys, cols, n_evals, semilla):
    """Búsqueda aleatoria: n_evals cromosomas únicos al azar (mismo espacio y misma aptitud que el GA)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(1000 + semilla)
    vistos = []
    conjunto = set()
    while len(vistos) < n_evals:
        c = tuple(int(b) for b in rng.integers(0, 2, N_BITS))
        if c not in conjunto:
            conjunto.add(c)
            vistos.append(c)
    aptitudes = crear_evaluador(Xs, ys, cols)(vistos)
    ib = int(np.argmax(aptitudes))
    return {"aptitud": float(aptitudes[ib]), "cromosoma": list(vistos[ib]),
            "hiperparametros": decodificar(vistos[ib]), "orden_evaluaciones": [float(a) for a in aptitudes],
            "tiempo_min": (time.perf_counter() - t0) / 60}


def comparar_ga_rs(Xs, ys, cols, semillas, max_generaciones=MAX_GENERACIONES, paciencia=PACIENCIA):
    """Por cada semilla: un GA y una RS con el MISMO número de evaluaciones únicas."""
    ga_runs, rs_runs = [], []
    for s in semillas:
        g = ga_hiperparametros(Xs, ys, cols, semilla=s, max_generaciones=max_generaciones,
                               paciencia=paciencia)
        r = busqueda_aleatoria(Xs, ys, cols, g["evaluaciones_unicas"], s)
        print(f"  semilla {s}: GA={g['aptitud']:.4f} ({g['evaluaciones_unicas']} evals, "
              f"{g['tiempo_min']:.1f} min)  RS={r['aptitud']:.4f}", flush=True)
        ga_runs.append(g)
        rs_runs.append(r)
    return ga_runs, rs_runs


def mejor_hasta_ahora(orden):
    """Mejor aptitud acumulada tras cada evaluación única."""
    return np.maximum.accumulate(np.asarray(orden, dtype=float))


def figura_ga_vs_rs(ga_runs, rs_runs, ruta):
    """Izquierda: mejor aptitud acumulada vs nº de evaluaciones. Derecha: mejor AUC final por semilla."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    n = min(min(len(g["orden_evaluaciones"]) for g in ga_runs),
            min(len(r["orden_evaluaciones"]) for r in rs_runs))
    x = np.arange(1, n + 1)
    for runs, nombre, color in ((ga_runs, "Algoritmo genético", "#4c72b0"),
                                (rs_runs, "Búsqueda aleatoria", "#dd8452")):
        curvas = np.array([mejor_hasta_ahora(r["orden_evaluaciones"])[:n] for r in runs])
        a1.plot(x, curvas.mean(axis=0), color=color, label=nombre)
        a1.fill_between(x, curvas.min(axis=0), curvas.max(axis=0), color=color, alpha=0.2)
    a1.set_xlabel("Evaluaciones únicas de la aptitud")
    a1.set_ylabel("Mejor AUC CV-3 acumulada")
    a1.set_title("Convergencia (media y rango, 3 semillas)")
    a1.legend(loc="lower right", fontsize=8)
    a1.grid(alpha=0.3)

    ga_best = [g["aptitud"] for g in ga_runs]
    rs_best = [r["aptitud"] for r in rs_runs]
    for i, (vals, color) in enumerate(((ga_best, "#4c72b0"), (rs_best, "#dd8452"))):
        a2.bar(i, np.mean(vals), yerr=np.std(vals), color=color, alpha=0.6, capsize=5)
        a2.scatter(np.full(len(vals), i), vals, color="k", s=14, zorder=3)
    a2.set_xticks([0, 1])
    a2.set_xticklabels(["Algoritmo genético", "Búsqueda aleatoria"])
    lo = min(ga_best + rs_best)
    a2.set_ylim(lo - 0.01, max(ga_best + rs_best) + 0.006)
    a2.set_ylabel("Mejor AUC CV-3 (submuestra)")
    a2.set_title("Mejor aptitud final (media ± sd)")
    a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
