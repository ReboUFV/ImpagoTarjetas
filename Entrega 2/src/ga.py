"""Algoritmo genetico (solo NumPy) para seleccion de caracteristicas sobre las 23 variables originales.

Esquema:
  - Cromosoma: vector binario de 23 bits (1 = variable incluida).
  - Aptitud: AUC media de CV (3 particiones) de la regresion logistica sobre TRAIN - LAMBDA * k / 23.
  - Seleccion por torneo (2), cruce de un punto (p=0,7), mutacion por volteo de bit (p=1/23),
    elitismo (2 mejores).
  - Fin: 30 generaciones como maximo o 8 sin mejora de la mejor aptitud.
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from datos import NOMBRES, SEMILLA
from modelos import construir_pipeline, metricas, regresion_logistica

N_VARS = len(NOMBRES)  # 23
TAM_POBLACION = 20
LAMBDA = 0.01
P_CRUCE = 0.7
P_MUTACION = 1 / N_VARS
N_ELITE = 2
MAX_GENERACIONES = 30
PACIENCIA = 8


def codificar(cromosoma):
    """Cromosoma binario -> lista de nombres de variables seleccionadas."""
    return [n for n, bit in zip(NOMBRES, cromosoma) if bit == 1]


def aptitud(cromosoma, Xtr, ytr, cache):
    """AUC media de CV (3 folds) de LR con las variables del cromosoma - penalizacion por tamano."""
    clave = tuple(int(b) for b in cromosoma)
    if clave in cache:
        return cache[clave]
    k = sum(clave)
    if k == 0:  # cromosoma vacio: no hay modelo posible
        cache[clave] = 0.0
        return 0.0
    cols = codificar(clave)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMILLA)
    auc = cross_val_score(construir_pipeline(regresion_logistica(), cols), Xtr[cols], ytr,
                          cv=cv, scoring="roc_auc", n_jobs=-1).mean()
    cache[clave] = float(auc - LAMBDA * k / N_VARS)
    return cache[clave]


def seleccion_torneo(poblacion, fitness, rng):
    """Elige 2 individuos al azar y devuelve el de mayor aptitud."""
    i, j = rng.choice(len(poblacion), size=2, replace=False)
    return poblacion[i] if fitness[i] >= fitness[j] else poblacion[j]


def cruce_un_punto(padre1, padre2, rng):
    """Con prob. P_CRUCE corta por un punto y combina; si no, copia los padres."""
    if rng.random() < P_CRUCE:
        punto = rng.integers(1, N_VARS)  # punto de corte entre 1 y 22
        h1 = np.concatenate([padre1[:punto], padre2[punto:]])
        h2 = np.concatenate([padre2[:punto], padre1[punto:]])
        return h1, h2
    return padre1.copy(), padre2.copy()


def mutacion(cromosoma, rng):
    """Voltea cada bit con probabilidad P_MUTACION."""
    voltear = rng.random(N_VARS) < P_MUTACION
    return np.where(voltear, 1 - cromosoma, cromosoma)


def nueva_poblacion(poblacion, fitness, rng):
    """Elitismo (2 mejores pasan tal cual) + hijos por torneo, cruce y mutacion."""
    orden = np.argsort(fitness)[::-1]
    nueva = [poblacion[i].copy() for i in orden[:N_ELITE]]
    while len(nueva) < TAM_POBLACION:
        p1 = seleccion_torneo(poblacion, fitness, rng)
        p2 = seleccion_torneo(poblacion, fitness, rng)
        h1, h2 = cruce_un_punto(p1, p2, rng)
        nueva.append(mutacion(h1, rng))
        if len(nueva) < TAM_POBLACION:
            nueva.append(mutacion(h2, rng))
    return np.array(nueva)


def algoritmo_genetico(Xtr, ytr):
    rng = np.random.default_rng(SEMILLA)
    cache = {}
    t0 = time.perf_counter()
    poblacion = rng.integers(0, 2, size=(TAM_POBLACION, N_VARS))
    historia = {"mejor": [], "media": [], "n_vars": []}
    mejor_global, mejor_crom, sin_mejora = -np.inf, None, 0

    for gen in range(MAX_GENERACIONES):
        fitness = np.array([aptitud(c, Xtr, ytr, cache) for c in poblacion])
        ib = int(np.argmax(fitness))
        historia["mejor"].append(float(fitness[ib]))
        historia["media"].append(float(fitness.mean()))
        historia["n_vars"].append(int(poblacion[ib].sum()))
        if fitness[ib] > mejor_global + 1e-12:
            mejor_global, mejor_crom, sin_mejora = float(fitness[ib]), poblacion[ib].copy(), 0
        else:
            sin_mejora += 1
        print(f"  GA gen {gen + 1:2d}: mejor={fitness[ib]:.4f} media={fitness.mean():.4f} "
              f"vars={int(poblacion[ib].sum())} evals={len(cache)}", flush=True)
        if sin_mejora >= PACIENCIA:
            break
        if gen < MAX_GENERACIONES - 1:
            poblacion = nueva_poblacion(poblacion, fitness, rng)

    return {
        "cromosoma": [int(b) for b in mejor_crom],
        "variables": codificar(mejor_crom),
        "aptitud": mejor_global,
        "generaciones": len(historia["mejor"]),
        "evaluaciones_unicas": len(cache),
        "tiempo_min": (time.perf_counter() - t0) / 60,
        "historia": historia,
    }


def figura_evolucion(historia, ruta):
    gens = np.arange(1, len(historia["mejor"]) + 1)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(gens, historia["mejor"], marker="o", ms=3, label="Mejor aptitud")
    ax.plot(gens, historia["media"], marker="s", ms=3, label="Aptitud media")
    ax.set_xlabel("Generacion")
    ax.set_ylabel("Aptitud (AUC - penalizacion)")
    ax.set_title("Evolucion del algoritmo genetico")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def evaluar_seleccion(res_ga, Xtr, ytr, Xte, yte, umbral_lr):
    """Entrena LR con las variables del GA en todo el train y evalua AUC en test (y CV 5-fold)."""
    from sklearn.model_selection import cross_val_score as cvs
    from modelos import validacion_cruzada

    cols = res_ga["variables"]
    pipe = construir_pipeline(regresion_logistica(), cols)
    auc_cv = cvs(pipe, Xtr[cols], ytr, cv=validacion_cruzada(), scoring="roc_auc")
    pipe.fit(Xtr[cols], ytr)
    prob = pipe.predict_proba(Xte[cols])[:, 1]
    m = metricas(yte, prob, umbral_lr)
    return {"auc_cv": float(auc_cv.mean()), "auc_cv_sd": float(auc_cv.std()), "auc_test": m["auc"]}, prob
