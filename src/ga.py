"""Algoritmo genético (solo NumPy) con un motor genérico reutilizable.

El motor (`motor_ga`) sigue el esquema visto en clase y no sabe nada del problema: solo trabaja con
cromosomas binarios y con una función que evalúa la aptitud de un lote de cromosomas. Cada problema
aporta su propia decodificación (cromosoma -> solución) y su propia aptitud:

  * Selección de características (GA v1 sobre 23 variables, GA v2 sobre 24 sin atributos protegidos).
  * Hiperparámetros de la MLP (ver ga_hp.py), con función de mapeo de bits a valores reales.

Etapas del algoritmo (terminología de clase):
  1. Codificación del cromosoma: vector binario de longitud n_bits.
  2. Población inicial: individuos aleatorios (cada bit 0/1 con prob. 0,5).
  3. Evaluación de la aptitud de cada individuo (con caché para no repetir evaluaciones).
  4. Selección por torneo (tamaño 2).
  5. Cruce de un punto (prob. 0,7).
  6. Mutación por volteo de bit (prob. 1/n_bits por bit).
  7. Nueva población con elitismo (los 2 mejores pasan sin cambios).
  8. Condiciones de terminación: máximo de generaciones o paciencia sin mejora de la mejor aptitud.
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from datos import DERIVADAS, NOMBRES, SEMILLA
from modelos import construir_pipeline, metricas, regresion_logistica, validacion_cruzada

# Parámetros del GA de selección de características (los mismos en v1 y v2)
TAM_POBLACION = 20
LAMBDA = 0.01
P_CRUCE = 0.7
N_ELITE = 2
MAX_GENERACIONES = 30
PACIENCIA = 8
PROTEGIDAS = ["SEX", "AGE", "MARRIAGE"]  # atributos protegidos (excluidos en el GA v2)


# ----------------------------------------------------------------------------------------------
# Operadores genéticos (genéricos: dependen solo de la longitud del cromosoma)
# ----------------------------------------------------------------------------------------------
def poblacion_inicial(tam, n_bits, rng):
    """Población inicial: matriz tam x n_bits con bits aleatorios."""
    return rng.integers(0, 2, size=(tam, n_bits))


def seleccion_torneo(poblacion, fitness, rng):
    """Selección por torneo: elige 2 individuos al azar y devuelve el de mayor aptitud."""
    i, j = rng.choice(len(poblacion), size=2, replace=False)
    return poblacion[i] if fitness[i] >= fitness[j] else poblacion[j]


def cruce_un_punto(padre1, padre2, rng, p_cruce=P_CRUCE):
    """Cruce de un punto: con prob. p_cruce corta por un punto y combina; si no, copia los padres."""
    if rng.random() < p_cruce:
        punto = rng.integers(1, len(padre1))  # punto de corte entre 1 y n_bits-1
        h1 = np.concatenate([padre1[:punto], padre2[punto:]])
        h2 = np.concatenate([padre2[:punto], padre1[punto:]])
        return h1, h2
    return padre1.copy(), padre2.copy()


def mutacion(cromosoma, rng, p_mut):
    """Mutación por volteo de bit: cada bit se voltea con probabilidad p_mut."""
    voltear = rng.random(len(cromosoma)) < p_mut
    return np.where(voltear, 1 - cromosoma, cromosoma)


def nueva_poblacion(poblacion, fitness, rng, p_cruce, p_mut, n_elite=N_ELITE):
    """Nueva población: elitismo (los mejores pasan tal cual) + hijos por torneo, cruce y mutación."""
    tam = len(poblacion)
    orden = np.argsort(fitness)[::-1]
    nueva = [poblacion[i].copy() for i in orden[:n_elite]]
    while len(nueva) < tam:
        p1 = seleccion_torneo(poblacion, fitness, rng)
        p2 = seleccion_torneo(poblacion, fitness, rng)
        h1, h2 = cruce_un_punto(p1, p2, rng, p_cruce)
        nueva.append(mutacion(h1, rng, p_mut))
        if len(nueva) < tam:
            nueva.append(mutacion(h2, rng, p_mut))
    return np.array(nueva)


def evaluar_poblacion(poblacion, evaluar_lote, cache):
    """Evaluación de la aptitud con caché. Solo se evalúan los cromosomas nuevos (sin repetir).

    `evaluar_lote(lista_de_tuplas)` devuelve una aptitud por cromosoma; puede paralelizar.
    El orden de inserción en `cache` es el orden de las evaluaciones únicas.
    """
    nuevos = []
    for c in poblacion:
        clave = tuple(int(b) for b in c)
        if clave not in cache and clave not in nuevos:
            nuevos.append(clave)
    if nuevos:
        for clave, f in zip(nuevos, evaluar_lote(nuevos)):
            cache[clave] = float(f)
    return np.array([cache[tuple(int(b) for b in c)] for c in poblacion])


# ----------------------------------------------------------------------------------------------
# Motor genérico
# ----------------------------------------------------------------------------------------------
def motor_ga(n_bits, evaluar_lote, semilla=SEMILLA, tam_poblacion=TAM_POBLACION, p_cruce=P_CRUCE,
             p_mut=None, n_elite=N_ELITE, max_generaciones=MAX_GENERACIONES, paciencia=PACIENCIA,
             etiqueta="GA", verbose=True):
    """Ejecuta el GA y devuelve la mejor solución, la historia y las aptitudes evaluadas.

    Condiciones de terminación: max_generaciones o `paciencia` generaciones sin mejorar la mejor aptitud.
    """
    if p_mut is None:
        p_mut = 1 / n_bits
    rng = np.random.default_rng(semilla)
    cache = {}
    t0 = time.perf_counter()
    poblacion = poblacion_inicial(tam_poblacion, n_bits, rng)
    historia = {"mejor": [], "media": [], "n_vars": []}
    mejor_global, mejor_crom, sin_mejora = -np.inf, None, 0

    for gen in range(max_generaciones):
        fitness = evaluar_poblacion(poblacion, evaluar_lote, cache)
        ib = int(np.argmax(fitness))
        historia["mejor"].append(float(fitness[ib]))
        historia["media"].append(float(fitness.mean()))
        historia["n_vars"].append(int(poblacion[ib].sum()))  # nº de bits a 1 del mejor individuo
        if fitness[ib] > mejor_global + 1e-12:
            mejor_global, mejor_crom, sin_mejora = float(fitness[ib]), poblacion[ib].copy(), 0
        else:
            sin_mejora += 1
        if verbose:
            print(f"  {etiqueta} gen {gen + 1:2d}: mejor={fitness[ib]:.4f} media={fitness.mean():.4f} "
                  f"unos={int(poblacion[ib].sum())} evals={len(cache)}", flush=True)
        if sin_mejora >= paciencia:
            break
        if gen < max_generaciones - 1:
            poblacion = nueva_poblacion(poblacion, fitness, rng, p_cruce, p_mut, n_elite)

    return {
        "cromosoma": [int(b) for b in mejor_crom],
        "aptitud": mejor_global,
        "generaciones": len(historia["mejor"]),
        "evaluaciones_unicas": len(cache),
        "tiempo_min": (time.perf_counter() - t0) / 60,
        "historia": historia,
        "orden_evaluaciones": list(cache.values()),  # aptitudes en orden de evaluación única
    }


# ----------------------------------------------------------------------------------------------
# Selección de características (decodificación + aptitud propias de este problema)
# ----------------------------------------------------------------------------------------------
def candidatas_v1():
    """GA v1: las 23 variables originales."""
    return list(NOMBRES)


def candidatas_v2():
    """GA v2: 27 variables (23 + 4 derivadas) sin atributos protegidos -> 24 candidatas."""
    return [c for c in NOMBRES + DERIVADAS if c not in PROTEGIDAS]


def codificar(cromosoma, candidatas):
    """Decodificación: cromosoma binario -> lista de nombres de variables seleccionadas."""
    return [n for n, bit in zip(candidatas, cromosoma) if bit == 1]


def crear_evaluador_seleccion(candidatas, Xtr, ytr):
    """Devuelve evaluar_lote para selección de variables.

    Aptitud = AUC media de CV (3 particiones) de la LR sobre TRAIN - LAMBDA * k / n_candidatas.
    """
    n = len(candidatas)

    def una(clave):
        k = sum(clave)
        if k == 0:  # cromosoma vacío: no hay modelo posible
            return 0.0
        cols = codificar(clave, candidatas)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMILLA)
        auc = cross_val_score(construir_pipeline(regresion_logistica(), cols), Xtr[cols], ytr,
                              cv=cv, scoring="roc_auc", n_jobs=-1).mean()
        return float(auc - LAMBDA * k / n)

    return lambda lote: [una(c) for c in lote]


def ga_seleccion(Xtr, ytr, candidatas, semilla=SEMILLA, etiqueta="GA"):
    """Ejecuta el GA de selección de características sobre la lista de candidatas dada."""
    res = motor_ga(len(candidatas), crear_evaluador_seleccion(candidatas, Xtr, ytr), semilla=semilla,
                   etiqueta=etiqueta)
    res["variables"] = codificar(res["cromosoma"], candidatas)
    res["n_candidatas"] = len(candidatas)
    return res


def algoritmo_genetico(Xtr, ytr):
    """GA v1 (Entrega 2): selección sobre las 23 variables originales."""
    return ga_seleccion(Xtr, ytr, candidatas_v1(), etiqueta="GA v1")


def evaluar_seleccion(res_ga, Xtr, ytr, Xte, yte, umbral):
    """Entrena la LR con las variables del GA en todo el train; AUC CV-5 y AUC en test."""
    cols = res_ga["variables"]
    pipe = construir_pipeline(regresion_logistica(), cols)
    auc_cv = cross_val_score(pipe, Xtr[cols], ytr, cv=validacion_cruzada(), scoring="roc_auc")
    pipe.fit(Xtr[cols], ytr)
    prob = pipe.predict_proba(Xte[cols])[:, 1]
    m = metricas(yte, prob, umbral)
    return {"auc_cv": float(auc_cv.mean()), "auc_cv_sd": float(auc_cv.std()), "auc_test": m["auc"]}, prob


def figura_evolucion(historia, ruta, ylabel="Aptitud (AUC − penalización)",
                     titulo="Evolución del algoritmo genético"):
    gens = np.arange(1, len(historia["mejor"]) + 1)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(gens, historia["mejor"], marker="o", ms=3, label="Mejor aptitud")
    ax.plot(gens, historia["media"], marker="s", ms=3, label="Aptitud media")
    ax.set_xlabel("Generación")
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
