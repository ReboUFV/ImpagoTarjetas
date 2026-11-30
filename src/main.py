"""Ejecuta toda la Entrega 3: EDA, modelos, GA de selección (v1 y v2), GA de hiperparámetros de la MLP,
curvas de aprendizaje, robustez, equidad y escritura de resultados (resumen.json y metricas.tex).

Uso:  python src/main.py [--rapido]
  --rapido: versión reducida (submuestra y generaciones del GA de hiperparámetros, menos remuestreos)
            para comprobar que el código funciona; NO es la ejecución de los resultados finales.
"""
import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

import eda
import equidad
import ga
import ga_hp
import modelos
import robustez
from datos import DERIVADAS, NOMBRES

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "results"
FIGURAS = RAIZ / "figures"
SEMILLAS_HP = (42, 43, 44)


def coma(x, dec=3):
    """Número con coma decimal española dentro de llaves: 0.772 -> 0{,}772."""
    return f"{x:.{dec}f}".replace(".", "{,}")


def tex_var(nombre):
    return "\\texttt{" + nombre.replace("_", "\\_") + "}"


def lista_tex(variables):
    return ", ".join(tex_var(v) for v in variables)


def potencia_tex(x):
    """3.2e-4 -> 3{,}2$\\cdot10^{-4}$ (el exponente va en modo matemático, el resto en texto)."""
    e = int(math.floor(math.log10(x)))
    m = round(x / 10 ** e, 1)
    if m >= 10:
        m, e = 1.0, e + 1
    return f"{coma(m, 1)}$\\cdot10^{{{e}}}$"


def figura_roc(yte, probs, auc, ruta):
    fig, ax = plt.subplots(figsize=(4.8, 4.3))
    etiquetas = {"lr": "Regresión logística (27 vars)", "mlp_ga": "MLP final (hiperparámetros del GA)",
                 "lr_ga2": "LR con variables del GA v2"}
    for clave, prob in probs.items():
        fpr, tpr, _ = roc_curve(yte, prob)
        a = f"{auc[clave]:.3f}".replace(".", ",")  # coma decimal solo en el número
        ax.plot(fpr, tpr, label=f"{etiquetas[clave]} (AUC = {a})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Azar")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("Curvas ROC en el conjunto de test")
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def escribir_tex(r, ruta):
    lr, mlp, d, o = r["lr"], r["mlp"], r["dummy"], r["lr_orig"]
    g, g2, hp, mg = r["ga"], r["ga2"], r["ga_hp"], r["mlp_ga"]
    bs, sm, km = r["bootstrap"], r["semillas"], r["kmeans"]
    e, es = r["equidad"]["lr"], r["equidad"]["lr_sinprot"]
    sp = r["lr_sinprot"]
    h = hp["hiperparametros"]
    tasas_km = ", ".join(f"{coma(100 * t, 1)}\\,\\%" for t in km["tasas_cluster"])
    macros = {
        # Base
        "NTrain": str(r["n_train"]), "NTest": str(r["n_test"]), "TasaImpago": coma(r["tasa_impago"], 1),
        "AUCcvDummy": coma(d["auc_cv"]), "AUCcvLR": coma(lr["auc_cv"]), "AUCcvLRsd": coma(lr["auc_cv_sd"]),
        "AUCcvMLP": coma(mlp["auc_cv"]), "AUCcvMLPsd": coma(mlp["auc_cv_sd"]),
        "AUCtestLR": coma(lr["test_auc"]), "AUCtestMLP": coma(mlp["test_auc"]),
        "FtestLR": coma(lr["test_f1"]), "FtestMLP": coma(mlp["test_f1"]),
        "RecalltestLR": coma(lr["test_recall"]), "RecalltestMLP": coma(mlp["test_recall"]),
        "PrectestLR": coma(lr["test_precision"]), "PrectestMLP": coma(mlp["test_precision"]),
        "UmbralLR": coma(lr["test_umbral"]), "UmbralMLP": coma(mlp["test_umbral"]),
        "TiempoLR": coma(lr["tiempo_cv_s"], 1), "TiempoMLP": coma(mlp["tiempo_cv_s"], 1),
        "AUCcvLRorig": coma(o["auc_cv"]), "AUCtestLRorig": coma(o["test_auc"]),
        "GAnVars": str(len(g["variables"])),
        "GAreduccion": str(round(100 * (23 - len(g["variables"])) / 23)),
        "GAvars": lista_tex(g["variables"]), "GAaucCV": coma(g["auc_cv"]), "GAaucTest": coma(g["auc_test"]),
        "GAgens": str(g["generaciones"]), "GAevals": str(g["evaluaciones_unicas"]),
        "GAtiempo": coma(g["tiempo_min"], 1),
        # GA v2
        "GAdosNVars": str(len(g2["variables"])),
        "GAdosReduccion": str(round(100 * (24 - len(g2["variables"])) / 24)),
        "GAdosVars": lista_tex(g2["variables"]), "GAdosAUCcv": coma(g2["auc_cv"]),
        "GAdosAUCtest": coma(g2["auc_test"]), "GAdosGens": str(g2["generaciones"]),
        "GAdosEvals": str(g2["evaluaciones_unicas"]),
        "AUCcvLRsinprot": coma(sp["auc_cv"]), "AUCtestLRsinprot": coma(sp["test_auc"]),
        # GA de hiperparámetros
        "HPneuronasUno": str(h["neuronas1"]), "HPneuronasDos": str(h["neuronas2"]),
        "HPalpha": potencia_tex(h["alpha"]), "HPlr": potencia_tex(h["lr"]),
        "HPaucCV": coma(hp["aptitud"]), "HPevals": str(hp["evaluaciones_unicas"]),
        "HPgens": str(hp["generaciones"]), "HPtiempo": coma(hp["tiempo_min"], 1),
        "HPbits": str(ga_hp.N_BITS),
        "GAhpMedia": coma(r["ga_vs_rs"]["ga_media"]), "GAhpSd": coma(r["ga_vs_rs"]["ga_sd"]),
        "RSMedia": coma(r["ga_vs_rs"]["rs_media"]), "RSSd": coma(r["ga_vs_rs"]["rs_sd"]),
        # MLP final con hiperparámetros del GA
        "AUCcvMLPga": coma(mg["auc_cv"]), "AUCtestMLPga": coma(mg["test_auc"]),
        "FtestMLPga": coma(mg["test_f1"]), "RecalltestMLPga": coma(mg["test_recall"]),
        "PrectestMLPga": coma(mg["test_precision"]), "UmbralMLPga": coma(mg["test_umbral"]),
        # Bootstrap
        "ICLRinf": coma(bs["lr_ic"][0]), "ICLRsup": coma(bs["lr_ic"][1]),
        "ICMLPinf": coma(bs["mlp_ic"][0]), "ICMLPsup": coma(bs["mlp_ic"][1]),
        "DifInf": coma(bs["dif_ic"][0]), "DifSup": coma(bs["dif_ic"][1]), "DifMedia": coma(bs["dif_media"]),
        # Semillas
        "SemLRmedia": coma(sm["lr_media"]), "SemLRsd": coma(sm["lr_sd"]),
        "SemMLPmedia": coma(sm["mlp_media"]), "SemMLPsd": coma(sm["mlp_sd"]),
        # Equidad (LR todas)
        "TPRhombres": coma(e["hombres"]["tpr"]), "TPRmujeres": coma(e["mujeres"]["tpr"]),
        "TPPhombres": coma(e["hombres"]["tpp"]), "TPPmujeres": coma(e["mujeres"]["tpp"]),
        "TPRjoven": coma(e["joven"]["tpr"]), "TPRmedio": coma(e["medio"]["tpr"]),
        "TPRmayor": coma(e["mayor"]["tpr"]),
        # Equidad (LR sin protegidos)
        "TPRhombresSP": coma(es["hombres"]["tpr"]), "TPRmujeresSP": coma(es["mujeres"]["tpr"]),
        "TPRjovenSP": coma(es["joven"]["tpr"]), "TPRmedioSP": coma(es["medio"]["tpr"]),
        "TPRmayorSP": coma(es["mayor"]["tpr"]),
        # K-means
        "KmeansK": str(km["k"]), "KmeansSil": coma(km["silueta_k"]), "KmeansTasas": tasas_km,
        # Tiempo total
        "TiempoTotal": coma(r["tiempo_total_min"], 1),
    }
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("% Generado automáticamente por src/main.py. No editar a mano.\n")
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return macros


def main(rapido=False):
    t_total = time.perf_counter()
    warnings.filterwarnings("ignore")
    RESULTADOS.mkdir(exist_ok=True)
    FIGURAS.mkdir(exist_ok=True)
    n_sub, max_gen_hp, pac_hp, n_boot = (3000, 3, 2, 200) if rapido else (8000, ga_hp.MAX_GENERACIONES,
                                                                          ga_hp.PACIENCIA, 1000)
    tiempos = {}

    def marca(nombre, t0):
        tiempos[nombre] = (time.perf_counter() - t0) / 60
        print(f"   [{nombre}: {tiempos[nombre]:.1f} min]", flush=True)

    print("1) EDA (incluye PCA y k-means)")
    t0 = time.perf_counter()
    anomalos, nosup = eda.ejecutar()
    marca("eda", t0)

    print("2) Modelos de referencia")
    t0 = time.perf_counter()
    Xtr, Xte, ytr, yte = modelos.particion()
    r, probs = modelos.ejecutar_modelos(Xtr, Xte, ytr, yte)
    todas = NOMBRES + DERIVADAS
    sin_prot = ga.candidatas_v2()  # 24 variables sin SEX, AGE, MARRIAGE
    r["lr_sinprot"], probs["lr_sinprot"] = modelos.evaluar("lr_sinprot", modelos.regresion_logistica(),
                                                           sin_prot, Xtr, ytr, Xte, yte)
    r.update({"n_train": len(Xtr), "n_test": len(Xte), "tasa_impago": 100 * float(ytr.mean()),
              "tasa_impago_test": 100 * float(yte.mean()), "codigos_anomalos": anomalos,
              "kmeans": nosup})
    marca("modelos", t0)

    print("3) GA v1: selección sobre las 23 variables originales")
    t0 = time.perf_counter()
    res_ga = ga.algoritmo_genetico(Xtr, ytr)
    ev, _ = ga.evaluar_seleccion(res_ga, Xtr, ytr, Xte, yte, r["lr"]["test_umbral"])
    res_ga.update(auc_cv=ev["auc_cv"], auc_cv_sd=ev["auc_cv_sd"], auc_test=ev["auc_test"])
    r["ga"] = res_ga
    ga.figura_evolucion(res_ga["historia"], FIGURAS / "ga_evolucion.png",
                        titulo="Evolución del GA de selección (23 variables)")
    marca("ga_v1", t0)

    print("4) GA v2: selección sobre 24 variables sin atributos protegidos")
    t0 = time.perf_counter()
    res_ga2 = ga.ga_seleccion(Xtr, ytr, sin_prot, etiqueta="GA v2")
    ev2, prob_ga2 = ga.evaluar_seleccion(res_ga2, Xtr, ytr, Xte, yte, r["lr"]["test_umbral"])
    res_ga2.update(auc_cv=ev2["auc_cv"], auc_cv_sd=ev2["auc_cv_sd"], auc_test=ev2["auc_test"])
    r["ga2"] = res_ga2
    ga.figura_evolucion(res_ga2["historia"], FIGURAS / "ga2_evolucion.png",
                        titulo="Evolución del GA de selección (24 variables sin protegidas)")
    probs["lr_ga2"] = prob_ga2
    marca("ga_v2", t0)

    # Decisión del conjunto de variables para el GA de hiperparámetros: se usan las del GA v2 solo si su
    # AUC CV-5 (LR) supera a la de la LR con las 27 variables; si no, las 27.
    if res_ga2["auc_cv"] > r["lr"]["auc_cv"]:
        cols_hp, motivo = res_ga2["variables"], "variables del GA v2 (mejoran la AUC CV-5 de la LR)"
    else:
        cols_hp, motivo = todas, ("27 variables (el GA v2 no mejora la AUC CV-5 de la LR con 27: "
                                  f"{res_ga2['auc_cv']:.3f} frente a {r['lr']['auc_cv']:.3f})")
    print(f"   Variables para la MLP-GA: {motivo}")

    print(f"5) GA de hiperparámetros de la MLP (submuestra {n_sub}) vs búsqueda aleatoria")
    t0 = time.perf_counter()
    Xs, ys = ga_hp.submuestra(Xtr, ytr, n_sub)
    ga_runs, rs_runs = ga_hp.comparar_ga_rs(Xs, ys, cols_hp, SEMILLAS_HP, max_gen_hp, pac_hp)
    ga_best = np.array([g["aptitud"] for g in ga_runs])
    rs_best = np.array([x["aptitud"] for x in rs_runs])
    res_hp = ga_runs[0]  # semilla 42
    res_hp["variables"] = cols_hp
    res_hp["motivo_variables"] = motivo
    res_hp["n_submuestra"] = len(Xs)
    r["ga_hp"] = res_hp
    r["ga_vs_rs"] = {
        "semillas": list(SEMILLAS_HP), "ga": ga_best.tolist(), "rs": rs_best.tolist(),
        "ga_media": float(ga_best.mean()), "ga_sd": float(ga_best.std(ddof=1)),
        "rs_media": float(rs_best.mean()), "rs_sd": float(rs_best.std(ddof=1)),
        "evals_por_semilla": [g["evaluaciones_unicas"] for g in ga_runs],
        "hp_ga": [g["hiperparametros"] for g in ga_runs], "hp_rs": [x["hiperparametros"] for x in rs_runs],
        "tiempo_ga_min": [g["tiempo_min"] for g in ga_runs], "tiempo_rs_min": [x["tiempo_min"] for x in rs_runs],
    }
    ga.figura_evolucion(res_hp["historia"], FIGURAS / "ga_hp_evolucion.png",
                        ylabel="Aptitud (AUC CV-3 en la submuestra)",
                        titulo="Evolución del GA de hiperparámetros de la MLP")
    ga_hp.figura_ga_vs_rs(ga_runs, rs_runs, FIGURAS / "ga_vs_rs.png")
    marca("ga_hp", t0)

    print("6) MLP final con los hiperparámetros del GA (todo el train)")
    t0 = time.perf_counter()
    hp = res_hp["hiperparametros"]
    r["mlp_ga"], probs["mlp_ga"] = modelos.evaluar("mlp_ga", ga_hp.construir_mlp(hp), cols_hp,
                                                   Xtr, ytr, Xte, yte)
    marca("mlp_final", t0)

    print("7) Curvas de aprendizaje")
    t0 = time.perf_counter()
    r["curvas_aprendizaje"] = robustez.curvas_aprendizaje(Xtr, ytr, todas, FIGURAS / "curvas_aprendizaje.png")
    marca("curvas", t0)

    print("8) Robustez: bootstrap y repetición de la partición")
    t0 = time.perf_counter()
    r["bootstrap"] = robustez.bootstrap_test(yte, probs["lr"], probs["mlp_ga"], n_boot=n_boot)
    r["bootstrap_mlp_entrega2"] = robustez.bootstrap_test(yte, probs["lr"], probs["mlp"], n_boot=n_boot)
    Xc, yc = modelos.cargar()
    r["semillas"] = robustez.repetir_particiones(Xc, yc, todas)
    marca("robustez", t0)

    print("9) Equidad")
    eq_lr = equidad.tasas_grupos(Xte, yte, probs["lr"], r["lr"]["test_umbral"])
    eq_sp = equidad.tasas_grupos(Xte, yte, probs["lr_sinprot"], r["lr_sinprot"]["test_umbral"])
    r["equidad"] = {"lr": eq_lr, "lr_sinprot": eq_sp}
    equidad.figura_equidad(eq_lr, eq_sp, FIGURAS / "equidad.png")

    print("10) Curvas ROC y resultados")
    auc = {"lr": r["lr"]["test_auc"], "mlp_ga": r["mlp_ga"]["test_auc"], "lr_ga2": res_ga2["auc_test"]}
    figura_roc(yte, {k: probs[k] for k in ("lr", "mlp_ga", "lr_ga2")}, auc, FIGURAS / "roc_test.png")

    r["tiempos_min"] = tiempos
    r["tiempo_total_min"] = (time.perf_counter() - t_total) / 60
    r["modo_rapido"] = bool(rapido)
    with open(RESULTADOS / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(r, f, indent=2, ensure_ascii=False)
    escribir_tex(r, RESULTADOS / "metricas.tex")
    print(f"Hecho en {r['tiempo_total_min']:.1f} min. Resultados en results/ y figuras en figures/")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="versión reducida para probar el código")
    main(ap.parse_args().rapido)
