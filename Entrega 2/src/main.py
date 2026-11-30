"""Ejecuta toda la Entrega 2: EDA, modelos, algoritmo genetico y escritura de resultados."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

import eda
import ga
import modelos

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "results"
FIGURAS = RAIZ / "figures"


def coma(x, dec=3):
    """Numero con coma decimal espanola dentro de llaves: 0.772 -> 0{,}772."""
    return f"{x:.{dec}f}".replace(".", "{,}")


def tex_var(nombre):
    return "\\texttt{" + nombre.replace("_", "\\_") + "}"


def figura_roc(yte, probs, ruta):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    etiquetas = {"lr": "Reg. logistica", "mlp": "MLP", "lr_ga": "LR con variables del GA"}
    for clave, prob in probs.items():
        fpr, tpr, _ = roc_curve(yte, prob)
        ax.plot(fpr, tpr, label=etiquetas[clave])
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Azar")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("Curvas ROC en el conjunto de test")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def escribir_tex(r, ruta):
    lr, mlp, d, o, g, e = r["lr"], r["mlp"], r["dummy"], r["lr_orig"], r["ga"], r["equidad_tpr_sexo"]
    vars_tex = ", ".join(tex_var(v) for v in g["variables"])
    macros = {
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
        "GAnVars": str(len(g["variables"])), "GAreduccion": str(round(100 * (23 - len(g["variables"])) / 23)),
        "GAvars": vars_tex, "GAaucCV": coma(g["auc_cv"]), "GAaucTest": coma(g["auc_test"]),
        "GAgens": str(g["generaciones"]), "GAevals": str(g["evaluaciones_unicas"]),
        "GAtiempo": coma(g["tiempo_min"], 1),
        "TPRhombres": coma(e["hombres"]), "TPRmujeres": coma(e["mujeres"]),
    }
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("% Generado automaticamente por src/main.py. No editar a mano.\n")
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def main():
    RESULTADOS.mkdir(exist_ok=True)
    FIGURAS.mkdir(exist_ok=True)
    print("1) EDA")
    anomalos = eda.ejecutar()

    print("2) Modelos")
    Xtr, Xte, ytr, yte = modelos.particion()
    r, probs = modelos.ejecutar_modelos(Xtr, Xte, ytr, yte)
    r.update({"n_train": len(Xtr), "n_test": len(Xte), "tasa_impago": 100 * float(ytr.mean()),
              "tasa_impago_test": 100 * float(yte.mean()), "codigos_anomalos": anomalos})

    print("3) Algoritmo genetico")
    res_ga = ga.algoritmo_genetico(Xtr, ytr)
    ev, prob_ga = ga.evaluar_seleccion(res_ga, Xtr, ytr, Xte, yte, r["lr"]["test_umbral"])
    res_ga.update(auc_cv=ev["auc_cv"], auc_cv_sd=ev["auc_cv_sd"], auc_test=ev["auc_test"])
    r["ga"] = res_ga
    ga.figura_evolucion(res_ga["historia"], FIGURAS / "ga_evolucion.png")

    probs["lr_ga"] = prob_ga
    figura_roc(yte, probs, FIGURAS / "roc_test.png")

    with open(RESULTADOS / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(r, f, indent=2, ensure_ascii=False)
    escribir_tex(r, RESULTADOS / "metricas.tex")
    print("Hecho. Resultados en results/ y figuras en figures/")


if __name__ == "__main__":
    main()
