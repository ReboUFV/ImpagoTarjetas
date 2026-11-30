"""Modelos (Dummy, regresion logistica, MLP): validacion cruzada, umbral y evaluacion en test."""
import time

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from datos import CATEGORICAS, DERIVADAS, NOMBRES, SEMILLA, cargar


def particion():
    """Particion estratificada 80/20. El test NO se usa para ajustar nada."""
    X, y = cargar()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMILLA)


def construir_pipeline(modelo, columnas):
    """One-hot para las categoricas elegidas y StandardScaler para el resto."""
    cat = [c for c in columnas if c in CATEGORICAS]
    num = [c for c in columnas if c not in CATEGORICAS]
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat), ("num", StandardScaler(), num)]
    )
    return Pipeline([("pre", pre), ("modelo", modelo)])


def regresion_logistica():
    return LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)


def mlp():
    # MLPClassifier no admite class_weight: el desbalanceo se compensa ajustando el umbral.
    return MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True,
                         random_state=SEMILLA, max_iter=300)


def validacion_cruzada():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)


def mejor_umbral(y, prob):
    """Umbral que maximiza F1 de la clase impago."""
    prec, rec, umbrales = precision_recall_curve(y, prob)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(umbrales[np.argmax(f1)])


def metricas(y, prob, umbral):
    pred = (prob >= umbral).astype(int)
    return {
        "auc": float(roc_auc_score(y, prob)),
        "f1": float(f1_score(y, pred)),
        "recall": float(recall_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "umbral": float(umbral),
    }


def evaluar(nombre, modelo, columnas, Xtr, ytr, Xte, yte, umbral_fijo=None):
    """CV 5-fold en train, umbral por OOF y evaluacion en test. Devuelve (dict, prob_test)."""
    pipe = construir_pipeline(modelo, columnas)
    cv = validacion_cruzada()
    t0 = time.perf_counter()
    res = cross_validate(pipe, Xtr[columnas], ytr, cv=cv, scoring="roc_auc", n_jobs=1)
    tiempo = time.perf_counter() - t0
    out = {"auc_cv": float(res["test_score"].mean()), "auc_cv_sd": float(res["test_score"].std()),
           "tiempo_cv_s": tiempo}
    if umbral_fijo is None:
        oof = cross_val_predict(pipe, Xtr[columnas], ytr, cv=cv, method="predict_proba")[:, 1]
        umbral = mejor_umbral(ytr, oof)
    else:
        umbral = umbral_fijo
    pipe.fit(Xtr[columnas], ytr)
    prob = pipe.predict_proba(Xte[columnas])[:, 1]
    out.update({"test_" + k: v for k, v in metricas(yte, prob, umbral).items()})
    return out, prob


def ejecutar_modelos(Xtr, Xte, ytr, yte):
    """Entrena y evalua Dummy, LR (27 vars), MLP (27 vars) y LR (23 originales)."""
    todas = NOMBRES + DERIVADAS
    resultados, probs = {}, {}

    # Dummy: solo AUC de CV (siempre 0,5)
    dummy = construir_pipeline(DummyClassifier(strategy="prior"), todas)
    r = cross_validate(dummy, Xtr[todas], ytr, cv=validacion_cruzada(), scoring="roc_auc")
    resultados["dummy"] = {"auc_cv": float(r["test_score"].mean()), "auc_cv_sd": float(r["test_score"].std())}

    resultados["lr"], probs["lr"] = evaluar("lr", regresion_logistica(), todas, Xtr, ytr, Xte, yte)
    resultados["mlp"], probs["mlp"] = evaluar("mlp", mlp(), todas, Xtr, ytr, Xte, yte)
    resultados["lr_orig"], _ = evaluar("lr_orig", regresion_logistica(), NOMBRES, Xtr, ytr, Xte, yte)

    # Equidad preliminar: TPR por sexo en test para LR (con su umbral)
    pred = probs["lr"] >= resultados["lr"]["test_umbral"]
    sexo = Xte["SEX"].to_numpy()
    yv = yte.to_numpy()
    tpr = {}
    for cod, etiqueta in ((1, "hombres"), (2, "mujeres")):
        m = (sexo == cod) & (yv == 1)
        tpr[etiqueta] = float(pred[m].mean())
        tpr["n_impago_" + etiqueta] = int(m.sum())
    resultados["equidad_tpr_sexo"] = tpr
    return resultados, probs
