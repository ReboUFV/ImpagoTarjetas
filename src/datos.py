"""Carga y preprocesado del dataset Default of Credit Card Clients (UCI, id 350)."""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RUTA_CSV = RAIZ / "data" / "credit_default.csv"
SEMILLA = 42

# Nombres originales (X1..X23) -> nombres descriptivos de la ficha de UCI
NOMBRES = (
    ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)
OBJETIVO = "DEFAULT"
CATEGORICAS = ["SEX", "EDUCATION", "MARRIAGE"]


def descargar():
    """Descarga el dataset con ucimlrepo y lo guarda en data/ (solo la primera vez)."""
    if RUTA_CSV.exists():
        return
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=350)
    X = ds.data.features.copy()
    y = ds.data.targets.copy()
    X.columns = NOMBRES
    df = X.assign(**{OBJETIVO: y.iloc[:, 0].to_numpy()})
    RUTA_CSV.parent.mkdir(exist_ok=True)
    df.to_csv(RUTA_CSV, index=False)


def cargar_crudo():
    descargar()
    return pd.read_csv(RUTA_CSV)


def limpiar(df):
    """Agrupa los codigos no documentados en la categoria 'otros'."""
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def ingenieria(df):
    """Variables derivadas del historial de pagos (ingenieria de caracteristicas)."""
    df = df.copy()
    pay = df[["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]]
    bill = df[[f"BILL_AMT{i}" for i in range(1, 7)]]
    pagos = df[[f"PAY_AMT{i}" for i in range(1, 7)]]
    df["N_MESES_RETRASO"] = (pay > 0).sum(axis=1)
    df["MAX_RETRASO"] = pay.max(axis=1).clip(lower=0)
    df["UTILIZACION"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
    # Fraccion de la factura total que se ha pagado (acotada a [0, 1])
    total_bill = bill.clip(lower=0).sum(axis=1)
    df["RATIO_PAGO"] = np.where(total_bill > 0, pagos.sum(axis=1) / total_bill.replace(0, 1), 1.0)
    df["RATIO_PAGO"] = df["RATIO_PAGO"].clip(0, 1)
    return df


DERIVADAS = ["N_MESES_RETRASO", "MAX_RETRASO", "UTILIZACION", "RATIO_PAGO"]


def cargar():
    """Devuelve X (originales + derivadas) e y ya limpios."""
    df = ingenieria(limpiar(cargar_crudo()))
    return df.drop(columns=OBJETIVO), df[OBJETIVO]
