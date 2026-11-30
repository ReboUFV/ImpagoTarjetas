# Prediccion del impago de tarjetas de credito - Entrega 2

Proyecto de Aprendizaje Automatico (Jorge Rebollo y Enrique Cabranes). Dataset UCI
"Default of Credit Card Clients" (30000 clientes, 22,1 % de impagos).

Contenido: analisis exploratorio, tres modelos de referencia (Dummy, regresion logistica, MLP) con
validacion cruzada y ajuste de umbral, y un algoritmo genetico propio (NumPy) para seleccion de
caracteristicas sobre las 23 variables originales. Solo se usa scikit-learn (sin Random Forest,
TensorFlow ni DEAP).

## Estructura

    data/credit_default.csv   dataset (se descarga con ucimlrepo si falta)
    src/datos.py              carga, limpieza e ingenieria de caracteristicas
    src/eda.py                figuras del analisis exploratorio y conteo de codigos anomalos
    src/modelos.py            pipeline, modelos, CV, umbral, evaluacion en test, equidad por sexo
    src/ga.py                 algoritmo genetico (codificar, aptitud, seleccion_torneo, cruce_un_punto,
                              mutacion, nueva_poblacion)
    src/main.py               ejecuta todo y escribe results/ y figures/
    figures/                  PNG (dpi 150)
    results/resumen.json      todas las metricas
    results/metricas.tex      macros LaTeX para el informe
    results/codigos_anomalos.json

## Reproduccion

    python -m venv .venv
    .venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
    pip install -r requirements.txt
    python src/main.py

Semilla 42 en todo. Tarda unos 2 minutos.

## Metodologia

- Particion estratificada 80/20 (24000 / 6000); el test no se usa para ajustar nada.
- Pipeline: one-hot para SEX, EDUCATION y MARRIAGE; StandardScaler para el resto.
- Regresion logistica (class_weight='balanced') y MLP (32,16). El MLP no admite class_weight, asi
  que el desbalanceo se compensa con el umbral.
- Umbral: maximiza F1 sobre predicciones out-of-fold (CV 5-fold) del train.
- GA: cromosoma de 23 bits, poblacion 20, aptitud = AUC (CV 3-fold, LR, solo train) - 0,01*k/23,
  torneo de 2, cruce de un punto (0,7), mutacion 1/23 por bit, elitismo 2, maximo 30 generaciones
  o 8 sin mejora.

## Resultados principales (test, 6000 clientes)

| Modelo | AUC CV (5-fold) | AUC test | F1 | Recall | Precision | Umbral |
|---|---|---|---|---|---|---|
| Dummy | 0,500 | - | - | - | - | - |
| LR (27 vars) | 0,764 +- 0,007 | 0,753 | 0,515 | 0,560 | 0,478 | 0,581 |
| MLP (27 vars) | 0,777 +- 0,006 | 0,752 | 0,507 | 0,580 | 0,450 | 0,270 |
| LR (23 originales) | 0,728 | 0,710 | - | - | - | - |
| LR + GA (7 vars) | 0,727 | 0,703 | - | - | - | - |

El GA elige 7 de 23 variables (reduccion del 70 %): LIMIT_BAL, SEX, EDUCATION, AGE, PAY_0, PAY_3,
PAY_AMT1 (21 generaciones, 284 evaluaciones unicas, 1,3 min). TPR por sexo (LR): hombres 0,567,
mujeres 0,555.
