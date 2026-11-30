# Predicción del impago de tarjetas de crédito (Entrega 3, proyecto final)

Proyecto de Aprendizaje Automático de Jorge Rebollo y Enrique Cabranes. Dataset UCI
"Default of Credit Card Clients" (30 000 clientes, 22,1 % de impagos).

Esta entrega completa el proyecto con: un algoritmo genético (GA) de selección de variables sin
atributos protegidos, un GA para optimizar los hiperparámetros de la MLP (comparado con búsqueda
aleatoria), curvas de aprendizaje, intervalos bootstrap y repetición de la partición, análisis de equidad
completo y análisis no supervisado (PCA y k-means). Solo se usa scikit-learn y un algoritmo genético
propio en NumPy (sin Random Forest, TensorFlow ni DEAP).

## Estructura

    Entrega 1/                entrega anterior (historial, no se modifica)
    Entrega 2/                entrega anterior (historial, no se modifica)
    data/credit_default.csv   dataset (se descarga con ucimlrepo si falta)
    src/                      código de la Entrega 3 (ver módulos abajo)
    figures/                  figuras PNG (dpi 150)
    results/resumen.json      todas las métricas
    results/metricas.tex      macros LaTeX (\newcommand) para el informe, con coma decimal
    results/codigos_anomalos.json
    informe/                  artículo final en LaTeX (articulo.tex, referencias.bib, articulo.pdf)
    requirements.txt

Repositorio: https://github.com/ReboUFV/ImpagoTarjetas

## Reproducción

    python -m venv .venv
    .venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
    pip install -r requirements.txt
    python src/main.py

Probado con Python 3.13 en Windows. Semillas fijadas: 42 para la partición, la validación cruzada y los
GA; 43 y 44 además en la comparación GA frente a búsqueda aleatoria; 0 a 4 en la repetición de la
partición. Con 12 núcleos tarda entre 6 y 9 minutos
(medido en dos ejecuciones completas: 5,8 y 9,2 min; los resultados fueron idénticos y solo cambian los
tiempos); con menos núcleos el GA de hiperparámetros tardará más, porque evalúa en paralelo
a los individuos de cada generación. `python src/main.py --rapido` ejecuta una versión reducida (~4 min)
solo para probar el código; **sobrescribe** results/ y figures/ con valores no finales.

## Metodología

- Partición estratificada 80/20 (24 000 / 6 000), semilla 42; el test no se usa para ajustar nada.
- Pipeline: one-hot para SEX, EDUCATION y MARRIAGE; StandardScaler para el resto. 27 variables = 23
  originales + 4 derivadas (N_MESES_RETRASO, MAX_RETRASO, UTILIZACION, RATIO_PAGO).
- Regresión logística (class_weight='balanced') y MLP (32, 16) de la Entrega 2. El MLP no admite
  class_weight, así que el desbalanceo se compensa con el umbral.
- Umbral: maximiza F1 sobre predicciones out-of-fold (CV-5) del train.
- GA de selección (v1 y v2): población 20, torneo 2, cruce de un punto 0,7, mutación 1/n_bits, elitismo 2,
  máximo 30 generaciones o 8 sin mejora; aptitud = AUC CV-3 de la LR en train − 0,01·k/n_bits.
  v1: 23 variables originales. v2: 24 candidatas (27 menos SEX, AGE y MARRIAGE).
- GA de hiperparámetros: ver más abajo.
- Robustez: IC 95 % bootstrap (1000 remuestreos del test, semilla 42) y repetición de la partición con
  semillas 0 a 4.

## Resultados principales (test, 6 000 clientes)

| Modelo | AUC CV (5-fold) | AUC test | F1 | Recall | Precisión | Umbral |
|---|---|---|---|---|---|---|
| Dummy | 0,500 | - | - | - | - | - |
| LR (27 vars) | 0,764 ± 0,007 | 0,753 | 0,515 | 0,560 | 0,478 | 0,581 |
| MLP (32,16), 27 vars (Entrega 2) | 0,777 ± 0,006 | 0,752 | 0,507 | 0,580 | 0,450 | 0,270 |
| LR (23 originales) | 0,728 | 0,710 | - | - | - | - |
| LR + GA v1 (7 de 23 vars, incluye SEX) | 0,727 | 0,703 | - | - | - | - |
| LR sin protegidos (24 vars) | 0,763 | 0,752 | 0,516 | 0,562 | 0,477 | 0,583 |
| LR + GA v2 (11 de 24 vars, sin protegidos) | 0,764 | 0,745 | - | - | - | - |
| **MLP con hiperparámetros del GA (27 vars)** | 0,777 | **0,770** | 0,523 | 0,505 | 0,543 | 0,310 |

GA v2: elige 11 de 24 variables (reducción del 54 %): LIMIT_BAL, EDUCATION, PAY_0, PAY_6, BILL_AMT2,
PAY_AMT1, PAY_AMT2, N_MESES_RETRASO, MAX_RETRASO, UTILIZACION, RATIO_PAGO (30 generaciones, 358
evaluaciones únicas). Sin usar atributos protegidos pierde 0,008 de AUC en test frente a la LR con
27 variables (0,745 frente a 0,753); la LR con las 24 sin protegidos prácticamente no pierde (0,752).

Hiperparámetros del GA (semilla 42): capa 1 = 70 neuronas, capa 2 = 8, alpha = 6,3·10^-5,
learning_rate_init = 2,2·10^-3 (AUC CV-3 en la submuestra 0,773; 8 generaciones, 49 evaluaciones únicas).

GA frente a búsqueda aleatoria (mismo número de evaluaciones únicas, 3 semillas, mejor AUC CV-3 en la
submuestra): GA 0,774 ± 0,001, búsqueda aleatoria 0,772 ± 0,001. La diferencia (0,0016) es del orden de
la desviación típica entre semillas y con solo 3 semillas no es concluyente.

Robustez:
- IC 95 % bootstrap de la AUC test: LR [0,737; 0,769]; MLP con hiperparámetros del GA [0,754; 0,786];
  diferencia pareada MLP−LR media 0,017, IC [0,010; 0,024]. Con el MLP de la Entrega 2 la diferencia
  con la LR es −0,001, IC [−0,007; 0,005] (no distinguible de cero).
- Cinco particiones (semillas 0–4): AUC test LR 0,758 ± 0,007, MLP (32,16) 0,770 ± 0,007. En la
  partición de la semilla 42 el MLP de la Entrega 2 queda por debajo (0,752) de su media, así que la
  comparación LR/MLP depende bastante de la partición.

Equidad (test, umbral propio de cada modelo). TPR de la LR con todas las variables: hombres 0,567,
mujeres 0,555; menores de 30 años 0,581, 30–45 años 0,541, mayores de 45 0,574. Tasa de predicciones
positivas: hombres 0,288, mujeres 0,240. LR sin protegidos: TPR hombres 0,558, mujeres 0,565; <30 0,597,
30–45 0,541, >45 0,557. Quitar los atributos protegidos acerca las tasas por sexo pero no las elimina
(las variables restantes pueden actuar como proxy) y la TPR por edad sigue variando 0,04–0,06.

No supervisado: PCA (2 componentes, 49,6 % de la varianza) y k-means con k = 3 elegido por silueta
(0,211 sobre una muestra de 5 000; silueta baja: clusters poco separados). Tasas de impago por cluster:
15,9 %, 18,0 % y 27,6 %.

## Módulos (src/)

- `datos.py`: carga, limpieza de códigos no documentados e ingeniería de variables.
- `eda.py`: figuras del EDA, conteo de códigos anómalos, PCA 2D y k-means (k por silueta).
- `modelos.py`: pipeline, LR y MLP, validación cruzada, umbral por F1 out-of-fold, evaluación en test.
- `ga.py`: motor genérico del GA (`motor_ga`) y operadores (`poblacion_inicial`, `evaluar_poblacion`,
  `seleccion_torneo`, `cruce_un_punto`, `mutacion`, `nueva_poblacion`). Cada problema aporta su
  decodificación y su aptitud: selección de variables (`codificar`, `crear_evaluador_seleccion`).
- `ga_hp.py`: decodificación (función de mapeo) y aptitud del GA de hiperparámetros de la MLP, búsqueda
  aleatoria y comparación GA/RS.
- `robustez.py`: curvas de aprendizaje, bootstrap del test y repetición de la partición.
- `equidad.py`: TPR y tasa de predicciones positivas por sexo y edad; figura de equidad.
- `main.py`: ejecuta todo (opción `--rapido`) y escribe results/resumen.json y results/metricas.tex.

## GA de hiperparámetros: codificación del cromosoma

Cromosoma binario de 18 bits = 4 genes concatenados. Cada gen se lee como entero v en binario natural
y se mapea linealmente a su rango: valor = mín + (máx − mín) · v / (2^b − 1).

| Gen | Bits | Rango | Valor decodificado |
|---|---|---|---|
| Neuronas capa 1 | 5 | 8 a 128 | entero redondeado |
| Neuronas capa 2 | 5 | 0 a 64 | entero redondeado; 0 = una sola capa oculta |
| log10(alpha) | 4 | −5 a −1 | alpha = 10^valor |
| log10(learning_rate_init) | 4 | −4 a −2 | lr = 10^valor |

Aptitud: AUC media de CV-3 de la MLP (early_stopping=True, max_iter=200) sobre un submuestreo
estratificado de 8 000 filas del train, sin penalización. Población 10, máximo 10 generaciones (paciencia
4), torneo 2, cruce 0,7, mutación 1/18, elitismo 2, caché de evaluaciones. La búsqueda aleatoria usa el
mismo espacio, la misma aptitud y el mismo número de evaluaciones únicas que el GA de cada semilla
(semillas 42, 43 y 44). La MLP final se entrena con esos hiperparámetros en todo el train (umbral por F1
out-of-fold CV-5) y se evalúa en test.

Elección de variables para la MLP: se usan las 27 variables, porque el GA v2 no mejora la AUC CV-5 de la
LR con las 27 (0,7638 frente a 0,7644). Esa MLP usa por tanto atributos protegidos (SEX, AGE,
MARRIAGE).

## Limitaciones

- La aptitud del GA de hiperparámetros se mide en una submuestra de 8 000 filas con CV-3; la AUC CV
  de la MLP final (5-fold, 24 000 filas) no es comparable directamente con la aptitud.
- El bootstrap solo recoge la variabilidad del conjunto de test, no la del entrenamiento (aleatoriedad
  del MLP y de la partición).
- Solo 3 semillas para GA/RS y 5 particiones: las medias ± sd son orientativas.
- El EDA no supervisado usa todo el dataset (sin etiqueta para el ajuste); no hay fuga hacia el modelado.

## Uso de IA

El código se desarrolló con ayuda de Claude (Anthropic) como asistente bajo la dirección del equipo,
que lo ha revisado y es responsable de él.
