# Gasto anual con tarjeta de crédito — Caso R14

Trabajo integrador de **Minería de Datos e Inteligencia Artificial** (2026‑2027).
Caso de **regresión**: predecir el gasto anual (€) con tarjeta de crédito.

El caso de clasificación se resuelve en un repositorio aparte.

- Guion de la tarea: [`00_project_guidelines/`](00_project_guidelines/)
- Entrega: Blackboard, hasta el **7 de febrero de 2027, 23:59**
- Exposición oral: **11 de febrero de 2027** (12 min + 5 min de preguntas)

## Puesta en marcha

```bash
make setup     # crea .venv e instala requirements.txt
make lab       # abre JupyterLab
```

`make setup` usa el intérprete de python.org, no el de Anaconda, para que el
entorno quede limpio. Si prefieres otro:
`make setup PYTHON=/ruta/a/python3`.

## Los datos

4.000 observaciones y 18 variables, sin duplicados. Objetivo:
`gasto_anual_tarjeta`, el gasto anual en euros.

- `data/raw/raw_R14_gasto_tarjeta_credito.csv` — fichero original, inmutable
- `data/external/R14_diccionario_variables.txt` — diccionario del catálogo
- `conf/data.yaml` — el contrato: tipos, niveles ordinales y errores de registro

Lo que ya se sabe del fichero crudo, documentado en `conf/data.yaml`:

| Hallazgo | Detalle |
|---|---|
| `edad` tiene el centinela `999` | 3 registros; el resto va de 18 a 85 |
| `ingresos_anuales` con perdidos | 240 (6,0 %) |
| `nivel_estudios` con perdidos | 160 (4,0 %) |
| `id_cliente` | identificador, 4.000 únicos, se descarta |

El centinela se corrige antes del split —es un error evidente de un registro
concreto—; los perdidos se imputan **dentro** del remuestreo.

## Cómo está organizado

| Carpeta | Qué contiene |
|---|---|
| `conf/` | Parámetros fuera del código: semilla, split, variables, grids |
| `data/raw/` | CSV original. **Inmutable** |
| `data/external/` | Diccionario de variables del catálogo |
| `data/interim/` | Tras corregir errores de registro (pre‑split) |
| `data/processed/` | `train.csv` y `test.csv` congelados |
| `notebooks/` | Exploración, numerados según las fases del guion |
| `src/annual_spending/` | La lógica real: carga, preprocesado, modelos, evaluación |
| `reports/tables/experiments.csv` | Registro acumulado de todas las corridas |
| `models/` | Pipelines serializados y metadatos |
| `reports/quarto/` | El informe entregable (`.qmd`) |
| `reports/slides/` | Presentación de la exposición |
| `scripts/` | Utilidades, incluido el armado del `.zip` de entrega |
| `tests/` | Reproducibilidad del split y ausencia de leakage |

### El flujo de datos, en código

```python
from annual_spending.data.load import load_raw
from annual_spending.data.clean import apply_record_fixes, describe_fixes, write_interim

raw   = load_raw()                      # tipado + contrato verificado
fixed = apply_record_fixes(raw)         # centinelas y rangos imposibles -> NaN
describe_fixes(raw, fixed)              # tabla de correcciones para el informe
write_interim(fixed)                    # -> data/interim/
```

`load_raw()` levanta `ContractError` si el fichero deja de coincidir con
`conf/data.yaml`, con la lista completa de discrepancias. Los ordinales se leen
como `Categorical` ordenado, así que `df["tipo_tarjeta"] > "Clásica"` funciona
y el orden sobrevive a la ida y vuelta por CSV.

**Los notebooks exploran; `src/` decide.** Los cuadernos importan de
`annual_spending` y no redefinen transformaciones. Así el `.py` reproducible
que exige el guion no es una exportación de un notebook, sino
`src/annual_spending/pipelines/run_training.py`, que ya existe por sí mismo.

## Reglas del caso que condicionan el código

**Todo lo que se calcula a partir de los datos va dentro del remuestreo.**
Imputación, escalado, transformaciones, agrupación de niveles poco frecuentes y
tratamiento de atípicos por percentiles viven en el `ColumnTransformer`
(`src/annual_spending/features/preprocess.py`), nunca en un paso previo. Solo
las correcciones de errores evidentes de una observación concreta —unidades
equivocadas, códigos centinela, valores imposibles— se aplican antes del split,
y se declaran en `conf/data.yaml:record_errors`.

**El test se usa una sola vez, al final.** Se lee únicamente en el notebook 08.
Cualquier decisión tomada con él invalida la evaluación.

**Cada corrida queda registrada.** `annual_spending.experiments.log_run()` y
`log_search()` vuelcan cada workflow a `reports/tables/experiments.csv`:
algoritmo, variante de preprocesado, hiperparámetros, métricas de CV, semilla y
commit. `leaderboard()` lo convierte en la tabla comparativa del informe. Solo
puede existir **una** fila con `stage="final_test"`: `log_run()` se niega a
escribir la segunda y `tests/test_experiments.py` lo verifica.

**Reproducibilidad.** La semilla de `conf/config.yaml` gobierna el split, el
remuestreo y cada estimador. `make train` regenera todo desde `data/raw/`.

## Algoritmos candidatos

Se exploran cuatro familias y se seleccionan **tres** para el informe. La
selección es una decisión posterior al EDA y se anota en
`conf/models.yaml:report_selection` junto a su justificación.

| Candidato | Familia |
|---|---|
| Elastic Net | Lineal regularizado |
| Random Forest | Ensemble de árboles (bagging) |
| XGBoost | Ensemble de árboles (boosting) |
| SVR | Kernel / margen |

El guion prohíbe presentar algoritmos similares dentro del mismo caso. Random
Forest y XGBoost son familias distintas, pero ambos son ensembles de árboles:
si acaban los dos en el informe, conviene argumentarlo de forma explícita.

## Decisiones pendientes

Se resuelven **después del EDA**, cuando los datos digan qué tiene sentido. Las
dos quedan anotadas en `conf/models.yaml`.

**Los tres algoritmos del informe.** Se exploran cuatro en los notebooks y el
guion exige presentar tres de familias distintas. La elección se escribe en
`conf/models.yaml:report_selection` junto a su justificación.

**XGBoost no carga en este Mac.** Falta `libomp.dylib`, el runtime de OpenMP:
macOS no lo trae y el wheel de XGBoost no lo incluye. No afecta al resto, porque
scikit-learn empaqueta su propia copia. Dos salidas:

| Opción | Qué implica |
|---|---|
| `brew install libomp` | Se mantiene XGBoost. Un comando, pero quien ejecute la entrega necesita repetirlo |
| `HistGradientBoostingRegressor` | Misma familia, NaN nativo, categóricas sin one-hot, cero dependencias externas |

El criterio para decidir sale del propio EDA: cuánto pesan los valores perdidos
y la cardinalidad de las categóricas.

## Entregables

El `.zip` para Blackboard debe incluir el `.qmd`, su versión compilada en HTML o
PDF, el código Python que reproduce los resultados, los datos en `.csv` y la
presentación. `make submission` lo arma.

## Uso de herramientas de IA

El guion permite usarlas como apoyo para programar, siempre que se indique en el
trabajo. Dejar constancia en la sección correspondiente del informe.
