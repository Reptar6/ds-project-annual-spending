"""Script end-to-end reproducible: el .py que acompana al entregable.

    python -m annual_spending.pipelines.run_training

Reproduce todos los resultados del informe desde `data/raw/` con la semilla de
`conf/config.yaml`. Los notebooks exploran; este script es la fuente de verdad.
"""

from __future__ import annotations


def main() -> None:
    # 1. load_raw -> apply_record_fixes -> data/interim
    # 2. make_split -> data/processed  (semilla fija)
    # 3. tune_all sobre train          (preprocesamiento dentro del remuestreo)
    # 4. select_best con metricas de CV
    # 5. final_fit_and_test            (unica lectura del test)
    # 6. volcar modelo a models/ y metricas a reports/tables/
    raise NotImplementedError


if __name__ == "__main__":
    main()
