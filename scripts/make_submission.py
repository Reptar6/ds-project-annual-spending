"""Arma el .zip de entrega para Blackboard.

El guion exige: .qmd, su version compilada (HTML o PDF), el .py que reproduce
los resultados, los datos en .csv y la presentacion.

    python scripts/make_submission.py
"""

from __future__ import annotations

CONTENTS = [
    "reports/quarto/regresion.qmd",
    "reports/quarto/regresion.html",
    "reports/slides/presentacion.html",
    "src/annual_spending/",          # codigo reproducible
    "data/raw/",                     # datos en csv
    "conf/",
    "requirements.txt",
    "README.md",
]


def main() -> None:
    # Verificar que cada ruta existe antes de comprimir y avisar de lo que falte:
    # una entrega incompleta no se puede corregir despues de la fecha limite.
    raise NotImplementedError


if __name__ == "__main__":
    main()
