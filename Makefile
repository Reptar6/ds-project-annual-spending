# Caso R14 - Gasto anual con tarjeta de credito
#
# PYTHON apunta al interprete de python.org, no al de Anaconda, para que el
# venv quede limpio de conda. Sobreescribible: make setup PYTHON=/ruta/python3
PYTHON ?= /Library/Frameworks/Python.framework/Versions/3.14/bin/python3
VENV    := .venv
PY      := $(VENV)/bin/python

.PHONY: help setup lab train test report slides submission clean

help:
	@awk -F':.*##' '/^[a-z-]+:.*##/ {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Crea el venv e instala las dependencias
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m ipykernel install --user --name annual-spending --display-name "R14 (annual-spending)"

lab: ## Abre JupyterLab
	$(VENV)/bin/jupyter lab

train: ## Reproduce todo el entrenamiento desde data/raw
	$(PY) -m annual_spending.pipelines.run_training

test: ## Ejecuta los tests
	$(VENV)/bin/pytest -q

report: ## Renderiza el informe a HTML
	quarto render reports/quarto/regresion.qmd --to html

slides: ## Renderiza la presentacion
	quarto render reports/slides/presentacion.qmd

submission: report slides ## Arma el .zip de entrega
	$(PY) scripts/make_submission.py

clean: ## Borra artefactos regenerables
	rm -rf data/interim/* data/processed/* models/* reports/quarto/*_files
	find . -name __pycache__ -type d -exec rm -rf {} +
