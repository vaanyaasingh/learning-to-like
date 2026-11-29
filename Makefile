PYTHON ?= python3.11
VENV   ?= .venv
PY     := $(VENV)/bin/python

ENCODER ?= siglip2
CONFIG  ?= b1_global

.PHONY: help install install-all lint format test check fixtures \
        embed train eval ablations diversity demo clean

help:
	@echo "install      create $(VENV) with core + dev deps, install pre-commit hook"
	@echo "install-all  also install ml, gen, api extras"
	@echo "check        lint + tests (CI-style)"
	@echo "fixtures     run the synthetic dataset generator and print a summary"
	@echo "embed / train / eval / ablations / diversity / demo  (later phases)"

$(PY):
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install -q --upgrade pip

install: $(PY)
	$(PY) -m pip install -q -e ".[dev]"
	$(VENV)/bin/pre-commit install

install-all: $(PY)
	$(PY) -m pip install -q -e ".[dev,ml,gen,api]"

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

test:
	$(PY) -m pytest

check: lint test

fixtures:
	$(PY) -m tests.fixtures

# ---- Later phases: wired up as each phase lands -------------------------------

embed:
	@echo "make embed: not implemented yet (Phase 2)"; exit 1

train:
	@echo "make train: not implemented yet (Phase 4)"; exit 1

eval:
	@echo "make eval: not implemented yet (Phase 3)"; exit 1

ablations:
	@echo "make ablations: not implemented yet (Phase 5)"; exit 1

diversity:
	@echo "make diversity: not implemented yet (Phase 6)"; exit 1

demo:
	@echo "make demo: not implemented yet (Phase 7)"; exit 1

clean:
	rm -rf .pytest_cache .ruff_cache build *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
