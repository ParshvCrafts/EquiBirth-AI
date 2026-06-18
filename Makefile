# EquiBirth AI - reproducible entry points.
# On Windows, run targets via: make <target> (with GNU make) or copy the command.

PY ?= ./.venv/Scripts/python.exe

.PHONY: install test lint typecheck clean

install:
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

typecheck:
	$(PY) -m mypy src

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache **/__pycache__
