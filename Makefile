.PHONY: setup synthetic real holdout test

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e .

synthetic:
	.venv/bin/python -m vtn all

real:
	.venv/bin/python -m vtn all --feed real

holdout:
	.venv/bin/python -m vtn all --feed holdout

test:
	.venv/bin/pytest -q --cov=src/vtn --cov-report=term-missing
