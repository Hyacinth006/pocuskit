.PHONY: install check lint test repo build clean

install:
	pip install -e ".[test,measure,onnx]" -r requirements-dev.txt

lint:
	ruff check .

test:
	pytest -q

repo:
	python scripts/check_repo.py

check: lint test repo

build:
	python -m build

clean:
	rm -rf build dist *.egg-info .pytest_cache _exp_runs examples/out
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
