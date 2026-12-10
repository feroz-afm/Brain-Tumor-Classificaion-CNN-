.PHONY: install dev data train evaluate plot test lint clean

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

data:
	bash scripts/download_data.sh

train:
	python scripts/train.py --config configs/default.yaml

evaluate:
	python scripts/evaluate.py --config configs/default.yaml

plot:
	python scripts/plot_results.py

test:
	python -m pytest -q

lint:
	ruff check src scripts tests

clean:
	rm -rf outputs .pytest_cache
