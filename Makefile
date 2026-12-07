.PHONY: install data train demo test lint serve docker

install:
	pip install -c constraints.txt -e ".[dev,tracking]"
data:
	python -c "from readmission.data import download; print(download())"
train:
	python -m readmission.train
demo:
	python -m readmission.train --synthetic --no-mlflow
test:
	pytest -q
lint:
	ruff check .
serve:
	uvicorn readmission.api:app --reload
docker:
	docker build -t readmission-risk .
	docker run --rm -p 8000:8000 readmission-risk
