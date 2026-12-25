.PHONY: install test lint train train-lender demo predict serve serve-lender

install:
	pip install -r requirements-dev.txt && pip install -e .

test:
	pytest -q

lint:
	ruff check src tests

# Real run: put loan_data_2007_2014.csv in data/raw/ first
train:          # investor-view model (uses Lending Club grade / rate)
	python -m credit_risk.train --config configs/config.yaml

train-lender:   # lender-view model (no Lending Club pricing fields)
	python -m credit_risk.train --config configs/lender_view.yaml

# Smoke test without the real data (synthetic rows, metrics are meaningless)
demo:
	python -m credit_risk.synthetic --output data/raw/synthetic_loans.csv
	python -m credit_risk.train --config configs/demo.yaml
	python -m credit_risk.predict --model models/demo_model.joblib \
		--input data/raw/synthetic_loans.csv --output reports/demo/scored.csv

predict:
	python -m credit_risk.predict --input $(INPUT) --output $(OUTPUT)

serve:          # investor view: scores loans Lending Club has already priced
	uvicorn credit_risk.api:app --host 0.0.0.0 --port 8000

serve-lender:   # lender view: scores raw applications (no grade / rate needed)
	MODEL_PATH=models/model_lender_view.joblib uvicorn credit_risk.api:app --host 0.0.0.0 --port 8000
