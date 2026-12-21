# Common tasks. Everything runs in Docker, so the only host requirement is Docker.
PY := docker run --rm -v "$(CURDIR):/src" -w /src -u $$(id -u):$$(id -g) -e HOME=/tmp python:3.10-slim sh -c

.PHONY: up down reset logs test lint format bench retrain

up:            ## start the whole stack (default 24 tx/s)
	docker compose up -d --build

down:          ## stop the stack, keep data
	docker compose down

reset:         ## stop the stack and delete all data (needed after schema changes)
	docker compose down -v

logs:
	docker compose logs -f --tail 50

test:          ## unit tests
	$(PY) "pip install -q --user -r tests/requirements.txt && python -m pytest -q -p no:cacheprovider"

lint:          ## lint + format check
	$(PY) "pip install -q --user ruff==0.14.1 && /tmp/.local/bin/ruff check . && /tmp/.local/bin/ruff format --check ."

format:
	$(PY) "pip install -q --user ruff==0.14.1 && /tmp/.local/bin/ruff check --fix . && /tmp/.local/bin/ruff format ."

bench:         ## e.g. make bench TPS=250 (per producer)
	TX_PER_SECOND=$(or $(TPS),12) docker compose up -d producer-1 producer-2
	sleep 30
	docker compose run --rm benchmark --duration 90 --label producer-$(or $(TPS),12)tps

retrain:       ## retrain + recalibrate; needs Syn_dataset/fraud_dataset_5l.csv
	docker build -t fraud-training -f scripts/Dockerfile.training scripts/
	docker run --rm -u $$(id -u):$$(id -g) -e HOME=/tmp -e FRAUD_CSV=/work/Syn_dataset/fraud_dataset_5l.csv \
		-v "$(CURDIR):/work" fraud-training \
		jupyter nbconvert --to notebook --execute --inplace fraud-detection-xgboost.ipynb
	mv fraud_detection_model.json model_metadata.json ml_service/
	mv model_dashboard.png docs/model_evaluation.png
	docker run --rm -u $$(id -u):$$(id -g) -v "$(CURDIR):/work" fraud-training python scripts/recalibrate_threshold.py
