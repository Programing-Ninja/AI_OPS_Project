ENV ?= ml_lab
PY := env -u PYTHONPATH PYTHONNOUSERSITE=1 PATH=$(HOME)/miniconda3/envs/$(ENV)/bin:$(PATH) python

test:
	$(PY) -m pytest -q tests

collect-sim:
	systemd-inhibit --what=handle-lid-switch:sleep:idle --who=coneops --why="FSDS collection" scripts/collect_sim.sh $(MAPS) > logs/collect_sim.out 2>&1

label-sim:
	$(PY) -m src.data.label_sim --preview 5

test-unit:
	$(PY) -m pytest -q tests/unit tests/integration/test_gateway.py

test-live:
	$(PY) -m pytest -q -s tests/integration/test_live.py tests/e2e

repro:
	PATH=$(HOME)/miniconda3/envs/$(ENV)/bin:$(PATH) env -u PYTHONPATH PYTHONNOUSERSITE=1 dvc repro

certs:
	mkdir -p certs && [ -f certs/coneops.crt ] || openssl req -x509 -nodes -newkey rsa:2048 -days 365 -subj /CN=localhost -keyout certs/coneops.key -out certs/coneops.crt

up: certs
	printf "REPO_DIR=$(CURDIR)\nUID=$$(id -u)\nGID=$$(id -g)\n" > .env
	docker compose up -d --build

down:
	docker compose down

serve-native:
	scripts/serve_native.sh

dashboard:
	python3 scripts/make_dashboard.py

promote:  # manual promotion, e.g. for a rollback drill: make promote VERSION=2
	$(PY) -c "from mlflow import MlflowClient as C; import os; c=C(os.environ.get('MLFLOW_TRACKING_URI','http://localhost:5000')); c.set_registered_model_alias('coneops','previous',c.get_model_version_by_alias('coneops','production').version); c.set_registered_model_alias('coneops','production','$(VERSION)'); print('production ->', '$(VERSION)')"

rollback:  # swap @production and @previous, then restart inference to serve it
	$(PY) -c "from mlflow import MlflowClient as C; import os; c=C(os.environ.get('MLFLOW_TRACKING_URI','http://localhost:5000')); g=lambda a: c.get_model_version_by_alias('coneops',a).version; p,q=g('production'),g('previous'); c.set_registered_model_alias('coneops','production',q); c.set_registered_model_alias('coneops','previous',p); print('production', p, '->', q)"
	docker compose restart inference
worker:  # host-side runner for pipeline jobs queued from the UI / drift alerts
	PATH=$(HOME)/miniconda3/envs/$(ENV)/bin:$(PATH) env -u PYTHONPATH PYTHONNOUSERSITE=1 nohup python scripts/pipeline_worker.py > logs/pipeline_worker.out 2>&1 &

gpu-metrics:  # host GPU → node-exporter textfile collector
	nohup scripts/gpu_metrics.sh > /dev/null 2>&1 &

ci:  # local CI: lint, unit + gateway integration tests, pipeline freshness (run by the git pre-push hook)
	$(PY) -m flake8 src services tests scripts
	$(PY) -m pytest -q tests/unit tests/integration/test_gateway.py
	PATH=$(HOME)/miniconda3/envs/$(ENV)/bin:$(PATH) env -u PYTHONPATH PYTHONNOUSERSITE=1 dvc status

hooks:  # install the pre-push hook that runs `make ci`
	printf '#!/bin/sh\nexec make -s ci\n' > .git/hooks/pre-push && chmod +x .git/hooks/pre-push
