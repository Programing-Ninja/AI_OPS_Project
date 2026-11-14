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