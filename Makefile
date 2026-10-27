ENV ?= ml_lab
PY := env -u PYTHONPATH PYTHONNOUSERSITE=1 PATH=$(HOME)/miniconda3/envs/$(ENV)/bin:$(PATH) python

test:
	$(PY) -m pytest -q tests

collect-sim:
	systemd-inhibit --what=handle-lid-switch:sleep:idle --who=coneops --why="FSDS collection" scripts/collect_sim.sh $(MAPS) > logs/collect_sim.out 2>&1

label-sim:
	$(PY) -m src.data.label_sim --preview 5
