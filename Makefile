VENV ?= .venv
PY := $(VENV)/bin/python
HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: install lint format test evals demo validate-tenants graph check docker-demo clean

install:  ## create a virtualenv and install the project with dev tools
	python3 -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

lint:  ## ruff lint + format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

test:  ## unit + integration tests (offline, no API keys)
	$(PY) -m pytest

evals:  ## run the offline eval suite, write evals/results/ and sync the README table
	$(PY) -m hn_agent.evals.runner --update-readme

demo:  ## start the local simulator at http://$(HOST):$(PORT)
	$(PY) -m hn_agent.cli serve --host $(HOST) --port $(PORT)

validate-tenants:  ## validate every tenants/*.yaml (what you run when onboarding a client)
	$(PY) -m hn_agent.cli validate

graph:  ## print the compiled LangGraph as mermaid
	$(PY) -m hn_agent.cli graph

check: lint validate-tenants test evals

docker-demo:
	docker compose up --build

clean:
	rm -rf data .pytest_cache .ruff_cache
