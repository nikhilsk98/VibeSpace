# API (v1 + v2) developer commands. Run from Deployment/ or with `make -C Deployment <target>`.
#
#   make dev               build and start the whole local stack (migrations + catalog run first) on :8080
#   make dev-services      only Postgres + pgvector, Redis and the Firebase Auth emulator (run the API from a venv)
#   make dev-down          stop the stack and delete its database volume
#   make install           venv with the serving + dev requirements (CPU PyTorch)
#   make lint              ruff, ruff format --check, mypy (API v2 packages)
#   make test              unit + contract tests (integration tests run too when the dev services are up)
#   make test-integration  integration tests only; fails when the dev services are down
#   make migrate           alembic upgrade head against DATABASE_URL (default: the local stack)
#   make load-catalog      load the catalog into DATABASE_URL (C1 + C2/C3 with fallbacks; synthetic when no data)
#   make openapi           regenerate openapi.json (contract C4); `make openapi-check` fails when it is stale
#   make serve             run the API from the venv against the local stack (v1 on when its assets exist)
#   make ui                build the web app (../frontend) and serve it with the API at http://localhost:8000
#   make ui-e2e            build the web app and serve it with the API on in-memory fakes (no Docker) on :8787
#   make load-test         Locust against STAGING_URL (50 users, 5 minutes) with throwaway loadtest-* users

PYTHON ?= .venv/bin/python
COMPOSE := docker compose -f docker-compose.dev.yml
LOCAL_DB := postgresql+asyncpg://vibespace:vibespace@localhost:5432/vibespace
DATABASE_URL ?= $(LOCAL_DB)
STAGING_URL ?= https://vibespace-api-staging-jx7ktsdmqa-ue.a.run.app
LOAD_USERS ?= 50
LOAD_TIME ?= 5m
LOAD_DIR ?= build/load
PROCESSED_DIR ?= ../Data-Pipeline/data/processed

.PHONY: dev dev-services dev-down install lint test test-integration migrate load-catalog openapi openapi-check \
	serve load-test ui ui-e2e

dev:
	VIBESPACE_PROCESSED_DIR_HOST=$(abspath $(PROCESSED_DIR)) $(COMPOSE) up --build -d --wait
	@echo "API: http://localhost:8080 (docs: /docs, health: /v2/health)"

dev-services:
	$(COMPOSE) up -d --wait db redis firebase-auth

dev-down:
	$(COMPOSE) down --volumes --remove-orphans

install:
	python3.11 -m venv .venv
	$(PYTHON) -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt
	$(PYTHON) -m pip install --no-deps ../Model-Pipeline

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m mypy

test:
	$(PYTHON) -m pytest --cov --cov-report=term

test-integration:
	VIBESPACE_INTEGRATION=1 $(PYTHON) -m pytest tests/integration -m integration

migrate:
	DATABASE_URL=$(DATABASE_URL) $(PYTHON) -m alembic upgrade head

load-catalog:
	DATABASE_URL=$(DATABASE_URL) VIBESPACE_PROCESSED_DIR=$(PROCESSED_DIR) $(PYTHON) scripts/load_catalog.py --auto-dev

openapi:
	$(PYTHON) scripts/export_openapi.py

openapi-check:
	$(PYTHON) scripts/export_openapi.py --check

serve:
	DATABASE_URL=$(LOCAL_DB) REDIS_URL=redis://localhost:6379/0 FIREBASE_AUTH_EMULATOR_HOST=localhost:9099 \
	FIREBASE_PROJECT_ID=vibespace-local FIREBASE_WEB_API_KEY=demo-api-key VIBESPACE_ENV=dev VIBESPACE_V1=auto \
	$(PYTHON) -m app

ui:
	cd ../frontend && npm ci --no-audit --no-fund && npm run build
	FRONTEND_DIST=$(abspath ../frontend/dist) PORT=8000 $(MAKE) serve

ui-e2e:
	cd ../frontend && npm ci --no-audit --no-fund && npm run build
	$(PYTHON) -m tests.e2e_server --port 8787

load-test:
	mkdir -p $(LOAD_DIR)
	$(PYTHON) deploy/staging.py users create --prefix loadtest- --count $(LOAD_USERS) --file $(LOAD_DIR)/users.json
	LOADTEST_USERS_FILE=$(LOAD_DIR)/users.json $(LOCUST) -f tests/load/locustfile.py --host $(STAGING_URL) \
		--headless --users $(LOAD_USERS) --spawn-rate 5 --run-time $(LOAD_TIME) --csv $(LOAD_DIR)/staging \
		--html $(LOAD_DIR)/staging.html --only-summary ; status=$$? ; \
	$(PYTHON) deploy/staging.py users delete --file $(LOAD_DIR)/users.json --api-url $(STAGING_URL) ; exit $$status

LOCUST ?= .venv-load/bin/locust
