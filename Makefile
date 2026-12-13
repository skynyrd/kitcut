.DEFAULT_GOAL := help

VENV ?= backend/.venv
PY   := $(VENV)/bin/python
PIP  := $(VENV)/bin/pip
PORT ?= 8000
HOST ?= 127.0.0.1
# where this computer reaches the server: one that listens on every address is still local here
LOCAL_HOST := $(if $(filter 0.0.0.0 ::,$(HOST)),127.0.0.1,$(HOST))
URL  := http://$(LOCAL_HOST):$(PORT)/

.PHONY: help run check-tools setup setup-backend setup-frontend backend frontend dev clean kill-ports test run-tests

# ---- make run: one server (API + built UI) on $(PORT) ----
# Each step is a file target, so only what is missing or out of date is redone:
#   venv + Python deps   when there is no venv or requirements.txt changed
#   node_modules         when package.json / package-lock.json changed
#   frontend/dist        when missing or older than anything it is built from
DEPS_STAMP := $(VENV)/.kitcut-requirements
NODE_STAMP := frontend/node_modules/.package-lock.json
UI_INPUTS  := $(shell find frontend/src frontend/public -type f -not -path '*/__tests__/*' 2>/dev/null) \
              frontend/index.html frontend/package.json \
              $(wildcard frontend/vite.config.ts frontend/tsconfig*.json)

ifeq ($(shell uname -s),Darwin)
  OPENER := open
else
  OPENER := $(shell command -v xdg-open 2>/dev/null)
endif
# NO_BROWSER=1 make run: start without opening a browser tab
OPEN_URL = if [ -z "$(NO_BROWSER)" ] && [ -n "$(OPENER)" ]; then $(OPENER) $(URL) >/dev/null 2>&1 || true; \
           else echo "kitcut: open $(URL) in your browser"; fi

run: check-tools $(DEPS_STAMP) frontend/dist/index.html ## Install/build what is missing, serve the app on :$(PORT), open the browser
	@if curl -fsS -o /dev/null --max-time 2 $(URL)api/health 2>/dev/null; then \
		echo "kitcut is already running at $(URL)"; $(OPEN_URL); exit 0; \
	fi; \
	( for i in $$(seq 1 100); do sleep 0.3; \
		if curl -fsS -o /dev/null --max-time 1 $(URL)api/health 2>/dev/null; then $(OPEN_URL); break; fi; \
	  done ) & \
	echo "kitcut: starting on $(URL) (Ctrl-C stops it)"; \
	exec $(PY) -m uvicorn --app-dir backend app.main:app --host $(HOST) --port $(PORT)

check-tools:
	@missing=""; \
	command -v python3 >/dev/null 2>&1 || missing="$$missing python"; \
	{ command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1; } || missing="$$missing node"; \
	command -v ffmpeg >/dev/null 2>&1 || missing="$$missing ffmpeg"; \
	if [ -n "$$missing" ]; then \
		echo "kitcut needs:$$missing"; \
		echo "Install with Homebrew (https://brew.sh):  brew install$$missing"; \
		exit 1; \
	fi

$(VENV)/pyvenv.cfg:
	python3 -m venv $(VENV)

$(DEPS_STAMP): backend/requirements.txt $(VENV)/pyvenv.cfg
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -r backend/requirements.txt
	@touch $@

$(NODE_STAMP): frontend/package.json $(wildcard frontend/package-lock.json)
	cd frontend && if [ -f package-lock.json ]; then npm ci; else npm install; fi
	@touch $@

frontend/dist/index.html: $(NODE_STAMP) $(UI_INPUTS)
	cd frontend && npm run build
	@touch $@

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup: setup-backend setup-frontend ## Install backend + frontend deps

setup-backend: ## Create venv and install Python deps
	@test -d backend/.venv || python3 -m venv backend/.venv
	@$(PIP) install -q --upgrade pip
	@$(PIP) install -q -r backend/requirements.txt
	@echo "backend deps installed"

setup-frontend: ## Install frontend deps
	@cd frontend && npm install

backend: ## Run the FastAPI backend (reload)
	@cd backend && ./.venv/bin/uvicorn app.main:app --reload --reload-dir app --port $(PORT)

frontend: ## Run the Vite dev server
	@cd frontend && npm run dev

dev: ## Run backend + frontend together (Ctrl-C stops both)
	@trap 'kill 0' INT TERM; \
	( cd backend && ./.venv/bin/uvicorn app.main:app --reload --reload-dir app --port $(PORT) ) & \
	( cd frontend && npm run dev ) & \
	wait

kill-ports: ## Kill processes on backend ($(PORT)) and frontend (5173) ports
	@lsof -ti:$(PORT) | xargs -r kill -9 2>/dev/null || true
	@lsof -ti:5173 | xargs -r kill -9 2>/dev/null || true
	@echo "Killed processes on ports $(PORT) and 5173"

run-tests: ## Run backend and frontend tests
	@echo "Running backend tests..."
	@cd backend && .venv/bin/pytest tests/ -v
	@echo "\nRunning frontend tests..."
	@cd frontend && npm test -- --run

test: ## Alias for run-tests
	@make run-tests

clean: ## Remove build artifacts, venv, node_modules
	rm -rf backend/.venv frontend/node_modules frontend/dist
	find backend -type d -name __pycache__ -prune -exec rm -rf {} +
