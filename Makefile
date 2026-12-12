.PHONY: lint lint-python lint-frontend

lint: lint-python lint-frontend

lint-python:
	uv run --no-sync ruff check .
	uv run --no-sync mypy
	sh -n rsibox_jupyter/jupyter_remote.sh

lint-frontend:
	npm run lint
	npm run typecheck
