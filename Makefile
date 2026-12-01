.PHONY: sync lint fmt typecheck test check audit

sync:
	uv sync

lint:
	uv run ruff check src tests

fmt:
	uv run ruff format src tests
	uv run ruff check --fix src tests

typecheck:
	uv run basedpyright

test:
	uv run pytest -m "not network"

check: lint typecheck test

audit:
	uv run tlahtolli sources
