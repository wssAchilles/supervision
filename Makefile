PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
MYPY := .venv/bin/mypy
UV := uv

.PHONY: install test lint format typecheck demo verify evidence-verify

install:
	$(UV) sync --all-extras --frozen

test:
	$(PYTEST) backend/tests

lint:
	$(RUFF) check .

format:
	$(RUFF) format .

typecheck:
	$(MYPY) backend

demo:
	$(PYTHON) backend/scripts/generate_demo_report.py

verify: lint typecheck test demo

evidence-verify:
	$(RUFF) check backend/domain/speed/evidence.py backend/infrastructure/benchmarks backend/ops/evidence
	$(MYPY) --follow-imports=skip backend/domain/speed/evidence.py backend/infrastructure/benchmarks backend/ops/evidence
	$(PYTEST) backend/tests/unit/test_speed_evidence.py backend/tests/unit/test_brnocompspeed_benchmark.py backend/tests/unit/test_evidence_ops.py
