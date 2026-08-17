.PHONY: help setup test test-unit test-contract test-integration test-fast test-slow test-network test-coverage lint format typecheck codemeta codemeta-check clean ci-native ci-act

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# === INNER LOOP: Fast Native Commands (use these constantly) ===

setup:  ## Install dependencies
	pip install -e ".[dev]"

test:  ## Run all tests INCLUDING slow/marked (~10min with -n auto)
	pytest -v -n auto

test-unit:  ## Run unit tests, excluding slow (~3min)
	pytest tests/unit/ -v -n auto -m "not slow"

test-contract:  ## Run contract tests, excluding slow (~30s)
	pytest tests/contract/ -v -n auto -m "not slow"

test-integration:  ## Run only integration tests (slower)
	pytest tests/integration/ -v -n auto

test-fast:  ## Run fast tests only (unit + contract, not slow; ~3-4min)
	pytest tests/unit/ tests/contract/ -v -n auto -x -m "not slow"

test-slow:  ## Run slow tests only (integration + marked slow)
	pytest -v -n auto -m "slow or integration"

test-network:  ## Run the opt-in network tests (real downloads; upstream-drift canaries)
	pytest -v -m "requires_network" --run-network

test-coverage:  ## Run tests with coverage report
	pytest -v --cov=lacuna --cov-report=term-missing --cov-report=html -n auto

lint:  ## Run linting checks (fast, native)
	@echo "Running ruff..."
	@ruff check src tests
	@echo "Running black..."
	@black --check src tests

format:  ## Format code (fast, native)
	@echo "Formatting with ruff..."
	@ruff check --fix src tests
	@echo "Formatting with black..."
	@black src tests

typecheck:  ## Run type checking (fast, native)
	mypy src --ignore-missing-imports

codemeta:  ## Regenerate codemeta.json from CITATION.cff
	python tools/gen_codemeta.py

codemeta-check:  ## Verify codemeta.json is in sync with CITATION.cff
	python tools/gen_codemeta.py --check

clean:  ## Clean build artifacts and cache
	@rm -rf build/ dist/ *.egg-info
	@rm -rf .pytest_cache .coverage htmlcov .mypy_cache .ruff_cache
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@echo "✓ Cleaned"

# === OUTER LOOP: Verify CI compatibility (use before commit) ===

ci-native:  ## Run full CI checks natively (use before commit)
	@echo "=== Running Full CI Suite Natively ==="
	@echo "1. Linting..."
	@$(MAKE) lint
	@echo "\n2. Type checking..."
	@$(MAKE) typecheck
	@echo "\n3. Tests with coverage..."
	@$(MAKE) test-coverage
	@echo "\n✓ All CI checks passed!"

ci-act:  ## Verify CI works in Docker with act (Python 3.10 only, use before push)
	@echo "=== Verifying CI in Docker (Python 3.10 only) ==="
	@echo "Note: Using empty TEMPLATEFLOW_HOME to simulate clean CI environment"
	@echo "Note: Use ci-act-full to test all Python versions (resource intensive)"
	act -j test --reuse --env TEMPLATEFLOW_HOME=/tmp/empty_templateflow --matrix python-version:3.10

ci-act-full:  ## Verify CI in Docker with all Python versions (resource intensive)
	@echo "=== Verifying CI in Docker (all Python versions - RESOURCE INTENSIVE) ==="
	@echo "Note: Using empty TEMPLATEFLOW_HOME to simulate clean CI environment"
	act -j test --reuse --env TEMPLATEFLOW_HOME=/tmp/empty_templateflow

ci-act-clean:  ## Run act without reusing containers (clean slate, Python 3.10 only)
	@echo "=== Running CI in clean Docker container ==="
	@echo "Note: Using empty TEMPLATEFLOW_HOME to simulate clean CI environment"
	act -j test --env TEMPLATEFLOW_HOME=/tmp/empty_templateflow --matrix python-version:3.10

# === RELEASE ===

build:  ## Build package distribution
	python -m build

check-dist:  ## Check package distribution
	twine check dist/*

tag:  ## Create and push a version tag (usage: make tag VERSION=0.1.0)
	@if [ -z "$(VERSION)" ]; then \
		echo "Usage: make tag VERSION=0.1.0"; \
		exit 1; \
	fi
	git tag -a "v$(VERSION)" -m "Release v$(VERSION)"
	git push origin "v$(VERSION)"
