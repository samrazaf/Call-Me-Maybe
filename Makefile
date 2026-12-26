FUNCTIONS ?= data/input/functions_definition.json
INPUT ?= data/input/function_calling_tests.json
OUTPUT ?= data/output/function_calling_results.json
GOINFRE := /goinfre/$(USER)

FLAKE8_FLAGS = --exclude .venv,__pycache__,.mypy_cache,llm_sdk \
	--docstring-convention=google

MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
	--disallow-untyped-defs --check-untyped-defs --exclude '(^|/)\.venv/'

ifneq ($(wildcard /goinfre),)
export UV_CACHE_DIR := $(GOINFRE)/.cache/uv
export HF_HOME := $(GOINFRE)/.huggingface
export TMPDIR := $(GOINFRE)/tmp
$(shell mkdir -p "$(UV_CACHE_DIR)" "$(HF_HOME)" "$(TMPDIR)")
endif


install:
	uv sync


run:
	uv run python -m src \
	--functions_definition $(FUNCTIONS) \
	--input $(INPUT) \
	--output $(OUTPUT)

debug:
	uv run python -m pdb -m src \
	--functions_definition $(FUNCTIONS) \
	--input $(INPUT) \
	--output $(OUTPUT)


clean:
	rm -rf __pycache__ .mypy_cache .pytest_cache .venv
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete


lint:
	uv run flake8 . $(FLAKE8_FLAGS)
	uv run mypy . $(MYPY_FLAGS)

lint-strict:
	uv run flake8 . $(FLAKE8_FLAGS)
	uv run mypy . --strict --ignore-missing-imports --exclude '(^|/)\.venv/'


.PHONY: install run debug clean lint lint-strict
