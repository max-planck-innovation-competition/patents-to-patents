BASE_PATH := $(CURDIR)
PYTHON ?= python
.DEFAULT_GOAL := help

DATA_DIR := $(BASE_PATH)/data
PRETRAINED_DIR := $(BASE_PATH)/pretrained_models
LOG_DIR := $(BASE_PATH)/logs/test_model
# Data settings come only from config.toml; command-line values are ignored.
override MEGA_FILE := $(shell "$(PYTHON)" data/config.py data.candidates_file)
MODEL ?= specter
DATASET := patent
override TEST_PATH := $(shell "$(PYTHON)" data/config.py testset.test_file)

include models.mk

# Build once on the PATSTAT machine; sampling afterward is entirely local.
.PHONY: help prepare-data build-candidates check-candidates sample-data \
	generate-makefile-models download-model download-pretrained-models \
	check-data check-models test-bm25 test-dataset test-patent \
	submit-dataset submit-patent table tables

help:
	@echo "make build-candidates                Build the candidate .pkl using PATSTAT"
	@echo "make sample-data                     Sample JSONL locally from the .pkl"
	@echo "make prepare-data                   Run both stages, including a fresh build"
	@echo "make test-patent                     Benchmark the sampled JSONL"

prepare-data: build-candidates
	$(MAKE) sample-data

build-candidates:
	"$(PYTHON)" -u data/_01_get_patent_citations.py

check-candidates:
	@"$(PYTHON)" -c "import sys; from pathlib import Path; sys.exit(0 if Path(sys.argv[1]).is_file() else 'Missing candidate file: '+sys.argv[1]+'. Run make build-candidates first.')" "$(MEGA_FILE)"

sample-data: check-candidates
	"$(PYTHON)" data/_02_sample_test_patents.py

generate-makefile-models:
	"$(PYTHON)" generate_makefile_models.py

download-model:
	@if [ -f "$(PRETRAINED_DIR)/$(MODEL)/config.json" ]; then \
		echo "Model $(MODEL) already present"; \
	else \
		test -n "$(HF_ID_$(MODEL))" || { echo "Provide model $(MODEL) locally; no public Hugging Face ID"; exit 1; }; \
		git lfs version >/dev/null || { echo "Install Git LFS before downloading models"; exit 1; }; \
		mkdir -p "$(PRETRAINED_DIR)"; \
		git lfs install; \
		git clone --progress "https://huggingface.co/$(HF_ID_$(MODEL))" "$(PRETRAINED_DIR)/$(MODEL)"; \
	fi
	@test -f "$(PRETRAINED_DIR)/$(MODEL)/config.json" || { \
		echo "Incomplete model: $(MODEL) (missing config.json)"; exit 1; }

download-pretrained-models:
	@set -e; for model in $(MODELS); do \
		$(MAKE) download-model MODEL="$$model"; \
	done

check-data:
	@"$(PYTHON)" -c "import sys; from pathlib import Path; sys.exit(0 if Path(sys.argv[1]).is_file() else 'Missing benchmark JSONL: '+sys.argv[1]+'. Run make sample-data first; use make build-candidates if the candidate file is missing.')" "$(TEST_PATH)"

check-models:
	@set -e; for model in $(MODELS); do \
		test -f "$(PRETRAINED_DIR)/$$model/config.json" || { \
			echo "Missing model $$model; run make download-pretrained-models first"; exit 1; }; \
	done

test-bm25: check-data
	"$(PYTHON)" -m src.main test-bm25 \
		--test-data-type "$(DATASET)" --test-dataset-path "$(TEST_PATH)"

test-dataset: check-data check-models
	@$(MAKE) test-bm25
	@set -e; for model in $(MODELS); do \
		for pooling in cls mean; do \
			"$(PYTHON)" -m src.main test-ranking \
				--test-model-path "$(PRETRAINED_DIR)/$$model" \
				--test-data-type "$(DATASET)" \
				--test-dataset-path "$(TEST_PATH)" \
				--pooling "$$pooling"; \
		done; \
	done

test-patent:
	@$(MAKE) test-dataset

# Slurm alternative: one CPU job for BM25, one GPU job per transformer model.
submit-dataset: check-data check-models
	@command -v sbatch >/dev/null || { echo "sbatch is not available"; exit 1; }
	@mkdir -p "$(LOG_DIR)"
	sbatch --job-name="test-bm25-$(DATASET)" \
		--output="$(LOG_DIR)/test-bm25-$(DATASET)_%j.out" \
		jobs/test_bm25.sh "$(DATASET)" "$(TEST_PATH)" "$(PYTHON)"
	@set -e; for model in $(MODELS); do \
		sbatch --job-name="test-$$model-$(DATASET)" \
			--output="$(LOG_DIR)/test-$$model-$(DATASET)_%j.out" \
			jobs/test_model.sh "$$model" "$(DATASET)" "$(TEST_PATH)" "$(PYTHON)"; \
	done

submit-patent:
	@$(MAKE) submit-dataset

table:
	"$(PYTHON)" -m src.models.generate_benchmark_table --test-data-type "$(DATASET)"

tables: table
