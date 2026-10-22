# Models Benchmarking on Patent Citation Data

This repository benchmarks our models against several baseline models on patent-to-patent citation data from PATSTAT.

## Overview

The baseline models are mostly BERT-based and downloaded from Hugging Face:

- BERT-large (uncased)
- BERT for Patents
- SciBERT (uncased)
- SPECTER
- SPECTER2 (base)
- SPECTER2 + proximity
- gte-large
- PatentSBERTa
- bge-large-en-v1.5
- e5-large-v2
- patembed-large (IN, OUT and MIXED)

Additionally, we include BM25 as a classical baseline.

Our models are PatSPECTER and PaECTER. PubPaECTER is disabled by default because it has no public Hugging Face download.

## Model Configuration

All model information is managed in `models_config.yaml` in the project root. Each model entry contains:

- `huggingface_id` – Hugging Face repo ID for downloading
- `display_name` – Name shown in tables
- `directory_name` – Folder name under `pretrained_models/` and used for result files

Some models also have query and document prefixes, embedding normalization or an adapter. E5 uses `query: ` and `passage: `. BGE has no prefix. SPECTER2 + proximity loads the `allenai/specter2` adapter on `allenai/specter2_base`; the separate base entry has no adapter.

To add a model, add its entry to `models_config.yaml`, then run `make generate-makefile-models`. To include PubPaECTER, place its files under `pretrained_models/pubpaecter/`, enable it in the YAML file, and regenerate `models.mk`.

## Evaluation Data

The testset follows the patent sampling procedure in [paecter-data](https://github.com/max-planck-innovation-competition/paecter-data):

- One focal EP A1/A2 publication per DOCDB family, from 1985 through the last completed calendar year by default.
- English titles and abstracts, substituting an English family member when needed.
- Five positive patent citations in categories X/Y/I/A, with at least one X/Y/I citation. Four X/Y/I and one A are preferred when available.
- Fifteen easy negatives: patents cited elsewhere, with overlapping CPC sections and a publication year between the query year minus five and the query year.
- Ten hard negatives: patents cited by patents that the query cites.
- No query/self, direct citations or repeated candidates among the negatives.
- Unique query texts, using title plus abstract.

Training and validation patents can be excluded by supplying the original numeric-ID CSV files. Without these files, the generated data is **not verified as held out from model training**, including PaECTER training. New data from a newer PATSTAT edition is not an exact reproduction of the old testset.

The metrics are RFR, MAP, MRR@10 and NDCG@10, using the existing calculations from `cross-corpus_testing`.

## Prerequisites

- Python 3.12, Make, Git and Git LFS
- Access to a MySQL server containing licensed PATSTAT tables
- Slurm access if you want to submit GPU jobs

From the project root, install the Python packages:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git lfs version
cp .env.example .env
```

Set your MySQL server, port, user and password in `.env`. Use a read-only MySQL account. The scripts do not create, alter or drop database tables.

If `PATSTAT_SCHEMA` is empty, the scripts select the newest accessible database named `patstat_sYY` or `patstat_aYY` (four-digit years also work). Set it explicitly if your server uses another naming scheme, or to keep an edition fixed.

The required tables are TLS201, TLS202, TLS203, TLS211, TLS212, TLS215 and TLS225, with their standard PATSTAT table names. Stage 1 prepares a reusable candidate file for an initial random query pool; the final requested sample count affects only the local second stage.

The Makefile uses `python` from the active environment, including Conda. If needed, set `PYTHON=/absolute/path/to/python` when running Make.

## Benchmarking

### Step 1: Build once, then sample locally

There are two scripts: build a candidate file once, then sample locally.
There are no persistent caches or checkpoints.

**First, build one file containing eligible candidate choices and text for the selected query pool:**

~~~sh
python -m pip install -r requirements-data.txt
python data/_01_get_patent_citations.py
~~~

By default the builder randomly selects **50,000 potential EP query families
before looking up citations**, using pool seed 42. Positives and hard negatives
can be patents outside that query sample. Easy-negative candidates are cited
patents from those query sources plus an independent random sample of 50,000
EP families drawn from the full eligible-year cohort. This broader easy pool
is sampled, rather than an exhaustive pool of every cited patent in the cohort.
The English text, year, CPC and citation-exclusion rules still apply.

The initial 50,000 families are not guaranteed to yield 10,000 eligible queries.
If necessary, increase the initial pool, for example:

~~~sh
python data/_01_get_patent_citations.py --query-pool-size 100000 --easy-pool-size 50000 --pool-seed 42
~~~

Use --query-pool-size 0 --easy-pool-size 0 to process the full cohort as before.
The local sampling script and candidate-file structure are unchanged.

The output is **data/patent_test/patent_candidates.pkl**. It contains three
DataFrames: query rows with all positive/hard options and direct-citation
exclusions; shared easy-negative possibilities with their years/CPC sections;
and English titles/abstracts indexed by application ID.

The builder filters and deduplicates IDs before joining. Database operations
are SELECT-only. Requested IDs are passed as a JSON parameter and used inside
the SELECT via MySQL 8's JSON_TABLE function; this does not create a database
table. Direct and second-level citation requests contain at most 10,000
publication IDs each, also respecting the server's packet limit. These small
requests are buffered before pandas converts their rows, and progress is printed
after every batch. Indexed application, title and CPC lookups are also batched.
Family-member and abstract lookups remain bulk reads, with streamed results,
to avoid repeatedly scanning tables that lack suitable indexes. No personal
schema, staging table or database write permission is required.

Connection-loss errors are retried up to three times, reconnecting and clearing
the invalid transaction before each retry. Only the failed query/batch is read
again; partial rows from a failed attempt are discarded. Completed batches stay
in memory during the run. Ctrl+C and SQL errors such as invalid syntax or missing
permissions are not retried. Persistent server/network failures can still stop
the build. English family membership is filtered before abstract metadata is read.

Optional year/file settings:

~~~sh
python data/_01_get_patent_citations.py --year-min 1985 --year-max 2025 --mega-file data/patent_test/patent_candidates.pkl
~~~

To use smaller citation requests on a connection that keeps dropping:

~~~sh
python data/_01_get_patent_citations.py --citation-batch-size 2000
~~~

This is a fresh build each time. Old SQLite files and intermediate CSVs are
not used. The final file is replaced only after the build succeeds.
All available positive and hard choices for the selected queries remain in the file; the shared
easy-negative table avoids repeating every easy choice for every query.

**Second, sample locally without MySQL:**

~~~sh
python data/_02_sample_test_patents.py --query-count 1000 --seed 42
python data/_02_sample_test_patents.py --query-count 10000 --seed 42 --output data/patent_test/test_10k.jsonl
~~~

The sampler needs pandas, the candidate file, and the data scripts. It needs
neither .env nor a database connection. The default output is
**data/patent_test/split_test.jsonl**, with one query, five positives and 25
negatives per line. Query texts and candidates are deduplicated. Changing the
count or seed never runs the database extraction again.

To exclude the original training and validation application IDs:

~~~sh
python data/_02_sample_test_patents.py --query-count 1000 --exclude-path /path/to/training.csv --exclude-path /path/to/validation.csv
~~~

These CSVs have headers and numeric application IDs. Exclusions are applied
to queries and every candidate type; eligibility is rechecked afterward.
Without these files, the testset is not verified as held out from training.

Make equivalents are **make build-candidates**, **make sample-data
QUERY_COUNT=10000**, and **make prepare-data** to run both stages. Other
variables are SEED, YEAR_MIN, YEAR_MAX, CITATION_BATCH_SIZE, QUERY_POOL_SIZE,
EASY_POOL_SIZE, POOL_SEED, MEGA_FILE, TEST_PATH and EXCLUDE_PATHS. For example,
use make build-candidates QUERY_POOL_SIZE=100000 or CITATION_BATCH_SIZE=2000.
There is no third preparation script. Running make with no target shows the
available commands. make sample-data checks for the candidate file and never
runs the builder. make prepare-data explicitly runs a fresh build and sampling.

To benchmark a different sampled file, pass the same TEST_PATH to local or
Slurm targets:

~~~sh
make sample-data QUERY_COUNT=10000 TEST_PATH=data/patent_test/test_10k.jsonl
make test-patent TEST_PATH=data/patent_test/test_10k.jsonl
make submit-patent TEST_PATH=data/patent_test/test_10k.jsonl
~~~

Both benchmark readers consume the sampler's UTF-8 JSONL, not the .pkl file.
Model download, evaluation loops and Slurm Make targets require a Bash shell
(for example, Git Bash on Windows). Direct Python preparation commands also
work from PowerShell.

Generated data and credentials are ignored by Git. Check your PATSTAT licence
before distributing generated titles or abstracts.

### Step 2: Download all models

Run:

```sh
make download-pretrained-models
```

This downloads the 15 enabled model entries to `pretrained_models/`. Git LFS is needed for the model weights. The SPECTER2 base and proximity entries have separate base-model downloads, as in the publication benchmark. The proximity adapter is downloaded when that model runs.

### Step 3: Run tests

To run all models locally, one after another:

```sh
make test-patent
```

To submit the model runs as Slurm jobs instead:

```sh
make submit-patent PYTHON=/absolute/path/to/python
squeue --me
```

This submits 15 jobs, one per enabled model entry. Each job runs both CLS and mean pooling. BM25 runs on the node where you call Make. Check that all jobs have finished before generating tables. Edit the Slurm resource settings in `jobs/test_model.sh` for your cluster if needed.

## Results

Results are stored under `output/patent/ranking/`, with `cls/`, `mean/` and `bm25/` subfolders. The evaluator writes an aggregate CSV and a per-query CSV for each model and pooling method.

To generate CSV and LaTeX tables:

```sh
make tables
```

The tables are saved under `output/patent/table/`. They include CLS and mean columns for each metric. BM25 results remain in their separate folder and are not included in the model table, as in the publication benchmark.

## Source Files

The benchmark files come from [cross-corpus_testing](https://github.com/max-planck-innovation-competition/cross-corpus_testing), using the standalone structure and current model settings from [publications-to-publications](https://github.com/max-planck-innovation-competition/publications-to-publications).

- `src/models/reranking_evaluator.py` is copied unchanged.
- `test_model.py`, `test_bm25.py`, `main.py`, model configuration and the Slurm script are copied from the publication repo, with patent wording where needed.
- `generate_benchmark_table.py` keeps the table formatting and calculations; the three SciRepEval datasets and their average are removed.
- `Makefile` keeps the download, local evaluation, Slurm and table commands. Patent preparation replaces the Hugging Face dataset commands.
- The two preparation scripts adapt EP selection, English substitution, citation sampling and text deduplication from `paecter-data`.
- `data/dbutil.py` provides the PATSTAT connection and read-only filtered-ID joins.

The preparation scripts no longer need Stata, Windows data paths, a fixed 2023 PATSTAT database or generation of the full training set. Sampling corrections are commented where they occur. The benchmark metrics and pooling logic are unchanged.
