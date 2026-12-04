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

- One focal EP A1/A2 publication per DOCDB family, from `year_min` through `year_max` in `config.toml`.
- English titles and abstracts, substituting an English family member when needed.
- Five positive patent citations in categories X/Y/I/A, with at least one X/Y/I citation. Four X/Y/I and one A are preferred when available.
- Fifteen easy negatives: patents cited elsewhere, with overlapping CPC sections and a publication year between the query year minus five and the query year.
- Ten hard negatives: patents cited by patents that the query cites.
- No query/self, direct citations or repeated candidates among the negatives.
- Unique query texts, using title plus abstract. Texts are compared after Unicode (NFKC) normalization, ignoring case and whitespace, and a query is skipped if any two of its 31 texts (the query and its 30 candidates) are the same.

Documents are identified by DOCDB family, so every family has a single text, and duplicate checks and blocking compare families. Two members of the same family therefore cannot both be candidates, and a family cited by the query is never a negative. The family's text is its focal EP application if that has an English title and abstract. Otherwise it is the English member chosen by authority order (EP, WO, US, …). This differs from `paecter-data`, which identified documents by application and kept a cited application's own English text.

PaECTER's training and validation patents are excluded, as in `paecter-data`, but by family: every family containing one of their applications is removed from the queries and from every candidate type (see `exclude_paths` below). Without these files, the generated data is **not verified as held out from model training**. New data from a newer PATSTAT edition is not an exact reproduction of the old testset.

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

All other settings are in `config.toml`: the PATSTAT edition, the build and sampling parameters, exclusion files and file paths. The scripts and Makefile take no overrides, so the committed `config.toml` documents how the committed results were produced. Commit changes to it together with new results.

Set `patstat_schema` in `config.toml` to the PATSTAT database to read, for example `patstat_s26`. The build stops if it is empty.

The required tables are TLS201, TLS202, TLS203, TLS211, TLS212, TLS215 and TLS225, with their standard PATSTAT table names. Stage 1 prepares a reusable candidate file for an initial random query pool; the final sample count affects only the local second stage.

The Makefile uses `python` from the active environment, including Conda. If needed, set `PYTHON=/absolute/path/to/python` when running Make. This is the only Make variable you need to set.

## Benchmarking

### Step 1: Build once, then sample locally

There are two scripts: build a candidate file once, then sample locally.
There are no persistent caches or checkpoints.

**First, build one file containing eligible candidate choices and text for the selected query pool:**

~~~sh
python -m pip install -r requirements-data.txt
python data/_01_get_patent_citations.py
~~~

The builder randomly selects **`query_pool_size` potential EP query families
before looking up citations**, using `pool_seed`. Positives and hard negatives
can be patents outside that query sample. Easy-negative candidates are cited
patents from those query sources plus an independent random sample of
`easy_pool_size` EP families drawn from the full eligible-year cohort. This
broader easy pool is sampled, rather than an exhaustive pool of every cited
patent in the cohort. The English text, year, CPC and citation-exclusion rules
still apply.

The initial pool is not guaranteed to yield `query_count` eligible queries. If
necessary, increase `query_pool_size` and rebuild. Set both pool sizes to 0 to
process the full cohort.

The output is `candidates_file`. It contains three
DataFrames, all keyed by DOCDB family ID: query rows with all positive/hard
options and direct-citation exclusions; shared easy-negative possibilities with
their years/CPC sections; and the publication number, English title and abstract
of each family. It also lists the excluded training/validation families.

To exclude the original training and validation applications, list their CSV
files in `config.toml`:

~~~toml
[data]
exclude_paths = ["data/exclusions/training.csv", "data/exclusions/validation.csv"]
~~~

These are the `paecter-data` CSVs (`10_sample/training.csv` and
`validation.csv`), with headers and numeric application IDs in every column.
They are not public, so place them under `data/exclusions/`, which Git ignores.
The builder maps every listed application to its DOCDB family through TLS201 and
prints how many applications it found in the configured PATSTAT edition. The
sampler then removes those families from queries and every candidate type and
rechecks eligibility. Rebuild the candidate file after changing `exclude_paths`.
An empty list disables the exclusion.

The builder filters and deduplicates IDs before joining. Database operations are
SELECT-only. Requested IDs are passed as a JSON parameter and used inside the
SELECT via MySQL 8's JSON_TABLE function; this does not create a database table.
Direct and second-level citation requests contain at most `citation_batch_size`
publication IDs each, also respecting the server's packet limit. These small
requests are buffered before pandas converts their rows, and progress is printed
after every batch. Title, publication-number and CPC lookups are also batched.
Family-member and abstract lookups remain bulk reads, with streamed results, to
avoid repeatedly scanning tables that lack suitable indexes. No personal schema,
staging table or database write permission is required.

Connection-loss errors are retried up to three times, reconnecting and clearing
the invalid transaction before each retry. Only the failed query/batch is read
again; partial rows from a failed attempt are discarded. Completed batches stay
in memory during the run. Ctrl+C and SQL errors such as invalid syntax or missing
permissions are not retried. Persistent server/network failures can still stop
the build. English abstract availability is checked before one text application
per family is chosen and its title and abstract are read.

If the connection keeps dropping, lower `citation_batch_size`, for example to
2000. This does not change the output.

This is a fresh build each time. Old SQLite files and intermediate CSVs are
not used. The final file is replaced only after the build succeeds.
All available positive and hard choices for the selected queries remain in the file; the shared
easy-negative table avoids repeating every easy choice for every query.

**Second, sample locally without MySQL:**

~~~sh
python data/_02_sample_test_patents.py
~~~

The sampler needs pandas, the candidate file, and the data scripts. It needs
neither .env nor a database connection. It writes `test_file` from the
`[testset]` block, with one query, five positives and 25 negatives per line.
Each document has `docdb_family_id`, `publication_number` (the earliest
publication of the application whose text is used), `title` and `abstract`.
Query texts and candidates are deduplicated. Changing `query_count` or `seed`
never runs the database extraction again. Candidate files from before the
switch to family IDs are rejected; rebuild them with make build-candidates.

Make equivalents are **make build-candidates**, **make sample-data** and
**make prepare-data** to run both stages. There is no third preparation script.
Running make with no target shows the available commands. make sample-data
checks for the candidate file and never runs the builder. make prepare-data
explicitly runs a fresh build and sampling.

The benchmark targets read `test_file` from `config.toml` too. To benchmark a
different sample, change `[testset]` and rerun sampling and benchmarking. Result
files are named by model only, so a new run replaces the previous results.
make submit-patent passes the test file to each Slurm job when it is submitted,
so editing `config.toml` afterward does not affect queued jobs.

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

This downloads every enabled model entry to `pretrained_models/`. Git LFS is needed for the model weights. The SPECTER2 base and proximity entries have separate base-model downloads, as in the publication benchmark. The proximity adapter is downloaded when that model runs.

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

This submits one CPU job for BM25 and one GPU job per enabled model entry. Each model job runs both CLS and mean pooling. Check that all jobs have finished before generating tables. Edit the Slurm resource settings in `jobs/test_model.sh` and `jobs/test_bm25.sh` for your cluster if needed.

## Results

Results are stored under `output/ranking/`, with `cls/`, `mean/` and `bm25/` subfolders. The evaluator writes an aggregate CSV and a per-query CSV for each model and pooling method.

To generate CSV and LaTeX tables:

```sh
make tables
```

The tables are saved under `output/table/`. They include CLS and mean columns for each metric. BM25 results remain in their separate folder and are not included in the model table, as in the publication benchmark.

## Source Files

The benchmark files come from [cross-corpus_testing](https://github.com/max-planck-innovation-competition/cross-corpus_testing), using the standalone structure and current model settings from [publications-to-publications](https://github.com/max-planck-innovation-competition/publications-to-publications).

- `src/models/reranking_evaluator.py` is copied unchanged.
- `test_model.py`, `test_bm25.py`, `main.py`, model configuration and the Slurm script are copied from the publication repo, with patent wording where needed.
- `generate_benchmark_table.py` keeps the table formatting and calculations; the three SciRepEval datasets and their average are removed.
- `Makefile` keeps the download, local evaluation, Slurm and table commands. Patent preparation replaces the Hugging Face dataset commands.
- The two preparation scripts adapt EP selection, English substitution, citation sampling and text deduplication from `paecter-data`.
  Documents are identified by DOCDB family instead of application ID.
- `data/dbutil.py` provides the PATSTAT connection and read-only filtered-ID joins.

The preparation scripts no longer need Stata, Windows data paths, a fixed 2023 PATSTAT database or generation of the full training set. Sampling corrections are commented where they occur. The benchmark metrics and pooling logic are unchanged.
