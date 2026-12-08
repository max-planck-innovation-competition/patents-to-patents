# Models Benchmarking on Patent Citation Data

Benchmarks our embedding models (Pat-SPECTER, PaECTER) against baseline models from Hugging Face (BERT, BERT for Patents, SciBERT, SPECTER/SPECTER2, PatentSBERTa, E5, GTE, BGE, patembed-large, ...) and BM25 on predicting which patents a patent cites.

Each of the 5,000 test cases consists of a randomly drawn EP patent family (query), 5 patents it cites according to PATSTAT (positives), 15 easy negatives and 10 hard negatives. Models rank the 30 candidates by cosine similarity of title + abstract embeddings.

Metrics: RFR (rank of first relevant), MAP, MRR@10, nDCG@10.

The workflow has two parts:

1. **Data preparation**, run locally (needs access to PATSTAT on MySQL).
2. **Benchmark**, run on the MPCDF Raven cluster using Python and SLURM GPU jobs.

All scripts are run from the repository root. Inputs and intermediate files go to `data/` (not committed), all results to `output/`.

## 1. Data preparation

Requirements:

- Python 3.12 with `pip install -r requirements-data.txt` (enough for data preparation; `requirements.txt` also installs the benchmark packages)
- A `.env` file in the repository root (copy `.env.example`), with the connection details of a read-only MySQL account:
  ```
  MYSQL_HOST=
  MYSQL_PORT=3306
  MYSQL_USER=
  MYSQL_PASSWORD=
  ```
- The PATSTAT schema named by `[sql] schema` in `config.toml` (e.g. `patstat_s26`), with tables TLS201, TLS202, TLS203, TLS211, TLS212, TLS215 and TLS225. The scripts only run SELECTs.
- Internet access to Hugging Face on the first run. The first script downloads PaECTER's training and validation data, `training.jsonl` and `validation.jsonl` from the public [PaECTER dataset](https://huggingface.co/datasets/mpi-inno-comp/paecter_dataset), with the publication numbers of every query, positive and negative. `config.toml` pins the dataset commit (`paecter_revision`) and lists the files (`exclude_files`). They are cached in the Hugging Face cache (`~/.cache/huggingface/hub` by default) and reused afterwards. With an empty `exclude_files`, the testset is **not verified as held out from model training**.

Run (or `make prepare-data`):

```sh
python _01_get_patent_citations.py   # PATSTAT: query pool, citations, candidate choices and texts
python _02_sample_test_patents.py    # local, pandas only: sample the test cases
```

| File | Content |
| --- | --- |
| `data/candidates.pkl` | All eligible queries with their positive and hard-negative choices, a shared easy-negative table, the texts, and the excluded families |
| `data/patents_to_patents.jsonl` | **Test data**: one line per query with `query`, `pos`, `neg`, each item having `docdb_family_id`, `publication_number`, `title`, `abstract` |

The first script needs the database and is a full rebuild each time; it replaces its output only when it succeeds. The second needs neither `.env` nor a database, so changing `n_queries` or `seed` only requires rerunning it (`make sample-data`). Rebuild the candidate file after changing `[sql] schema`, the PaECTER exclusion settings in `[datasets]`, or any of the candidate-file settings in `[parameters]` (everything except `n_queries` and `seed`).

All parameters (PATSTAT edition, years, pool sizes, seeds, number of queries) and paths are set in `config.toml`, which the benchmark also reads. None can be passed on the command line, so commit changes to `config.toml` together with the results they produced.

The data preparation is tested with `python -m unittest discover -s tests` (the database is mocked).

### Sampling

The sampling follows the patent procedure in [paecter-data](https://github.com/max-planck-innovation-competition/paecter-data):

- Queries are EP A1/A2 publications, one per DOCDB family, from `year_min` through `year_max`. The first script draws `query_pool_size` of them at random (`pool_seed`) before looking up citations. If fewer than `n_queries` turn out eligible, increase `query_pool_size` and rebuild; 0 uses the full cohort.
- Titles and abstracts are English, taken from an English family member if needed.
- Positives are five cited patents in categories X/Y/I/A, with at least one X/Y/I; four X/Y/I and one A are preferred.
- Easy negatives are patents cited elsewhere, with overlapping CPC sections and published between five years before and the year of the query. They come from the patents cited by the query pool plus `easy_pool_size` randomly drawn EP families.
- Hard negatives are patents cited by the patents the query cites.
- Negatives never include the query or its direct citations, and no candidate repeats.
- Query texts are unique, and a case is skipped if any two of its 31 texts are the same. Texts are compared after Unicode (NFKC) normalization, ignoring case and whitespace.

Unlike `paecter-data`, documents are identified by DOCDB family rather than application. Each family has one text: its focal EP application if that has an English title and abstract, otherwise the English member chosen by authority order (EP, WO, US, ...). Duplicate checks, citation blocking and the exclusion of PaECTER's training and validation data all compare families. For the exclusion, the first script splits each publication number into authority, number and kind code (e.g. `EP1512883A1`), finds it in TLS211 (also without leading zeros, because our MySQL import of PATSTAT lost them for some numbers, e.g. `EP227108A2` next to `EP0227108B1`, while the EPO's files have `0227108`) and excludes the whole DOCDB family; it prints how many numbers it found in the configured PATSTAT edition. The numbers come from PATSTAT 2023, so a few may be missing from a newer edition. New data from a newer PATSTAT edition is not an exact reproduction of the old testset.

If the connection to MySQL keeps dropping, lower `citation_batch_size` (e.g. to 2000); this does not change the output.

Check your PATSTAT license before distributing generated titles or abstracts.

## 2. Setup on MPCDF (once per user)

Log in to Raven:

```sh
ssh -m hmac-sha2-512 ${USERNAME}@gate1.mpcdf.mpg.de
ssh raven
```

To clone via SSH, Raven needs its own SSH key registered with GitHub (once per user). Generate it (Enter accepts the default path, passphrase optional) and print the public key:

```sh
ssh-keygen -t ed25519 -C "${USER}@raven"
cat ~/.ssh/id_ed25519.pub
```

Add it to your personal GitHub profile (not the organisation's settings): profile picture → *Settings → SSH and GPG keys → New SSH key*, choose *Key type: Authentication Key*, and paste the printed line.
The following line confirms that it works:

```sh
ssh -T git@github.com   # "Hi <user>! You've successfully authenticated ..."
```

Then clone the repo:

```sh
cd ~/PROJECTS
git clone git@github.com:max-planck-innovation-competition/patents-to-patents.git
cd patents-to-patents
```

Alternatively, clone via `https://github.com/max-planck-innovation-competition/patents-to-patents.git` and enter a GitHub personal access token (*Settings → Developer settings*) as the password.

Raven only gets what is pushed to GitHub, so commit and push local changes first.

Create the Python environment in `.venv` inside the repo (gitignored):

```sh
module load python-waterboa/2025.06
python3 --version   # 3.13.5
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Download the models into `pretrained_models/` (gitignored) from Hugging Face, with the environment still active:

```sh
module load git-lfs
make download-pretrained-models
```

Models already present are skipped, so after adding a model to `models_config.yaml` the same command fetches only the new one. If a download was interrupted, delete that model's folder and run it again. The SPECTER2 proximity adapter is downloaded when that model runs.

## 3. Benchmark on MPCDF

Upload the test data to MPCDF (the folder does not exist after cloning, so create it first with `mkdir -p ~/PROJECTS/patents-to-patents/data` on Raven):

```sh
export USERNAME=your_username
scp -C -o MACs=hmac-sha2-512 \
    -o ProxyJump=${USERNAME}@gate1.mpcdf.mpg.de \
    ./data/patents_to_patents.jsonl \
    ${USERNAME}@raven.mpcdf.mpg.de:~/PROJECTS/patents-to-patents/data/
```

In every new login, load the Python module and activate the environment before running Make:

```sh
ssh -m hmac-sha2-512 ${USERNAME}@gate1.mpcdf.mpg.de
ssh raven
cd ~/PROJECTS/patents-to-patents
module load python-waterboa/2025.06
source .venv/bin/activate
```

Then submit the jobs. `PYTHON` is passed to the SLURM jobs, so give the environment's Python by its absolute path; no container is needed:

```sh
make test PYTHON="$PWD/.venv/bin/python"   # one SLURM job for BM25 (CPU) and one per model (CLS and mean pooling, GPU)
```

Check the status regularly, and generate the tables once all jobs are done:

```sh
squeue --me        # done when only the header is left (ST: PD = pending, R = running)
sacct -X -S today --format=JobID,JobName%28,State,Elapsed   # all jobs should be COMPLETED
make tables
```

Job logs are in `logs/test_model/`. Each job reads the test-file path from `config.toml` when it starts, so do not change `config.toml` (or pull changes to it) while jobs are queued or running. Adjust the SLURM resources in `jobs/test_model.sh` and `jobs/test_bm25.sh` if needed.

Without SLURM, `make benchmark` runs BM25 and all models one after another on the local machine (Make needs a Bash shell, e.g. Git Bash on Windows).

### Results

| Path | Content |
| --- | --- |
| `output/ranking/{cls,mean,bm25}/` | Per model: aggregate scores (`..._results.csv`) and per-query scores (`..._whole_sample_results.csv`) |
| `output/table/benchmark_results_table.tex` | LaTeX table, CLS and mean pooling (without BM25) |
| `output/table/benchmark_results_table.csv` | Same table as CSV |

Result files are named by model only, so a new run replaces the previous results. The committed results are the published numbers.

## Models

`models_config.yaml` is the single source of truth for the models. Each entry has:

- `huggingface_id`: repository to download from
- `display_name`: name in tables
- `directory_name`: folder in `pretrained_models/` and key in result file names
- optional `normalize` (L2-normalize embeddings), `q_text`/`doc_text` (prefixes for query and candidate texts, e.g. `query: ` and `passage: ` for E5), `adapter` (SPECTER2 + proximity loads `allenai/specter2` on `allenai/specter2_base`) and `enabled`

The order of entries defines the row order of the tables and the order of job submission. After changing the file, regenerate `models.mk` with `make generate-makefile-models`.

PubPaECTER is disabled because it is not on Hugging Face. To include it, place its files in `pretrained_models/pubpaecter/`, set `enabled: true` and regenerate `models.mk`.
