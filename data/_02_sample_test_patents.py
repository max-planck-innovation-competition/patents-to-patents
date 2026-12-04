"""Stage 2: read the candidate file and sample a benchmark locally."""

import json
import random
import unicodedata
from pathlib import Path

import pandas as pd

from config import CANDIDATE_FORMAT, CONFIG_PATH, load_settings


def text_key(title, abstract):
    title = " ".join(unicodedata.normalize("NFKC", title).casefold().split())
    abstract = " ".join(unicodedata.normalize("NFKC", abstract).casefold().split())
    return title, abstract


def sample_test_patents(data, query_count, seed=42, excluded=()):
    excluded = set(excluded)
    queries = data["queries"]
    queries = queries[~queries["docdb_family_id"].isin(excluded)].sample(frac=1, random_state=seed)
    easy = data["easy"][~data["easy"]["docdb_family_id"].isin(excluded)]
    documents = data["documents"]
    rng = random.Random(seed)
    pools, seen_texts, samples = {}, set(), []
    for row in queries.itertuples(index=False):
        xyi = [value for value in row.xyi if value not in excluded]
        background = [value for value in row.a if value not in excluded]
        hard = [value for value in row.hard if value not in excluded]
        if not xyi or len(xyi) + len(background) < 5 or len(hard) < 10:
            continue
        title, abstract = documents.loc[row.docdb_family_id, ["title", "abstract"]]
        query_text = text_key(title, abstract)
        if query_text in seen_texts:
            continue
        # Queries with the same year/CPC sections share one easy-negative pool.
        key = row.publn_year, row.cpc
        if key not in pools:
            mask = easy["earliest_publn_year"].between(row.publn_year - 5, row.publn_year)
            pools[key] = sorted(easy.loc[mask & easy["cpc"].isin(row.cpc), "docdb_family_id"].unique().tolist())
        blocked = set(row.direct) | set(hard) | {row.docdb_family_id}
        pool = pools[key]
        # This many draws guarantees 15 valid choices whenever 15 are available.
        draws = rng.sample(pool, min(len(pool), 15 + len(blocked)))
        easy_choices = [value for value in draws if value not in blocked][:15]
        if len(easy_choices) < 15:
            continue
        n_xyi = min(len(xyi), 4 if background else 5)
        positives = rng.sample(xyi, n_xyi) + rng.sample(background, 5 - n_xyi)
        negatives = easy_choices + rng.sample(hard, 10)
        document_ids = [row.docdb_family_id, *positives, *negatives]
        texts = [text_key(title, abstract) for title, abstract in
                 documents.loc[document_ids, ["title", "abstract"]].itertuples(index=False, name=None)]
        # Skip the whole case if the query or any candidates have the same text.
        if len(set(texts)) != len(texts):
            continue
        samples.append((int(row.docdb_family_id), positives, negatives))
        seen_texts.add(query_text)
        if len(samples) == query_count:
            return sorted(samples)
    raise ValueError(f"Requested {query_count:,} queries, but only {len(samples):,} satisfy all filters")


def write_test_data(documents, samples, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as file:
            for query_id, positives, negatives in samples:
                rows = documents.loc[[query_id, *positives, *negatives]].reset_index().to_dict("records")
                record = {"query": rows[0], "pos": rows[1:6], "neg": rows[6:]}
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)


def main(config_path=CONFIG_PATH):
    config = load_settings(config_path)
    settings, candidates_file = config["testset"], config["data"]["candidates_file"]
    if settings["query_count"] < 1:
        raise ValueError("config.toml: query_count must be positive")
    if settings["test_file"].resolve() == candidates_file.resolve():
        raise ValueError("config.toml: test_file must differ from candidates_file")
    data = pd.read_pickle(candidates_file)
    if not isinstance(data, dict) or data.get("format") != CANDIDATE_FORMAT:
        raise ValueError(f"{candidates_file} was built by an older version of the builder. "
                         "Run make build-candidates again.")
    if not data["excluded"]:
        print("No training/validation exclusions supplied; this is not a verified held-out testset.")
    samples = sample_test_patents(data, settings["query_count"], settings["seed"], data["excluded"])
    write_test_data(data["documents"], samples, settings["test_file"])
    print(f"Saved {len(samples):,} queries to {settings['test_file']}")


if __name__ == "__main__":
    main()
