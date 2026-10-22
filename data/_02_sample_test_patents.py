"""Stage 2: read the candidate file and sample a benchmark locally."""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

from config import MEGA_PATH, TEST_PATH


def sample_test_patents(data, query_count, seed=42, excluded=()):
    excluded = set(excluded)
    queries = data["queries"]
    queries = queries[~queries["appln_id"].isin(excluded)].sample(frac=1, random_state=seed)
    easy = data["easy"][~data["easy"]["appln_id"].isin(excluded)]
    documents = data["documents"]
    rng = random.Random(seed)
    pools, seen_texts, samples = {}, set(), []
    for row in queries.itertuples(index=False):
        xyi = [value for value in row.xyi if value not in excluded]
        background = [value for value in row.a if value not in excluded]
        hard = [value for value in row.hard if value not in excluded]
        if not xyi or len(xyi) + len(background) < 5 or len(hard) < 10:
            continue
        title, abstract = documents.loc[row.appln_id, ["title", "abstract"]]
        query_text = title + " " + abstract
        if query_text in seen_texts:
            continue
        # Queries with the same year/CPC sections share one easy-negative pool.
        key = row.publn_year, row.cpc
        if key not in pools:
            mask = easy["earliest_publn_year"].between(row.publn_year - 5, row.publn_year)
            pools[key] = sorted(easy.loc[mask & easy["cpc"].isin(row.cpc), "appln_id"].unique().tolist())
        blocked = set(row.direct) | set(hard) | {row.appln_id}
        pool = pools[key]
        # This many draws guarantees 15 valid choices whenever 15 are available.
        draws = rng.sample(pool, min(len(pool), 15 + len(blocked)))
        easy_choices = [value for value in draws if value not in blocked][:15]
        if len(easy_choices) < 15:
            continue
        n_xyi = min(len(xyi), 4 if background else 5)
        positives = rng.sample(xyi, n_xyi) + rng.sample(background, 5 - n_xyi)
        negatives = easy_choices + rng.sample(hard, 10)
        samples.append((int(row.appln_id), positives, negatives))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mega-file", type=Path, default=MEGA_PATH)
    parser.add_argument("--query-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-path", action="append", default=[])
    parser.add_argument("--output", type=Path, default=TEST_PATH)
    args = parser.parse_args()
    if args.query_count < 1:
        parser.error("--query-count must be positive")
    if args.output.resolve() == args.mega_file.resolve():
        parser.error("--output must differ from --mega-file")
    excluded = set()
    for path in args.exclude_path:
        values = pd.read_csv(path).to_numpy().ravel()
        excluded.update(int(value) for value in values if pd.notna(value))
    if not args.exclude_path:
        print("No training/validation exclusions supplied; this is not a verified held-out testset.")
    data = pd.read_pickle(args.mega_file)
    samples = sample_test_patents(data, args.query_count, args.seed, excluded)
    write_test_data(data["documents"], samples, args.output)
    print(f"Saved {len(samples):,} queries to {args.output}")


if __name__ == "__main__":
    main()
