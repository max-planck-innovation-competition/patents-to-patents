"""Stage 1: filter PATSTAT matches and save one candidate file for local sampling."""
import argparse
from datetime import date
from pathlib import Path
from random import Random

import pandas as pd

from config import MEGA_PATH
from dbutil import get_connection, get_schema, read_for_ids, read_sql

ARTIFICIAL = 900_000_000
AUTHORITY_ORDER = ["EP", "WO", "US", "GB", "CA", "AU", "DE", "CN", "TW", "KR", "FR", "JP"]


def get_ep_patents(connection, schema, year_min, year_max):
    patents = read_sql(f"""
        SELECT p.appln_id, p.pat_publn_id, a.docdb_family_id,
               YEAR(a.earliest_publn_date) AS publn_year
        FROM {schema}.tls211_pat_publn p
        JOIN {schema}.tls201_appln a ON a.appln_id=p.appln_id
        WHERE p.publn_auth='EP' AND p.publn_kind IN ('A1','A2')
          AND p.pat_publn_id>0 AND p.pat_publn_id<{ARTIFICIAL}
          AND a.earliest_publn_date<:cutoff
    """, connection, params={"cutoff": f"{year_max + 1:04d}-01-01"}, label="Reading EP publications")
    # Choose the family representative before applying the lower year bound.
    patents = patents.sort_values(["publn_year", "pat_publn_id"]).drop_duplicates("docdb_family_id")
    return patents[patents["publn_year"].between(year_min, year_max)]


def select_ep_pools(ep, query_pool_size=50000, easy_pool_size=50000, seed=42):
    """Limit focal families; draw easy-negative sources independently from all EPs."""
    if query_pool_size < 0 or easy_pool_size < 0:
        raise ValueError("Pool sizes must be nonnegative (0 means all families)")

    def sample(size, sample_seed):
        if size == 0 or size >= len(ep):
            return ep.copy()
        positions = Random(sample_seed).sample(range(len(ep)), size)
        return ep.iloc[positions].copy()

    queries = sample(query_pool_size, seed)
    easy_sources = sample(easy_pool_size, seed + 1)
    citation_ids = pd.concat([queries["pat_publn_id"], easy_sources["pat_publn_id"]]).drop_duplicates()
    return queries, citation_ids


def get_english_substitutes(connection, schema, application_ids):
    """Filter family membership first, then read abstract metadata in one join."""
    sources = read_for_ids(connection, f"""
        SELECT a.appln_id, a.docdb_family_id, a.appln_auth
        FROM {{ids}} r JOIN {schema}.tls201_appln a ON a.appln_id=r.id
    """, application_ids, "Reading source applications", batch_size=50000)
    members = read_for_ids(connection, f"""
        SELECT a.appln_id, a.docdb_family_id, a.appln_auth
        FROM {{ids}} r JOIN {schema}.tls201_appln a ON a.docdb_family_id=r.id
    """, sources["docdb_family_id"], "Reading family members")
    abstracts = read_for_ids(connection, f"""
        SELECT b.appln_id, b.appln_abstract_lg AS abstract_lg
        FROM {{ids}} r JOIN {schema}.tls203_appln_abstr b ON b.appln_id=r.id
        WHERE TRIM(b.appln_abstract)<>''
    """, set(sources["appln_id"]) | set(members["appln_id"]), "Reading abstract availability")
    abstracts = abstracts.drop_duplicates("appln_id")
    sources = sources.merge(abstracts, on="appln_id")
    english = members.merge(abstracts[abstracts["abstract_lg"].eq("en")], on="appln_id")
    english["priority"] = english["appln_auth"].map(
        {authority: i for i, authority in enumerate(AUTHORITY_ORDER)}).fillna(len(AUTHORITY_ORDER))
    best = english.sort_values(["priority", "appln_id"]).drop_duplicates("docdb_family_id")
    substitutes = sources["docdb_family_id"].map(best.set_index("docdb_family_id")["appln_id"])
    own = sources["abstract_lg"].eq("en") & sources["appln_auth"].isin(["EP", "WO", "US"])
    substitutes = substitutes.where(~own, sources["appln_id"])
    # Keep the established preference: select the abstract, then check its title.
    titles = read_for_ids(connection, f"""
        SELECT t.appln_id, t.appln_title AS title
        FROM {{ids}} r JOIN {schema}.tls202_appln_title t ON t.appln_id=r.id
        WHERE t.appln_title_lg='en' AND TRIM(t.appln_title)<>''
    """, substitutes.dropna(), "Reading chosen English titles", batch_size=50000).drop_duplicates("appln_id")
    titles = titles[titles["title"].str.strip().ne("")]
    usable = substitutes.isin(titles["appln_id"])
    mapping = dict(zip(sources.loc[usable, "appln_id"], substitutes[usable].astype("int64")))
    return mapping, titles


def prepare_matches(ep, direct, indirect, english):
    population = ep.merge(direct, on="pat_publn_id")
    population["appln_id"] = population["appln_id"].map(english)
    population["appln_id_cited"] = population["appln_id_cited"].map(english)
    population = population.dropna(subset=["appln_id", "appln_id_cited"])
    population[["appln_id", "appln_id_cited"]] = population[["appln_id", "appln_id_cited"]].astype("int64")
    population = population[population["appln_id"].ne(population["appln_id_cited"])]
    flags = population.groupby(["appln_id", "appln_id_cited"])[["XYI", "A"]].max().reset_index()
    population = population[["appln_id", "docdb_family_id", "publn_year"]].drop_duplicates().merge(flags, on="appln_id")
    population.loc[population["XYI"].eq(1), "A"] = 0

    easy = direct[["appln_id_cited", "cited_family_id", "earliest_publn_year"]].drop_duplicates().copy()
    easy["appln_id"] = easy["appln_id_cited"].map(english)
    easy = easy.dropna(subset=["appln_id", "earliest_publn_year"]).rename(columns={"cited_family_id": "docdb_family_id"})
    easy["appln_id"] = easy["appln_id"].astype("int64")
    easy = easy[["appln_id", "docdb_family_id", "earliest_publn_year"]].drop_duplicates()

    # Filter and deduplicate both sides before the potentially large hard-negative join.
    positives = population[population["XYI"].eq(1) | population["A"].eq(1)]
    counts = positives.groupby("appln_id")["XYI"].agg(["size", "sum"])
    eligible = counts.index[(counts["size"] >= 5) & (counts["sum"] > 0)]
    population = population[population["appln_id"].isin(eligible)]
    links = ep[["appln_id", "pat_publn_id"]].copy()
    links["appln_id"] = links["appln_id"].map(english)
    links = links[links["appln_id"].isin(eligible)].merge(
        direct[["pat_publn_id", "cited_pat_publn_id"]].drop_duplicates(), on="pat_publn_id")
    indirect = indirect.copy()
    indirect["appln_id_indirect"] = indirect["appln_id_indirect"].map(english)
    indirect = indirect.dropna(subset=["appln_id_indirect"]).drop_duplicates()
    hard = links.merge(indirect, on="cited_pat_publn_id")
    hard = hard[["appln_id", "appln_id_indirect"]].astype("int64").drop_duplicates()
    blocked = population[["appln_id", "appln_id_cited"]].rename(columns={"appln_id_cited": "appln_id_indirect"})
    hard = hard.merge(blocked, how="left", indicator=True)
    hard = hard[hard["_merge"].eq("left_only") & hard["appln_id"].ne(hard["appln_id_indirect"])]
    return population, easy, hard[["appln_id", "appln_id_indirect"]]


def make_queries(population, easy, hard, cpc, documents):
    """One row per query, with all positive/hard choices; easy choices stay shared."""
    available = set(documents.index)
    sections = cpc.groupby("docdb_family_id")["cpc"].agg(lambda values: tuple(sorted(set(values))))
    queries = population[["appln_id", "docdb_family_id", "publn_year"]].drop_duplicates("appln_id")
    queries = queries[queries["appln_id"].isin(available)].copy()
    queries["cpc"] = queries["docdb_family_id"].map(sections)
    usable = population[population["appln_id_cited"].isin(available)]
    choices = {
        "xyi": usable[usable["XYI"].eq(1)].groupby("appln_id")["appln_id_cited"].agg(tuple),
        "a": usable[usable["A"].eq(1)].groupby("appln_id")["appln_id_cited"].agg(tuple),
        "direct": population.groupby("appln_id")["appln_id_cited"].agg(tuple),
        "hard": hard[hard["appln_id_indirect"].isin(available)].groupby("appln_id")["appln_id_indirect"].agg(tuple),
    }
    for name, options in choices.items():
        queries[name] = queries["appln_id"].map(options).apply(lambda value: value if isinstance(value, tuple) else ())
    queries = queries.dropna(subset=["cpc"])
    queries = queries[(queries["xyi"].map(len) > 0)
                      & (queries["xyi"].map(len) + queries["a"].map(len) >= 5)
                      & (queries["hard"].map(len) >= 10)]
    # Check easy-negative availability once per shared year/CPC condition.
    eligible = []
    for (year, sections), group in queries.groupby(["publn_year", "cpc"], sort=False):
        pool = set(easy.loc[easy["earliest_publn_year"].between(year - 5, year)
                            & easy["cpc"].isin(sections), "appln_id"])
        for row in group.itertuples(index=False):
            blocked = set(row.direct) | set(row.hard) | {row.appln_id}
            if len(pool) - sum(candidate in pool for candidate in blocked) >= 15:
                eligible.append(row.appln_id)
    return queries[queries["appln_id"].isin(eligible)].sort_values("appln_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year-min", type=int, default=1985)
    parser.add_argument("--year-max", type=int, default=date.today().year - 1)
    parser.add_argument("--mega-file", type=Path, default=MEGA_PATH)
    parser.add_argument("--citation-batch-size", type=int, default=10000,
                        help="Maximum publication IDs per citation query (default: 10000)")
    parser.add_argument("--query-pool-size", type=int, default=50000,
                        help="Random potential query families before citation lookup (0: all; default: 50000)")
    parser.add_argument("--easy-pool-size", type=int, default=50000,
                        help="Independent EP family sample supplying easy candidates (0: all; default: 50000)")
    parser.add_argument("--pool-seed", type=int, default=42,
                        help="Seed for initial query/easy-source sampling (default: 42)")
    args = parser.parse_args()
    if not 1 <= args.year_min <= args.year_max < 9999:
        parser.error("Require 1 <= year-min <= year-max < 9999")
    if args.citation_batch_size < 1:
        parser.error("citation-batch-size must be positive")
    if args.query_pool_size < 0 or args.easy_pool_size < 0:
        parser.error("query-pool-size and easy-pool-size must be nonnegative (0 means all)")
    with get_connection() as connection:
        schema = get_schema(connection)
        print("Reading EP A1/A2 publications", flush=True)
        ep = get_ep_patents(connection, schema, args.year_min, args.year_max)
        total_families = len(ep)
        ep, citation_ids = select_ep_pools(ep, args.query_pool_size, args.easy_pool_size, args.pool_seed)
        print(f"Selected {len(ep):,}/{total_families:,} potential query families "
              f"(pool seed {args.pool_seed}); {len(citation_ids):,} citation sources "
              "including the independent easy-negative source sample", flush=True)
        direct = read_for_ids(connection, f"""
            SELECT c.pat_publn_id, c.cited_pat_publn_id, p.appln_id AS appln_id_cited,
                   a.docdb_family_id AS cited_family_id, YEAR(a.earliest_publn_date) AS earliest_publn_year,
                   COALESCE(MAX(UPPER(k.citn_categ) REGEXP '[XYI]'), 0) AS XYI,
                   COALESCE(MAX(UPPER(k.citn_categ) LIKE '%A%'), 0) AS A
            FROM {{ids}} r JOIN {schema}.tls212_citation c ON c.pat_publn_id=r.id
            LEFT JOIN {schema}.tls215_citn_categ k ON k.pat_publn_id=c.pat_publn_id
                AND k.citn_replenished=c.citn_replenished AND k.citn_id=c.citn_id
            JOIN {schema}.tls211_pat_publn p ON p.pat_publn_id=c.cited_pat_publn_id
            JOIN {schema}.tls201_appln a ON a.appln_id=p.appln_id
            WHERE c.cited_pat_publn_id>0 AND c.cited_pat_publn_id<{ARTIFICIAL}
            GROUP BY c.pat_publn_id,c.cited_pat_publn_id,p.appln_id,a.docdb_family_id,YEAR(a.earliest_publn_date)
        """, citation_ids, "Reading direct citations", batch_size=args.citation_batch_size)
        # Cheap early rejection; recheck after substitution and deduplication.
        positives = direct[direct["XYI"].eq(1) | direct["A"].eq(1)]
        counts = positives.groupby("pat_publn_id").agg(n=("appln_id_cited", "nunique"), xyi=("XYI", "max"))
        ep = ep[ep["pat_publn_id"].isin(counts.index[(counts["n"] >= 5) & counts["xyi"].eq(1)])]
        if ep.empty:
            raise ValueError("No EP publications have five possible positives and an X/Y/I citation")
        print(f"Keeping {len(ep):,} EP publications with five possible positives "
              "and an X/Y/I citation before second-level lookup", flush=True)
        indirect = read_for_ids(connection, f"""
            SELECT DISTINCT c.pat_publn_id AS cited_pat_publn_id, p.appln_id AS appln_id_indirect
            FROM {{ids}} r JOIN {schema}.tls212_citation c ON c.pat_publn_id=r.id
            JOIN {schema}.tls211_pat_publn p ON p.pat_publn_id=c.cited_pat_publn_id
            WHERE c.cited_pat_publn_id>0 AND c.cited_pat_publn_id<{ARTIFICIAL}
        """, direct.loc[direct["pat_publn_id"].isin(ep["pat_publn_id"]), "cited_pat_publn_id"],
           "Reading second-level citations", batch_size=args.citation_batch_size)
        source_ids = set(ep["appln_id"]) | set(direct["appln_id_cited"]) | set(indirect["appln_id_indirect"])
        english, titles = get_english_substitutes(connection, schema, source_ids)
        population, easy, hard = prepare_matches(ep, direct, indirect, english)
        cpc = read_for_ids(connection, f"""
            SELECT DISTINCT c.docdb_family_id, LEFT(c.cpc_class_symbol,1) AS cpc
            FROM {{ids}} r JOIN {schema}.tls225_docdb_fam_cpc c ON c.docdb_family_id=r.id
        """, set(population["docdb_family_id"]) | set(easy["docdb_family_id"]),
           "Reading CPC sections", batch_size=50000)
        cpc = cpc.dropna().drop_duplicates()
        easy = easy[easy["earliest_publn_year"].between(args.year_min - 5, args.year_max)].merge(cpc, on="docdb_family_id")
        easy = easy[["appln_id", "earliest_publn_year", "cpc"]].drop_duplicates()
        ids = set(population["appln_id"]) | set(easy["appln_id"]) | set(hard["appln_id_indirect"])
        ids |= set(population.loc[population["XYI"].eq(1) | population["A"].eq(1), "appln_id_cited"])
        abstracts = read_for_ids(connection, f"""
            SELECT b.appln_id, b.appln_abstract AS abstract
            FROM {{ids}} r JOIN {schema}.tls203_appln_abstr b ON b.appln_id=r.id
            WHERE b.appln_abstract_lg='en' AND TRIM(b.appln_abstract)<>''
        """, ids, "Reading English text")
    documents = titles.merge(abstracts, on="appln_id").dropna().drop_duplicates("appln_id")
    documents = documents[documents["abstract"].str.strip().ne("")].set_index("appln_id").sort_index()
    easy = easy[easy["appln_id"].isin(documents.index)]
    queries = make_queries(population, easy, hard, cpc, documents)
    if queries.empty:
        raise ValueError("No queries satisfy the five-positive and 25-negative requirements")
    for name in ("appln_id", "docdb_family_id"):
        queries[name] = queries[name].astype("int64")
    queries["publn_year"] = queries["publn_year"].astype("int16")
    easy["earliest_publn_year"] = easy["earliest_publn_year"].astype("int16")
    easy["cpc"] = easy["cpc"].astype("category")
    data = {"queries": queries, "easy": easy, "documents": documents, "patstat_schema": schema}
    args.mega_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.mega_file.with_name(args.mega_file.name + ".tmp")
    pd.to_pickle(data, temporary)
    temporary.replace(args.mega_file)
    print(f"Saved {len(queries):,} eligible queries and {len(documents):,} documents to {args.mega_file}")
    print("If you need more eligible queries, rebuild with a larger --query-pool-size. "
          "The initial pool size is before eligibility filtering.", flush=True)


if __name__ == "__main__":
    main()
