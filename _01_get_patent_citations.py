"""Stage 1: filter PATSTAT matches and save one candidate file for local sampling."""

import re
from random import Random

import pandas as pd
from dotenv import dotenv_values
from huggingface_hub import hf_hub_download
from sqlalchemy import URL, create_engine

from config import BASE_PATH, CANDIDATE_FORMAT, CONFIG_PATH, load_settings
from dbutil import read_for_ids, read_for_publications, read_sql

ARTIFICIAL = 900_000_000
AUTHORITY_ORDER = ["EP", "WO", "US", "GB", "CA", "AU", "DE", "CN", "TW", "KR", "FR", "JP"]
PUBLICATION_NUMBER = re.compile(r"([A-Z]{2})(\S+?)([A-Z][0-9]?)")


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


def choose_family_texts(connection, schema, families, preferred=()):
    """Choose one English title/abstract source application per DOCDB family."""
    members = read_for_ids(connection, f"""
        SELECT a.appln_id, a.docdb_family_id, a.appln_auth
        FROM {{ids}} r JOIN {schema}.tls201_appln a ON a.docdb_family_id=r.id
    """, families, "Reading family members")
    abstracts = read_for_ids(connection, f"""
        SELECT b.appln_id
        FROM {{ids}} r JOIN {schema}.tls203_appln_abstr b ON b.appln_id=r.id
        WHERE b.appln_abstract_lg='en' AND TRIM(b.appln_abstract)<>''
    """, members["appln_id"], "Reading English abstract availability")
    english = members[members["appln_id"].isin(set(abstracts["appln_id"]))].copy()
    english["priority"] = english["appln_auth"].map(
        {authority: i for i, authority in enumerate(AUTHORITY_ORDER)}).fillna(len(AUTHORITY_ORDER))
    english.loc[english["appln_id"].isin(set(preferred)), "priority"] = -1
    best = english.sort_values(["priority", "appln_id"]).drop_duplicates("docdb_family_id")
    # Keep the established preference: select the abstract, then check its title.
    titles = read_for_ids(connection, f"""
        SELECT t.appln_id, t.appln_title AS title
        FROM {{ids}} r JOIN {schema}.tls202_appln_title t ON t.appln_id=r.id
        WHERE t.appln_title_lg='en' AND TRIM(t.appln_title)<>''
    """, best["appln_id"], "Reading chosen English titles", batch_size=50000).drop_duplicates("appln_id")
    titles = titles[titles["title"].str.strip().ne("")]
    return best.merge(titles, on="appln_id")[["docdb_family_id", "appln_id", "title"]]


def prepare_matches(ep, direct, indirect, usable):
    """Link query families to cited and second-level families that are usable as candidates."""
    usable = set(usable)
    population = ep.merge(direct, on="pat_publn_id")
    mask = (population["docdb_family_id"].isin(usable)
            & population["cited_family_id"].isin(usable)
            & population["docdb_family_id"].ne(population["cited_family_id"]))
    population = population[mask]
    # Deduplicate families
    keys = ["docdb_family_id", "publn_year", "cited_family_id"]
    population = population.groupby(keys)[["XYI", "A"]].max().reset_index()
    population.loc[population["XYI"].eq(1), "A"] = 0

    # Get earliest publication year
    easy = direct[direct["cited_family_id"].isin(usable)].groupby("cited_family_id")["earliest_publn_year"].min()
    easy = easy.dropna().rename_axis("docdb_family_id").reset_index()

    # Filter and deduplicate
    positives = population[population["XYI"].eq(1) | population["A"].eq(1)]
    counts = positives.groupby("docdb_family_id")["XYI"].agg(["size", "sum"])
    eligible = counts.index[(counts["size"] >= 5) & (counts["sum"] > 0)]
    population = population[population["docdb_family_id"].isin(eligible)]
    links = (ep.loc[ep["docdb_family_id"].isin(eligible), ["docdb_family_id", "pat_publn_id"]]
               .merge( direct[["pat_publn_id", "cited_pat_publn_id"]].drop_duplicates(), on="pat_publn_id"))
    indirect = indirect[indirect["indirect_family_id"].isin(usable)]
    hard = links.merge(indirect, on="cited_pat_publn_id")
    hard = hard[["docdb_family_id", "indirect_family_id"]].astype("int64").drop_duplicates()
    blocked = population[["docdb_family_id", "cited_family_id"]].astype("int64")
    blocked = blocked.rename(columns={"cited_family_id": "indirect_family_id"})
    hard = hard.merge(blocked, how="left", indicator=True)
    hard = hard[hard["_merge"].eq("left_only") & hard["docdb_family_id"].ne(hard["indirect_family_id"])]
    return population, easy, hard[["docdb_family_id", "indirect_family_id"]]


def make_queries(population, easy, hard, cpc, documents):
    """One row per query family, with all positive/hard choices; easy choices stay shared."""
    available = set(documents.index)
    sections = cpc.groupby("docdb_family_id")["cpc"].agg(lambda values: tuple(sorted(set(values))))
    queries = population[["docdb_family_id", "publn_year"]].drop_duplicates("docdb_family_id")
    queries = queries[queries["docdb_family_id"].isin(available)].copy()
    queries["cpc"] = queries["docdb_family_id"].map(sections)
    usable = population[population["cited_family_id"].isin(available)]
    choices = {
        "xyi": usable[usable["XYI"].eq(1)].groupby("docdb_family_id")["cited_family_id"].agg(tuple),
        "a": usable[usable["A"].eq(1)].groupby("docdb_family_id")["cited_family_id"].agg(tuple),
        "direct": population.groupby("docdb_family_id")["cited_family_id"].agg(tuple),
        "hard": hard[hard["indirect_family_id"].isin(available)].groupby("docdb_family_id")["indirect_family_id"].agg(tuple),
    }
    for name, options in choices.items():
        queries[name] = queries["docdb_family_id"].map(options).apply(
            lambda value: value if isinstance(value, tuple) else ())
    queries = queries.dropna(subset=["cpc"])
    queries = queries[(queries["xyi"].map(len) > 0)
                      & (queries["xyi"].map(len) + queries["a"].map(len) >= 5)
                      & (queries["hard"].map(len) >= 10)]
    # Check easy-negative availability once per shared year/CPC condition.
    eligible = []
    for (year, sections), group in queries.groupby(["publn_year", "cpc"], sort=False):
        pool = set(easy.loc[easy["earliest_publn_year"].between(year - 5, year)
                            & easy["cpc"].isin(sections), "docdb_family_id"])
        for row in group.itertuples(index=False):
            blocked = set(row.direct) | set(row.hard) | {row.docdb_family_id}
            if len(pool) - sum(candidate in pool for candidate in blocked) >= 15:
                eligible.append(row.docdb_family_id)
    return queries[queries["docdb_family_id"].isin(eligible)].sort_values("docdb_family_id")


def earliest_publication_numbers(publications):
    """Format each application's earliest publication as authority + number + kind."""
    publications = publications.sort_values(["publn_date", "pat_publn_id"]).drop_duplicates("appln_id")
    number = (publications["publn_auth"].str.strip()
              + publications["publn_nr"].str.strip()
              + publications["publn_kind"].str.strip())
    return pd.DataFrame({"appln_id": publications["appln_id"], "publication_number": number})


def read_exclusions(dataset, revision, files):
    """Publication numbers in PaECTER's training/validation files at the pinned dataset commit."""
    numbers = set()
    for file in files:
        # Downloaded on the first run, then read from the Hugging Face cache.
        path = hf_hub_download(dataset, file, repo_type="dataset", revision=revision)
        numbers.update(pd.read_json(path, lines=True, dtype=str).to_numpy().ravel())
    return numbers


def get_excluded_families(connection, schema, numbers):
    """Map the excluded publication numbers to their DOCDB families."""
    if not numbers:
        print("No training/validation exclusions supplied; this is not a verified held-out testset.")
        return []
    parsed = [match.groups() for match in map(PUBLICATION_NUMBER.fullmatch, numbers) if match]
    # Our MySQL import of PATSTAT lost the leading zeros of some numbers (EP227108A2 next to
    # EP0227108B1; the EPO's raw files have 0227108), so try both spellings.
    spellings = lambda auth, nr, kind: {(auth, nr, kind), (auth, nr.lstrip("0") or nr, kind)}
    keys = {key for number in parsed for key in spellings(*number)}
    # The TLS211 columns' own collation: avoids a collation mix and keeps their index usable.
    found = read_for_publications(connection, f"""
        SELECT r.auth, r.nr, r.kind, a.docdb_family_id
        FROM {{ids}} r
        JOIN {schema}.tls211_pat_publn p ON p.publn_auth=r.auth COLLATE utf8mb4_unicode_ci
            AND p.publn_nr=r.nr COLLATE utf8mb4_unicode_ci AND p.publn_kind=r.kind COLLATE utf8mb4_unicode_ci
        JOIN {schema}.tls201_appln a ON a.appln_id=p.appln_id
    """, keys, "Reading families of excluded publications", batch_size=50000)
    families = sorted({int(value) for value in found["docdb_family_id"]})
    found_keys = set(found[["auth", "nr", "kind"]].itertuples(index=False, name=None))
    matched = sum(bool(spellings(*number) & found_keys) for number in parsed)
    print(f"Excluding {len(families):,} families of {matched:,}/{len(numbers):,} training/validation "
          "publication numbers found in PATSTAT", flush=True)
    if not families:
        raise ValueError("None of the excluded publication numbers were found in PATSTAT")
    return families


if __name__ == "__main__":
    config = load_settings(CONFIG_PATH)
    settings, sql, datasets = config["parameters"], config["sql"], config["datasets"]
    if not 1 <= settings["year_min"] <= settings["year_max"] < 9999:
        raise ValueError("config.toml: require 1 <= year_min <= year_max < 9999")
    if sql["citation_batch_size"] < 1:
        raise ValueError("config.toml: citation_batch_size must be positive")
    if settings["query_pool_size"] < 0 or settings["easy_pool_size"] < 0:
        raise ValueError("config.toml: query_pool_size and easy_pool_size must be nonnegative (0 means all)")
    schema = sql["schema"]
    print(f"Using PATSTAT database: {schema}", flush=True)
    excluded_numbers = read_exclusions(datasets["paecter_dataset"], datasets["paecter_revision"],
                                       datasets["exclude_files"])
    credentials = dotenv_values(BASE_PATH / ".env")
    url = URL.create("mysql+pymysql", username=credentials["MYSQL_USER"],
                     password=credentials["MYSQL_PASSWORD"], host=credentials["MYSQL_HOST"],
                     port=int(credentials["MYSQL_PORT"]))
    engine = create_engine(url, connect_args={"connect_timeout": 15},
                           isolation_level="AUTOCOMMIT", pool_pre_ping=True)
    with engine.connect() as connection:
        excluded = get_excluded_families(connection, schema, excluded_numbers)
        print("Reading EP A1/A2 publications", flush=True)
        ep = get_ep_patents(connection, schema, settings["year_min"], settings["year_max"])
        total_families = len(ep)
        ep, citation_ids = select_ep_pools(ep, settings["query_pool_size"], settings["easy_pool_size"],
                                           settings["pool_seed"])
        print(f"Selected {len(ep):,}/{total_families:,} potential query families "
              f"(pool seed {settings['pool_seed']}); {len(citation_ids):,} citation sources "
              "including the independent easy-negative source sample", flush=True)
        direct = read_for_ids(connection, f"""
            SELECT c.pat_publn_id, c.cited_pat_publn_id,
                   a.docdb_family_id AS cited_family_id, YEAR(a.earliest_publn_date) AS earliest_publn_year,
                   COALESCE(MAX(UPPER(k.citn_categ) REGEXP '[XYI]'), 0) AS XYI,
                   COALESCE(MAX(UPPER(k.citn_categ) LIKE '%A%'), 0) AS A
            FROM {{ids}} r JOIN {schema}.tls212_citation c ON c.pat_publn_id=r.id
            LEFT JOIN {schema}.tls215_citn_categ k ON k.pat_publn_id=c.pat_publn_id
                AND k.citn_replenished=c.citn_replenished AND k.citn_id=c.citn_id
            JOIN {schema}.tls211_pat_publn p ON p.pat_publn_id=c.cited_pat_publn_id
            JOIN {schema}.tls201_appln a ON a.appln_id=p.appln_id
            WHERE c.cited_pat_publn_id>0 AND c.cited_pat_publn_id<{ARTIFICIAL}
            GROUP BY c.pat_publn_id,c.cited_pat_publn_id,a.docdb_family_id,YEAR(a.earliest_publn_date)
        """, citation_ids, "Reading direct citations", batch_size=sql["citation_batch_size"])
        # Cheap early rejection; recheck after text selection.
        positives = direct[direct["XYI"].eq(1) | direct["A"].eq(1)]
        counts = positives.groupby("pat_publn_id").agg(n=("cited_family_id", "nunique"), xyi=("XYI", "max"))
        ep = ep[ep["pat_publn_id"].isin(counts.index[(counts["n"] >= 5) & counts["xyi"].eq(1)])]
        if ep.empty:
            raise ValueError("No EP publications have five possible positives and an X/Y/I citation")
        print(f"Keeping {len(ep):,} EP publications with five possible positives "
              "and an X/Y/I citation before second-level lookup", flush=True)
        indirect = read_for_ids(connection, f"""
            SELECT DISTINCT c.pat_publn_id AS cited_pat_publn_id, a.docdb_family_id AS indirect_family_id
            FROM {{ids}} r JOIN {schema}.tls212_citation c ON c.pat_publn_id=r.id
            JOIN {schema}.tls211_pat_publn p ON p.pat_publn_id=c.cited_pat_publn_id
            JOIN {schema}.tls201_appln a ON a.appln_id=p.appln_id
            WHERE c.cited_pat_publn_id>0 AND c.cited_pat_publn_id<{ARTIFICIAL}
        """, direct.loc[direct["pat_publn_id"].isin(ep["pat_publn_id"]), "cited_pat_publn_id"],
           "Reading second-level citations", batch_size=sql["citation_batch_size"])
        families = set(ep["docdb_family_id"]) | set(direct["cited_family_id"]) | set(indirect["indirect_family_id"])
        texts = choose_family_texts(connection, schema, families, ep["appln_id"])
        population, easy, hard = prepare_matches(ep, direct, indirect, texts["docdb_family_id"])
        cpc = read_for_ids(connection, f"""
            SELECT DISTINCT c.docdb_family_id, LEFT(c.cpc_class_symbol,1) AS cpc
            FROM {{ids}} r JOIN {schema}.tls225_docdb_fam_cpc c ON c.docdb_family_id=r.id
        """, set(population["docdb_family_id"]) | set(easy["docdb_family_id"]),
           "Reading CPC sections", batch_size=50000)
        cpc = cpc.dropna().drop_duplicates()
        easy = easy[easy["earliest_publn_year"].between(settings["year_min"] - 5, settings["year_max"])].merge(cpc, on="docdb_family_id")
        easy = easy[["docdb_family_id", "earliest_publn_year", "cpc"]].drop_duplicates()
        needed = set(population["docdb_family_id"]) | set(easy["docdb_family_id"]) | set(hard["indirect_family_id"])
        needed |= set(population.loc[population["XYI"].eq(1) | population["A"].eq(1), "cited_family_id"])
        texts = texts[texts["docdb_family_id"].isin(needed)]
        abstracts = read_for_ids(connection, f"""
            SELECT b.appln_id, b.appln_abstract AS abstract
            FROM {{ids}} r JOIN {schema}.tls203_appln_abstr b ON b.appln_id=r.id
            WHERE b.appln_abstract_lg='en' AND TRIM(b.appln_abstract)<>''
        """, texts["appln_id"], "Reading English text")
        publications = read_for_ids(connection, f"""
            SELECT p.appln_id, p.pat_publn_id, p.publn_date, p.publn_auth, p.publn_nr, p.publn_kind
            FROM {{ids}} r JOIN {schema}.tls211_pat_publn p ON p.appln_id=r.id
            WHERE p.pat_publn_id>0 AND p.pat_publn_id<{ARTIFICIAL}
        """, texts["appln_id"], "Reading publication numbers", batch_size=50000)
    documents = (texts.merge(abstracts.drop_duplicates("appln_id"), on="appln_id")
                      .merge(earliest_publication_numbers(publications), on="appln_id")
                      .dropna().drop_duplicates("docdb_family_id"))
    documents = documents[documents["abstract"].str.strip().ne("")]
    documents = documents.set_index("docdb_family_id")[["publication_number", "title", "abstract"]].sort_index()
    easy = easy[easy["docdb_family_id"].isin(documents.index)]
    queries = make_queries(population, easy, hard, cpc, documents)
    if queries.empty:
        raise ValueError("No queries satisfy the five-positive and 25-negative requirements")
    queries["docdb_family_id"] = queries["docdb_family_id"].astype("int64")
    queries["publn_year"] = queries["publn_year"].astype("int16")
    easy["earliest_publn_year"] = easy["earliest_publn_year"].astype("int16")
    easy["cpc"] = easy["cpc"].astype("category")
    # Exclusions are applied while sampling, so all eligible options stay in the file.
    data = {"format": CANDIDATE_FORMAT, "queries": queries, "easy": easy, "documents": documents,
            "excluded": excluded, "patstat_schema": schema}
    output = config["directories"]["candidates_file"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    pd.to_pickle(data, temporary)
    temporary.replace(output)
    print(f"Saved {len(queries):,} eligible queries and {len(documents):,} documents to {output}")
    print("If you need more eligible queries, raise query_pool_size in config.toml and rebuild. "
          "The initial pool size is before eligibility filtering.", flush=True)
