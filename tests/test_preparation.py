"""Checks for the simple candidate-file builder and local sampler."""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(DATA))


def load(name):
    spec = importlib.util.spec_from_file_location(name, DATA / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load("_01_get_patent_citations")
sampler = load("_02_sample_test_patents")

# All IDs below are DOCDB families unless named appln_id or pat_publn_id.
QUERY_CITED = range(110, 116)
OTHER_CITED = range(120, 126)
EASY_CITED = range(300, 340)
HARD = range(400, 415)
USABLE = {10, 20, *QUERY_CITED, *OTHER_CITED, *EASY_CITED, *HARD}


def write_config(directory, schema="test", exclude_paths=()):
    """Write a config.toml with absolute paths inside a temporary directory."""
    directory = Path(directory)
    candidates, test = (directory / "nested" / "candidates.pkl").as_posix(), (directory / "test.jsonl").as_posix()
    excludes = json.dumps([Path(path).as_posix() for path in exclude_paths])
    path = directory / "config.toml"
    path.write_text(f"""
[data]
patstat_schema = "{schema}"
year_min = 1985
year_max = 2025
query_pool_size = 1
easy_pool_size = 0
pool_seed = 1
citation_batch_size = 10000
exclude_paths = {excludes}
candidates_file = "{candidates}"

[testset]
query_count = 2
seed = 42
test_file = "{test}"
""", encoding="utf-8")
    return path, Path(candidates), Path(test)


def fixture(return_inputs=False):
    ep = pd.DataFrame([(1, 101, 10, 2020), (2, 102, 20, 2020)],
                      columns=["appln_id", "pat_publn_id", "docdb_family_id", "publn_year"])
    direct_rows = []
    for publication, families in [(101, QUERY_CITED), (102, OTHER_CITED), (105, EASY_CITED)]:
        for n, family in enumerate(families):
            direct_rows.append((publication, 10000 + family, family, 2019, int(n < 4), int(n >= 4)))
    # A second, earlier member of family 110 is cited as background (A) by the same query.
    direct_rows.append((101, 99110, 110, 2018, 0, 1))
    direct = pd.DataFrame(direct_rows, columns=["pat_publn_id", "cited_pat_publn_id", "cited_family_id",
                                               "earliest_publn_year", "XYI", "A"])
    # Second-level citations reach the query's own family (10) and a cited family (110).
    indirect = pd.DataFrame(
        [(10000 + family, hard) for family in [*QUERY_CITED, *OTHER_CITED] for hard in [10, 110, *HARD]],
        columns=["cited_pat_publn_id", "indirect_family_id"])
    if return_inputs:
        return ep, direct, indirect
    population, easy, hard = builder.prepare_matches(ep, direct, indirect, USABLE)
    cpc = pd.DataFrame([(family, "A") for family in sorted(USABLE)], columns=["docdb_family_id", "cpc"])
    easy = easy.merge(cpc, on="docdb_family_id")[["docdb_family_id", "earliest_publn_year", "cpc"]].drop_duplicates()
    documents = pd.DataFrame(
        [(family, f"EP{family:07d}A1", f"Title {family}", f"Abstract {family}") for family in sorted(USABLE)],
        columns=["docdb_family_id", "publication_number", "title", "abstract"]).set_index("docdb_family_id")
    queries = builder.make_queries(population, easy, hard, cpc, documents)
    return {"format": builder.CANDIDATE_FORMAT, "queries": queries, "easy": easy, "documents": documents,
            "excluded": [], "patstat_schema": "test"}


class PreparationTests(unittest.TestCase):
    def test_initial_query_pool_is_reproducible_and_easy_sources_extend_outside_it(self):
        ep = pd.DataFrame({"pat_publn_id": range(100), "docdb_family_id": range(100)})
        queries, sources = builder.select_ep_pools(ep, 5, 20, seed=42)
        again, repeated_sources = builder.select_ep_pools(ep, 5, 20, seed=42)
        pd.testing.assert_frame_equal(queries, again)
        pd.testing.assert_series_equal(sources, repeated_sources)
        self.assertEqual(len(queries), 5)
        self.assertTrue(set(queries["pat_publn_id"]) <= set(sources))
        self.assertGreaterEqual(len(set(sources) - set(queries["pat_publn_id"])), 15)
        full, full_sources = builder.select_ep_pools(ep, 0, 0)
        pd.testing.assert_frame_equal(full, ep)
        self.assertEqual(set(full_sources), set(ep["pat_publn_id"]))
        with self.assertRaises(ValueError):
            builder.select_ep_pools(ep, -1, 20)

    def test_one_text_per_family_prefers_focal_then_authority_order(self):
        members = pd.DataFrame([(70, 7, "EP"), (71, 7, "US"), (72, 7, "WO"),
                                (79, 8, "EP"), (80, 8, "EP"), (90, 9, "DE")],
                               columns=["appln_id", "docdb_family_id", "appln_auth"])

        def read_ids(connection, query, ids, label="", **kwargs):
            ids = set(ids)
            if label == "Reading family members":
                self.assertEqual(ids, {7, 8, 9})
                return members.copy()
            if label == "Reading English abstract availability":
                return pd.DataFrame({"appln_id": sorted(ids & {71, 72, 79, 80, 90})})
            if label == "Reading chosen English titles":
                self.assertEqual(ids, {72, 80, 90})
                return pd.DataFrame({"appln_id": [72, 80], "title": ["WO title", "Focal title"]})
            self.fail(f"Unexpected lookup: {label}")

        with patch.object(builder, "read_for_ids", side_effect=read_ids):
            texts = builder.choose_family_texts(object(), "test", {7, 8, 9}, preferred=[80])
        self.assertEqual(dict(zip(texts["docdb_family_id"], texts["appln_id"])), {7: 72, 8: 80})

    def test_family_members_count_once_and_are_blocked_across_roles(self):
        ep, direct, indirect = fixture(return_inputs=True)
        population, easy, hard = builder.prepare_matches(ep, direct, indirect, USABLE)
        flags = population.set_index(["docdb_family_id", "cited_family_id"])
        self.assertEqual(len(flags.loc[10]), 6)
        self.assertEqual(tuple(flags.loc[(10, 110), ["XYI", "A"]]), (1, 0))
        self.assertEqual(easy.set_index("docdb_family_id").loc[110, "earliest_publn_year"], 2018)
        q1_hard = set(hard.loc[hard["docdb_family_id"].eq(10), "indirect_family_id"])
        self.assertEqual(q1_hard, set(HARD))
        q2_hard = set(hard.loc[hard["docdb_family_id"].eq(20), "indirect_family_id"])
        self.assertEqual(q2_hard, {10, 110, *HARD})
        # Unusable families (no English text) never become candidates.
        _, easy, hard = builder.prepare_matches(ep, direct, indirect, USABLE - {300, 400})
        self.assertNotIn(300, set(easy["docdb_family_id"]))
        self.assertNotIn(400, set(hard["indirect_family_id"]))

    def test_all_options_retained_and_valid_samples(self):
        data = fixture()
        self.assertEqual(len(data["queries"]), 2)
        self.assertGreater(len(data["queries"].iloc[0]["hard"]), 10)
        # Easy negatives cited by another, rejected focal patent remain available.
        self.assertTrue(set(EASY_CITED) <= set(data["easy"]["docdb_family_id"]))
        selected = sampler.sample_test_patents(data, 2)
        for qid, pos, neg in selected:
            row = data["queries"].set_index("docdb_family_id").loc[qid]
            self.assertEqual((len(pos), len(neg)), (5, 25))
            self.assertEqual(len(set(pos + neg)), 30)
            self.assertNotIn(qid, pos + neg)
            self.assertTrue(set(pos) <= set(row.xyi) | set(row.a))
            self.assertTrue(set(pos) & set(row.xyi))
            self.assertFalse(set(neg) & set(row.direct))
            self.assertTrue(set(neg[15:]) <= set(row.hard))
            self.assertFalse(set(neg[:15]) & set(row.hard))

    def test_exclusions_recheck_all_candidate_types(self):
        data = fixture()
        excluded = {10, 110, 120, 300, 400, 401}
        selected = sampler.sample_test_patents(data, 1, excluded=excluded)
        for qid, pos, neg in selected:
            self.assertFalse({qid, *pos, *neg} & excluded)
        with self.assertRaises(ValueError):
            sampler.sample_test_patents(data, 2, excluded={10})

    def test_reproducible_samples_and_nested_sizes(self):
        data = fixture()
        small = sampler.sample_test_patents(data, 1, seed=4)
        large = sampler.sample_test_patents(data, 2, seed=4)
        self.assertIn(small[0], large)
        self.assertEqual(large, sampler.sample_test_patents(data, 2, seed=4))

    def test_duplicate_text_cases_are_rejected(self):
        # Pairs of positives, positive/hard, hards, query/positive and query/hard.
        for first, second in [(110, 111), (111, 400), (400, 401), (10, 111), (10, 400)]:
            with self.subTest(first=first, second=second):
                data = fixture()
                data["queries"] = data["queries"][data["queries"]["docdb_family_id"].eq(10)].copy()
                data["queries"]["hard"] = [tuple(range(400, 410))]
                data["documents"].loc[second, ["title", "abstract"]] = [
                    "  " + value.upper().replace(" ", "\t") + "  "
                    for value in data["documents"].loc[first, ["title", "abstract"]]
                ]
                with self.assertRaisesRegex(ValueError, "only 0"):
                    sampler.sample_test_patents(data, 1)
        self.assertEqual(sampler.text_key("ＴＩＴＬＥ 1", "ＡＢＳＴＲＡＣＴ 1"),
                         sampler.text_key("Title 1", "Abstract 1"))

    def test_skips_duplicate_case_and_keeps_sampling(self):
        data = fixture()
        self.assertEqual(sampler.sample_test_patents(data, 1, seed=42)[0][0], 20)
        data["documents"].loc[121] = data["documents"].loc[120]
        selected = sampler.sample_test_patents(data, 1, seed=42)
        self.assertEqual([qid for qid, _, _ in selected], [10])
        self.assertEqual((len(selected[0][1]), len(selected[0][2])), (5, 25))

    def test_same_title_with_different_abstract_is_allowed(self):
        data = fixture()
        data["documents"]["title"] = "Same title"
        self.assertEqual(len(sampler.sample_test_patents(data, 2)), 2)

    def test_duplicate_texts_and_insufficient_easy_candidates(self):
        data = fixture()
        data["documents"].loc[20] = data["documents"].loc[10]
        with self.assertRaisesRegex(ValueError, "only 1"):
            sampler.sample_test_patents(data, 2)
        data["easy"] = data["easy"].iloc[:1]
        with self.assertRaisesRegex(ValueError, "only 0"):
            sampler.sample_test_patents(data, 1)

    def test_failed_write_keeps_previous_file(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "test.jsonl"
            sampler.write_test_data(data["documents"], sampler.sample_test_patents(data, 2), output)
            original = output.read_bytes()
            with self.assertRaises(KeyError):
                sampler.write_test_data(data["documents"], [(999, [110], [400])], output)
            self.assertEqual(output.read_bytes(), original)
            self.assertFalse(output.with_name(output.name + ".tmp").exists())

    def test_config_paths_resolve_from_project_root_and_schema_is_required(self):
        import config
        from dbutil import get_schema
        settings = config.load_settings()
        self.assertEqual(settings["testset"]["test_file"].parent, config.BASE_PATH / "data" / "patent_test")
        self.assertTrue(settings["data"]["candidates_file"].is_absolute())
        with tempfile.TemporaryDirectory() as directory:
            path, _, _ = write_config(directory, schema="")
            with self.assertRaisesRegex(ValueError, "config.toml"):
                builder.main(path)
        with self.assertRaisesRegex(ValueError, "plain database name"):
            get_schema("patstat; DROP")

    def test_id_queries_are_read_only_and_packet_bounded(self):
        from dbutil import read_for_ids
        from types import SimpleNamespace

        def execute(statement):
            self.assertTrue(str(statement).lstrip().upper().startswith("SELECT "))
            return SimpleNamespace(scalar=lambda: 240)

        calls = []

        def read_sql(statement, connection, params=None, chunksize=None):
            sql = str(statement)
            self.assertTrue(sql.lstrip().upper().startswith("SELECT "))
            self.assertNotRegex(sql.upper(), r"\b(CREATE|INSERT|ALTER|DROP|UPDATE|DELETE)\b")
            ids = json.loads(params["requested_ids"]) if params else []
            calls.append(ids)
            frame = pd.DataFrame({"id": ids})
            return iter([frame]) if chunksize else frame

        query = "SELECT r.id FROM {ids} r ORDER BY r.id"
        connection = SimpleNamespace(execute=execute)
        with patch("dbutil.pd.read_sql", side_effect=read_sql), contextlib.redirect_stdout(io.StringIO()):
            result = read_for_ids(connection, query, [*range(12), 1, 2])
            self.assertEqual(result["id"].tolist(), list(range(12)))
            self.assertEqual([len(ids) for ids in calls], [10, 2])
            self.assertTrue(read_for_ids(connection, query, []).empty)

    def test_generated_unicode_jsonl_works_with_both_benchmark_readers(self):
        from src.models.test_model import load_test_data
        from src.models.test_bm25 import load_data
        data = fixture()
        data["documents"]["title"] += " — München 日本語"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sample.jsonl"
            samples = sampler.sample_test_patents(data, 2)
            sampler.write_test_data(data["documents"], samples, output)
            bm25 = load_data(output)
            ranking = load_test_data(output, q_text="query: ", doc_text="passage: ")
        self.assertEqual(len(bm25), len(ranking))
        self.assertIn("München 日本語", bm25[0]["query"]["title"])
        self.assertTrue(ranking[0]["query"].startswith("query: "))
        self.assertTrue(ranking[0]["positive"][0].startswith("passage: "))
        self.assertEqual((len(ranking[0]["positive"]), len(ranking[0]["negative"])), (5, 25))

    def test_benchmark_cli_rejects_candidate_file_before_loading_models(self):
        from src.main import main
        with patch.object(sys, "argv", ["benchmark", "test-bm25", "--test-data-type", "patent",
                                        "--test-dataset-path", "patent_candidates.pkl"]):
            with contextlib.redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit) as failure:
                    main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("make sample-data", error.getvalue())


if __name__ == "__main__":
    unittest.main()
