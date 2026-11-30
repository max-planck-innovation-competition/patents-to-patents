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


def write_config(directory, schema="test"):
    """Write a config.toml with absolute paths inside a temporary directory."""
    directory = Path(directory)
    candidates, test = (directory / "nested" / "candidates.pkl").as_posix(), (directory / "test.jsonl").as_posix()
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
candidates_file = "{candidates}"

[testset]
query_count = 2
seed = 42
exclude_paths = []
test_file = "{test}"
""", encoding="utf-8")
    return path, Path(candidates), Path(test)


def fixture(return_inputs=False):
    ep = pd.DataFrame([(1, 101, 10, 2020), (2, 102, 20, 2020)],
                      columns=["appln_id", "pat_publn_id", "docdb_family_id", "publn_year"])
    direct_rows = []
    for publication, candidates in [(101, range(10, 16)), (102, range(20, 26)), (105, range(100, 140))]:
        for n, candidate in enumerate(candidates):
            direct_rows.append((publication, 10000 + candidate, candidate, candidate * 10,
                                2019, int(n < 4), int(n >= 4)))
    direct = pd.DataFrame(direct_rows, columns=["pat_publn_id", "cited_pat_publn_id", "appln_id_cited",
                                               "cited_family_id", "earliest_publn_year", "XYI", "A"])
    indirect = pd.DataFrame(
        [(10000 + candidate, hard) for candidate in [*range(10, 16), *range(20, 26)]
         for hard in [1, 10, *range(200, 215)]],
        columns=["cited_pat_publn_id", "appln_id_indirect"])
    ids = {1, 2, *range(10, 16), *range(20, 27), *range(100, 140), *range(200, 215)}
    mapping = {value: value for value in ids}
    mapping[25] = 26
    if return_inputs:
        return ep, direct, indirect, mapping
    population, easy, hard = builder.prepare_matches(ep, direct, indirect, mapping)
    cpc = pd.DataFrame([(value, "A") for value in {10, 20, *direct["cited_family_id"]}],
                       columns=["docdb_family_id", "cpc"])
    easy = easy.merge(cpc, on="docdb_family_id")[["appln_id", "earliest_publn_year", "cpc"]].drop_duplicates()
    documents = pd.DataFrame(
        [(value, f"Title {value}", f"Abstract {value}") for value in sorted(set(mapping.values()))],
        columns=["appln_id", "title", "abstract"]).set_index("appln_id")
    queries = builder.make_queries(population, easy, hard, cpc, documents)
    return {"queries": queries, "easy": easy, "documents": documents, "patstat_schema": "test"}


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

    def test_presampled_builder_keeps_outside_positives_and_both_negative_types(self):
        ep, direct, indirect, mapping = fixture(return_inputs=True)
        # Publication 105 supplies easy candidates but must not become a query.
        all_ep = pd.concat([ep, pd.DataFrame([(5, 105, 50, 2020)], columns=ep.columns)], ignore_index=True)
        documents = fixture()["documents"].reset_index()
        families = {10, 20, *direct["cited_family_id"]}
        cpc = pd.DataFrame([(family, "A") for family in families], columns=["docdb_family_id", "cpc"])
        calls = []

        def read_ids(connection, query, ids, label="", **kwargs):
            ids = set(ids)
            calls.append((label, ids))
            if label == "Reading direct citations":
                self.assertEqual(ids, {101, 102, 105})
                return direct[direct["pat_publn_id"].isin(ids)].copy()
            if label == "Reading second-level citations":
                self.assertEqual(ids, set(range(10010, 10016)))
                return indirect[indirect["cited_pat_publn_id"].isin(ids)].copy()
            if label == "Reading CPC sections":
                return cpc[cpc["docdb_family_id"].isin(ids)].copy()
            if label == "Reading English text":
                return documents.loc[documents["appln_id"].isin(ids), ["appln_id", "abstract"]].copy()
            self.fail(f"Unexpected lookup: {label}")

        def english(connection, schema, ids):
            self.assertTrue({1, 10, 100, 200} <= set(ids))
            return mapping, documents[["appln_id", "title"]].copy()

        with tempfile.TemporaryDirectory() as directory:
            config, output, _ = write_config(directory)
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(builder, "get_connection", return_value=contextlib.nullcontext(object())))
                stack.enter_context(patch.object(builder, "get_ep_patents", return_value=all_ep))
                stack.enter_context(patch.object(builder, "read_for_ids", side_effect=read_ids))
                stack.enter_context(patch.object(builder, "get_english_substitutes", side_effect=english))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                builder.main(config)
            saved = pd.read_pickle(output)
        self.assertEqual(saved["patstat_schema"], "test")
        self.assertEqual(saved["queries"]["appln_id"].tolist(), [1])
        self.assertTrue(set(range(100, 140)) <= set(saved["easy"]["appln_id"]))
        self.assertEqual(saved["queries"].iloc[0]["xyi"], (10, 11, 12, 13))
        qid, pos, neg = sampler.sample_test_patents(saved, 1)[0]
        self.assertEqual((qid, len(pos), len(neg)), (1, 5, 25))
        self.assertTrue(set(pos + neg).isdisjoint({1, 2, 5}))
        self.assertTrue(set(neg[15:]) <= set(range(200, 215)))

    def test_all_options_retained_and_valid_samples(self):
        data = fixture()
        self.assertEqual(len(data["queries"]), 2)
        self.assertGreater(len(data["queries"].iloc[0]["hard"]), 10)
        # Easy negatives cited by another, rejected focal patent remain available.
        self.assertTrue(set(range(100, 140)) <= set(data["easy"]["appln_id"]))
        selected = sampler.sample_test_patents(data, 2)
        for qid, pos, neg in selected:
            row = data["queries"].set_index("appln_id").loc[qid]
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
        excluded = {1, 10, 20, 100, 200, 201}
        selected = sampler.sample_test_patents(data, 1, excluded=excluded)
        for qid, pos, neg in selected:
            self.assertFalse({qid, *pos, *neg} & excluded)
        with self.assertRaises(ValueError):
            sampler.sample_test_patents(data, 2, excluded={1})

    def test_reproducible_samples_and_nested_sizes(self):
        data = fixture()
        small = sampler.sample_test_patents(data, 1, seed=4)
        large = sampler.sample_test_patents(data, 2, seed=4)
        self.assertIn(small[0], large)
        self.assertEqual(large, sampler.sample_test_patents(data, 2, seed=4))

    def test_duplicate_text_cases_are_rejected(self):
        for first, second in [(10, 11), (11, 200), (200, 201), (1, 11), (1, 200)]:
            with self.subTest(first=first, second=second):
                data = fixture()
                data["queries"] = data["queries"][data["queries"]["appln_id"].eq(1)].copy()
                data["queries"]["hard"] = [tuple(range(200, 210))]
                data["documents"].loc[second] = [
                    "  " + value.upper().replace(" ", "\t") + "  "
                    for value in data["documents"].loc[first]
                ]
                with self.assertRaisesRegex(ValueError, "only 0"):
                    sampler.sample_test_patents(data, 1)
        self.assertEqual(sampler.text_key("ＴＩＴＬＥ 1", "ＡＢＳＴＲＡＣＴ 1"),
                         sampler.text_key("Title 1", "Abstract 1"))

    def test_skips_duplicate_case_and_keeps_sampling(self):
        data = fixture()
        self.assertEqual(sampler.sample_test_patents(data, 1, seed=42)[0][0], 2)
        data["documents"].loc[21] = data["documents"].loc[20]
        selected = sampler.sample_test_patents(data, 1, seed=42)
        self.assertEqual([qid for qid, _, _ in selected], [1])
        self.assertEqual((len(selected[0][1]), len(selected[0][2])), (5, 25))

    def test_same_title_with_different_abstract_is_allowed(self):
        data = fixture()
        data["documents"]["title"] = "Same title"
        self.assertEqual(len(sampler.sample_test_patents(data, 2)), 2)

    def test_duplicate_texts_and_insufficient_easy_candidates(self):
        data = fixture()
        data["documents"].loc[2] = data["documents"].loc[1]
        with self.assertRaisesRegex(ValueError, "only 1"):
            sampler.sample_test_patents(data, 2)
        data["easy"] = data["easy"].iloc[:1]
        with self.assertRaisesRegex(ValueError, "only 0"):
            sampler.sample_test_patents(data, 1)

    def test_offline_file_round_trip_and_safe_output(self):
        with tempfile.TemporaryDirectory() as directory:
            config, mega, output = write_config(directory)
            mega.parent.mkdir()
            pd.to_pickle(fixture(), mega)
            # The local command needs neither .env nor any database helper.
            with patch.dict(sys.modules, {"dbutil": None, "pymysql": None, "sqlalchemy": None}):
                with contextlib.redirect_stdout(io.StringIO()):
                    sampler.main(config)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(rows[0]["pos"]), 5)
            self.assertEqual(len(rows[0]["neg"]), 25)
            original = output.read_bytes()
            data = fixture()
            with self.assertRaises(KeyError):
                sampler.write_test_data(data["documents"], [(999, [10], [200])], output)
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
