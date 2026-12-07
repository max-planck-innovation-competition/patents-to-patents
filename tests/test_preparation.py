"""Checks for the simple candidate-file builder and local sampler."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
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

    def test_exclusions_are_read_from_every_field_at_the_pinned_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            training, validation = Path(directory) / "training.jsonl", Path(directory) / "validation.jsonl"
            training.write_text('{"query": "EP1512883A1", "pos": "GB986327A", "neg": "DE3620993A1"}\n'
                                '{"query": "EP1512883A1", "pos": "GB986327A", "neg": "WO0001979A1"}\n',
                                encoding="utf-8")
            validation.write_text('{"query": "EP1733650A1", "pos": "US6557938B1", "neg": "US5016490A"}\n',
                                  encoding="utf-8")
            cached = {"a/training.jsonl": str(training), "a/validation.jsonl": str(validation)}
            with patch.object(builder, "hf_hub_download",
                              side_effect=lambda repo, file, **kwargs: cached[file]) as download:
                numbers = builder.read_exclusions("org/dataset", "abc123", list(cached))
                self.assertEqual(builder.read_exclusions("org/dataset", "abc123", []), set())
        self.assertEqual(numbers, {"EP1512883A1", "GB986327A", "DE3620993A1", "WO0001979A1",
                                   "EP1733650A1", "US6557938B1", "US5016490A"})
        download.assert_called_with("org/dataset", "a/validation.jsonl", repo_type="dataset", revision="abc123")
        self.assertEqual(download.call_count, 2)

    def test_excluded_publication_numbers_map_to_families(self):
        requested = []

        def read_publications(connection, query, keys, label="", **kwargs):
            requested.append(set(keys))
            self.assertIn("COLLATE utf8mb4_unicode_ci", query)
            # Two members of family 7 and one of family 9; US0000000A is not in PATSTAT;
            # PATSTAT holds EP0227108A2 without its leading zero.
            return pd.DataFrame([("EP", "1512883", "A1", 7), ("GB", "986327", "A", 7),
                                 ("DE", "102004043205", "A1", 9), ("EP", "227108", "A2", 11)],
                                columns=["auth", "nr", "kind", "docdb_family_id"])

        numbers = {"EP1512883A1", "GB986327A", "DE102004043205A1", "US0000000A", "EP0227108A2",
                   "not a number"}
        with patch.object(builder, "read_for_publications", side_effect=read_publications), \
                patch("sys.stdout"):
            families = builder.get_excluded_families(object(), "test", numbers)
            self.assertEqual(builder.get_excluded_families(object(), "test", set()), [])
        self.assertEqual(families, [7, 9, 11])
        self.assertEqual(requested, [{("EP", "1512883", "A1"), ("GB", "986327", "A"),
                                      ("DE", "102004043205", "A1"), ("US", "0000000", "A"),
                                      ("EP", "0227108", "A2"), ("EP", "227108", "A2")}])
        empty = pd.DataFrame(columns=["auth", "nr", "kind", "docdb_family_id"])
        with patch.object(builder, "read_for_publications", return_value=empty), patch("sys.stdout"):
            with self.assertRaisesRegex(ValueError, "None of the excluded"):
                builder.get_excluded_families(object(), "test", {"EP1512883A1"})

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


if __name__ == "__main__":
    unittest.main()
