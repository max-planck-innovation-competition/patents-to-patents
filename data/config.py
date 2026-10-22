"""Local paths for the patent testset preparation scripts."""
from pathlib import Path


# Adapted from paecter-data/config.py; no Windows drives or import-time writes.
BASE_PATH = Path(__file__).resolve().parent.parent
MEGA_PATH = BASE_PATH / "data" / "patent_test" / "patent_candidates.pkl"
TEST_PATH = BASE_PATH / "data" / "patent_test" / "split_test.jsonl"
