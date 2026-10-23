"""Load benchmark settings from config.toml for the preparation scripts."""
import sys
import tomllib
from pathlib import Path


# Adapted from paecter-data/config.py; no Windows drives or import-time writes.
BASE_PATH = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_PATH / "config.toml"


def load_settings(path=CONFIG_PATH):
    """Read the [data] and [testset] settings, resolving relative paths from the project root."""
    with open(path, "rb") as file:
        settings = tomllib.load(file)
    data, testset = settings["data"], settings["testset"]
    data["candidates_file"] = BASE_PATH / data["candidates_file"]
    testset["test_file"] = BASE_PATH / testset["test_file"]
    testset["exclude_paths"] = [BASE_PATH / path for path in testset["exclude_paths"]]
    return settings


if __name__ == "__main__":
    # The Makefile reads paths this way, e.g. python data/config.py testset.test_file
    section, key = sys.argv[1].split(".")
    print(Path(load_settings()[section][key]).as_posix())
