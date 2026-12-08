"""Load benchmark settings from config.toml for the preparation scripts."""
import sys
import tomllib
from pathlib import Path


BASE_PATH = Path(__file__).resolve().parent
CONFIG_PATH = BASE_PATH / "config.toml"
CANDIDATE_FORMAT = 2


def load_settings(path=CONFIG_PATH):
    """Read config.toml, resolving the [directories] paths from the project root."""
    with open(path, "rb") as file:
        settings = tomllib.load(file)
    settings["directories"] = {key: BASE_PATH / value for key, value in settings["directories"].items()}
    return settings


if __name__ == "__main__":
    # The Makefile reads paths this way, e.g. python config.py directories.target_file
    section, key = sys.argv[1].split(".")
    print(Path(load_settings()[section][key]).as_posix())
