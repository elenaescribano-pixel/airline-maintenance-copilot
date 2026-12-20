"""Repository-relative paths used by the package, CLI, and tests."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
REPO_ROOT = SRC_DIR.parent

DATA_DIR = REPO_ROOT / "data"
SAMPLE_SDR_PATH = DATA_DIR / "sample_sdr.csv"
EVAL_QUERIES_PATH = DATA_DIR / "eval_queries.json"
TAXONOMY_PATH = DATA_DIR / "ata_taxonomy.json"
RESULTS_DIR = REPO_ROOT / "results"
