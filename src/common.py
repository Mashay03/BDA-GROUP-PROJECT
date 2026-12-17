# AI-assisted (Claude), 2026-12-03
"""Shared paths and helpers for the pipeline scripts.

All paths are relative to the repository root, so run every script from
the repo root, e.g. `python src/01_ingest.py`.
"""
from pathlib import Path
import json
import logging
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
DB_PATH = ROOT / "data" / "db" / "video_games.db"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = ROOT / "outputs" / "figures"

REVIEWS_RAW = RAW_DIR / "Video_Games.jsonl.gz"
META_RAW = RAW_DIR / "meta_Video_Games.jsonl.gz"


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    return logging.getLogger(name)


def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def write_json(obj, path: Path) -> None:
    ensure_dirs(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def require_file(path: Path, hint: str) -> None:
    """Stop with a clear message instead of a stack trace when an input is missing."""
    if not path.exists():
        sys.exit(f"[ERROR] Missing input: {path}\n        {hint}")
