# AI-assisted (Claude), 2026-12-03
"""Phase 2 - Step 1: Ingestion (owner: Alan).

Streams the two gzipped JSONL files one line at a time (memory-safe: the
reviews file is 2.68 GB uncompressed), flattens the nested product
metadata, and writes Parquet files in batches. A data quality report is
saved to reports/ingest_quality.json.

Inputs : data/raw/Video_Games.jsonl.gz, data/raw/meta_Video_Games.jsonl.gz
Outputs: data/interim/reviews_raw.parquet
         data/interim/products_raw.parquet
         data/interim/product_categories_raw.parquet
         reports/ingest_quality.json

Usage  : python src/01_ingest.py            # full data
         python src/01_ingest.py --limit 100000   # quick test run (first 100k reviews)
"""
import argparse
import gzip
import json
import time
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

from common import (INTERIM_DIR, META_RAW, REPORTS_DIR, REVIEWS_RAW,
                    ensure_dirs, get_logger, require_file, write_json)

log = get_logger("ingest")
BATCH_SIZE = 200_000

REVIEW_FIELDS = ["rating", "title", "text", "images", "asin", "parent_asin",
                 "user_id", "timestamp", "helpful_vote", "verified_purchase"]

REVIEW_SCHEMA = pa.schema([
    ("user_id", pa.string()),
    ("asin", pa.string()),
    ("parent_asin", pa.string()),
    ("rating", pa.float64()),
    ("title", pa.string()),
    ("text", pa.string()),
    ("n_images", pa.int32()),
    ("timestamp_ms", pa.int64()),
    ("helpful_vote", pa.int64()),
    ("verified_purchase", pa.bool_()),
])

PRODUCT_SCHEMA = pa.schema([
    ("parent_asin", pa.string()),
    ("title", pa.string()),
    ("main_category", pa.string()),
    ("store", pa.string()),
    ("average_rating", pa.float64()),
    ("rating_number", pa.int64()),
    ("price_raw", pa.string()),
    ("platform_group", pa.string()),
    ("platform", pa.string()),
    ("item_type", pa.string()),
    ("category_path", pa.string()),
    ("n_features", pa.int32()),
    ("features_text", pa.string()),
    ("description_text", pa.string()),
    ("n_images", pa.int32()),
    ("n_videos", pa.int32()),
    ("brand", pa.string()),
    ("manufacturer", pa.string()),
    ("content_rating", pa.string()),
    ("release_date_raw", pa.string()),
    ("details_json", pa.string()),
])

CATEGORY_SCHEMA = pa.schema([
    ("parent_asin", pa.string()),
    ("level", pa.int32()),
    ("category", pa.string()),
])


def _safe_int(v):
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _safe_float(v):
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _platform(categories):
    """Level 1 of the category list is usually the platform ('PC', 'Nintendo Switch').
    Older consoles sit under 'Legacy Systems > PlayStation Systems > PlayStation 2', so for
    those we skip the '... Systems' grouping levels and take the actual console."""
    if len(categories) < 2:
        return None
    if categories[1] != "Legacy Systems":
        return categories[1]
    for c in categories[2:]:
        if not c.endswith("Systems"):
            return c
    return categories[-1]


def _item_type(categories):
    lower = [c.lower() for c in categories[2:]]
    if any("accessor" in c for c in lower):
        return "Accessories"
    if any(c == "games" or c.endswith(" games") for c in lower):
        return "Games"
    if any("console" in c for c in lower):
        return "Consoles"
    return "Other"


def _as_text(v):
    """Lists of strings (features, description) become one ' | '-joined string."""
    if v is None:
        return None
    if isinstance(v, list):
        parts = [str(x).strip() for x in v if x is not None and str(x).strip()]
        return " | ".join(parts) if parts else None
    s = str(v).strip()
    return s or None


class BatchWriter:
    """Collects rows and writes them to Parquet every BATCH_SIZE rows."""

    def __init__(self, path, schema):
        self.path, self.schema = path, schema
        self.rows, self.writer, self.total = [], None, 0

    def add(self, row):
        self.rows.append(row)
        if len(self.rows) >= BATCH_SIZE:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        table = pa.Table.from_pylist(self.rows, schema=self.schema)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, self.schema, compression="snappy")
        self.writer.write_table(table)
        self.total += len(self.rows)
        self.rows = []

    def close(self):
        self.flush()
        if self.writer is not None:
            self.writer.close()


def ingest_reviews(limit=None):
    require_file(REVIEWS_RAW, "Download Video_Games.jsonl.gz from https://amazon-reviews-2023.github.io/ into data/raw/")
    out = BatchWriter(INTERIM_DIR / "reviews_raw.parquet", REVIEW_SCHEMA)
    q = {"lines_read": 0, "json_errors": 0, "missing_fields": Counter(), "null_values": Counter(),
         "type_errors": Counter(), "rating_values": Counter()}
    t0 = time.time()
    with gzip.open(REVIEWS_RAW, "rt", encoding="utf-8") as f:
        for line in f:
            if limit and q["lines_read"] >= limit:
                break
            q["lines_read"] += 1
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                q["json_errors"] += 1
                continue
            for k in REVIEW_FIELDS:
                if k not in d:
                    q["missing_fields"][k] += 1
                elif d[k] is None or d[k] == "":
                    q["null_values"][k] += 1
            rating = _safe_float(d.get("rating"))
            if d.get("rating") is not None and rating is None:
                q["type_errors"]["rating"] += 1
            q["rating_values"][str(rating)] += 1
            ts = _safe_int(d.get("timestamp"))
            if d.get("timestamp") is not None and ts is None:
                q["type_errors"]["timestamp"] += 1
            imgs = d.get("images")
            out.add({
                "user_id": d.get("user_id"),
                "asin": d.get("asin"),
                "parent_asin": d.get("parent_asin"),
                "rating": rating,
                "title": d.get("title"),
                "text": d.get("text"),
                "n_images": len(imgs) if isinstance(imgs, list) else 0,
                "timestamp_ms": ts,
                "helpful_vote": _safe_int(d.get("helpful_vote")),
                "verified_purchase": bool(d.get("verified_purchase")) if d.get("verified_purchase") is not None else None,
            })
            if q["lines_read"] % 1_000_000 == 0:
                log.info("reviews: %s lines (%.0fs)", f"{q['lines_read']:,}", time.time() - t0)
    out.close()
    q["rows_written"] = out.total
    q["seconds"] = round(time.time() - t0, 1)
    log.info("reviews done: %s rows written in %.0fs", f"{out.total:,}", q["seconds"])
    return q


def ingest_products(limit=None):
    require_file(META_RAW, "Download meta_Video_Games.jsonl.gz from https://amazon-reviews-2023.github.io/ into data/raw/")
    prod = BatchWriter(INTERIM_DIR / "products_raw.parquet", PRODUCT_SCHEMA)
    cats = BatchWriter(INTERIM_DIR / "product_categories_raw.parquet", CATEGORY_SCHEMA)
    q = {"lines_read": 0, "json_errors": 0, "null_values": Counter(), "price_types": Counter(),
         "main_category": Counter(), "empty_categories": 0, "empty_description": 0, "empty_features": 0}
    t0 = time.time()
    with gzip.open(META_RAW, "rt", encoding="utf-8") as f:
        for line in f:
            if limit and q["lines_read"] >= limit:
                break
            q["lines_read"] += 1
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                q["json_errors"] += 1
                continue
            for k in ("title", "main_category", "store", "price", "average_rating", "rating_number", "parent_asin"):
                if d.get(k) in (None, ""):
                    q["null_values"][k] += 1
            q["price_types"][type(d.get("price")).__name__] += 1
            q["main_category"][d.get("main_category")] += 1

            categories = [c for c in (d.get("categories") or []) if c]
            if not categories:
                q["empty_categories"] += 1
            if not d.get("description"):
                q["empty_description"] += 1
            if not d.get("features"):
                q["empty_features"] += 1
            details = d.get("details") or {}
            if not isinstance(details, dict):
                details = {}
            price = d.get("price")

            pa_id = d.get("parent_asin")
            prod.add({
                "parent_asin": pa_id,
                "title": _as_text(d.get("title")),
                "main_category": d.get("main_category"),
                "store": _as_text(d.get("store")),
                "average_rating": _safe_float(d.get("average_rating")),
                "rating_number": _safe_int(d.get("rating_number")),
                "price_raw": None if price is None else str(price),
                # categories look like ["Video Games", "PlayStation 4", "Games"]
                "platform_group": categories[1] if len(categories) > 1 else None,
                "platform": _platform(categories),
                "item_type": _item_type(categories) if categories else None,
                "category_path": " > ".join(categories) if categories else None,
                "n_features": len(d.get("features") or []),
                "features_text": _as_text(d.get("features")),
                "description_text": _as_text(d.get("description")),
                "n_images": len(d.get("images") or []),
                "n_videos": len(d.get("videos") or []),
                "brand": _as_text(details.get("Brand")),
                "manufacturer": _as_text(details.get("Manufacturer")),
                "content_rating": _as_text(details.get("Rated")),
                "release_date_raw": _as_text(details.get("Release date") or details.get("Date First Available")),
                "details_json": json.dumps(details, ensure_ascii=False) if details else None,
            })
            for level, c in enumerate(categories):
                cats.add({"parent_asin": pa_id, "level": level, "category": c})
    prod.close()
    cats.close()
    q["rows_written"] = prod.total
    q["category_rows_written"] = cats.total
    q["main_category"] = dict(q["main_category"].most_common(15))
    q["seconds"] = round(time.time() - t0, 1)
    log.info("products done: %s rows, %s category rows in %.0fs", f"{prod.total:,}", f"{cats.total:,}", q["seconds"])
    return q


def main():
    ap = argparse.ArgumentParser(description="Stream raw JSONL.gz files into Parquet.")
    ap.add_argument("--limit", type=int, default=None, help="Only read the first N reviews (for testing). Products are always read in full.")
    args = ap.parse_args()
    ensure_dirs(INTERIM_DIR, REPORTS_DIR)

    report = {"limit": args.limit,
              # products are always read in full (137K rows, ~10s) so every sampled
              # review still has its product - otherwise the SQL foreign key fails
              "products": ingest_products(),
              "reviews": ingest_reviews(args.limit)}
    write_json(report, REPORTS_DIR / "ingest_quality.json")
    log.info("quality report -> reports/ingest_quality.json")


if __name__ == "__main__":
    main()
