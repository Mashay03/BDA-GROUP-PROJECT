# AI-assisted (Claude), 2026-12-03
"""Phase 2 - Step 3: SQL storage (owner: Shamir).

Creates the SQLite database from sql/schema.sql, bulk-loads the cleaned
Parquet files in batches, builds the users table with SQL, adds indexes
(sql/indexes.sql) and runs the checks in sql/validation_queries.sql.

Inputs : data/processed/*.parquet   (from src/02_clean.py)
Outputs: data/db/video_games.db     (~3-4 GB)
         reports/sql_validation.json

Usage  : python src/03_load_sql.py
"""
import re
import sqlite3
import sys
import time

import pyarrow.parquet as pq

from common import (DB_PATH, PROCESSED_DIR, REPORTS_DIR, ROOT, ensure_dirs,
                    get_logger, require_file, write_json)

log = get_logger("load_sql")
BATCH_SIZE = 100_000
SQL_DIR = ROOT / "sql"

PRODUCT_COLS = ["parent_asin", "title", "main_category", "store", "platform_group", "platform",
                "item_type", "category_path",
                "average_rating", "rating_number", "price", "release_year", "brand", "manufacturer",
                "content_rating", "n_features", "n_images", "n_videos", "features_text",
                "description_text", "details_json"]
CATEGORY_COLS = ["parent_asin", "level", "category"]
REVIEW_COLS = ["user_id", "parent_asin", "asin", "rating", "title", "text", "review_time",
               "timestamp_ms", "helpful_vote", "verified_purchase", "n_images", "has_text", "review_words"]
RATING_COLS = ["user_id", "parent_asin", "rating", "timestamp_ms"]


def load_table(con, table, parquet_name, cols, transform=None):
    path = PROCESSED_DIR / parquet_name
    require_file(path, "Run `python src/02_clean.py` first.")
    pf = pq.ParquetFile(path)
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
    total, t0 = 0, time.time()
    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=cols):
        df = batch.to_pandas()
        if transform:
            df = transform(df)
        df = df.astype(object).where(df.notna(), None)   # NaN/NA -> SQL NULL
        con.executemany(sql, df.itertuples(index=False, name=None))
        total += len(df)
    con.commit()
    log.info("%-18s %12s rows (%.0fs)", table, f"{total:,}", time.time() - t0)
    return total


def review_transform(df):
    df["review_time"] = df["review_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    for c in ["verified_purchase", "has_text"]:
        df[c] = df[c].astype(int)
    return df


def run_validation(con):
    text = (SQL_DIR / "validation_queries.sql").read_text(encoding="utf-8")
    results = {}
    for block in re.split(r"^-- name: ", text, flags=re.M)[1:]:
        name = block.split()[0]
        query = block.split("\n", 1)[1].strip().rstrip(";")
        cur = con.execute(query)
        cols = [c[0] for c in cur.description]
        results[name] = [dict(zip(cols, row)) for row in cur.fetchall()]
    return results


def main():
    ensure_dirs(DB_PATH.parent, REPORTS_DIR)
    if DB_PATH.exists():
        try:
            DB_PATH.unlink()
        except PermissionError:
            sys.exit(f"[ERROR] {DB_PATH} is open in another program (e.g. DB Browser for SQLite).\n"
                     "        Close it there, then run:  python pipeline.py --from 3")
    con = sqlite3.connect(DB_PATH)
    # bulk-load settings: fast, safe enough because the DB can be rebuilt from Parquet
    con.execute("PRAGMA journal_mode = OFF")
    con.execute("PRAGMA synchronous = OFF")
    con.execute("PRAGMA cache_size = -200000")
    con.executescript((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
    con.execute("PRAGMA foreign_keys = ON")

    t0 = time.time()
    counts = {
        "products": load_table(con, "products", "products_clean.parquet", PRODUCT_COLS),
        "product_categories": load_table(con, "product_categories", "product_categories.parquet", CATEGORY_COLS),
        "reviews": load_table(con, "reviews", "reviews_clean.parquet", REVIEW_COLS, review_transform),
        "ratings": load_table(con, "ratings", "ratings.parquet", RATING_COLS),
    }

    con.execute("""
        INSERT INTO users (user_id, n_reviews, avg_rating, first_review, last_review)
        SELECT user_id, COUNT(*), ROUND(AVG(rating), 3), MIN(review_time), MAX(review_time)
        FROM reviews GROUP BY user_id
    """)
    con.commit()
    log.info("users table built")

    con.executescript((SQL_DIR / "indexes.sql").read_text(encoding="utf-8"))
    con.execute("ANALYZE")
    con.commit()
    log.info("indexes built")

    checks = run_validation(con)
    con.close()

    # compare loaded counts with the Parquet sources
    loaded = {r["tbl"]: r["n"] for r in checks["row_counts"]}
    mismatches = {t: (counts[t], loaded[t]) for t in counts if counts[t] != loaded[t]}
    ok = (not mismatches and checks["orphan_reviews"][0]["orphan_reviews"] == 0
          and checks["duplicate_user_item_ratings"][0]["duplicates"] == 0
          and checks["rating_out_of_range"][0]["bad_ratings"] == 0)
    report = {"all_checks_passed": ok, "count_mismatches": mismatches,
              "db_size_gb": round(DB_PATH.stat().st_size / 1e9, 2),
              "seconds": round(time.time() - t0, 1), "checks": checks}
    write_json(report, REPORTS_DIR / "sql_validation.json")
    log.info("validation %s -> reports/sql_validation.json", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
