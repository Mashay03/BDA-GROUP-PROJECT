# AI-assisted (Claude), 2026-12-03
"""Phase 2 - Step 2: Cleaning and pre-processing (owner: Alan).

Reads the interim Parquet files from step 1 and applies the cleaning rules
below. Reviews are processed in batches so the 4.6M-row table never has to
fit in memory at once.

Reviews
  - drop rows missing user_id, parent_asin, rating or timestamp
  - keep ratings in the valid 1-5 range
  - convert the millisecond timestamp to a UTC datetime; drop dates outside 1996-2024
  - trim whitespace in title/text; empty text becomes "" and is flagged (has_text)
  - add review_words (word count) for text analysis
  - remove exact duplicates (same user, product and timestamp)
  - flag reviews whose parent_asin has no product metadata (in_catalog)
Products
  - remove duplicate parent_asin rows
  - parse price to a number (strings like "$12.99" handled; invalid -> null)
  - fill missing main_category with "Unknown"
  - parse release_date_raw ("October 2, 2001") into release_year
Ratings (for ALS in Phase 3)
  - one rating per (user, product): the most recent one is kept

Outputs: data/processed/reviews_clean.parquet
         data/processed/products_clean.parquet
         data/processed/product_categories.parquet
         data/processed/ratings.parquet
         reports/cleaning_report.json

Usage  : python src/02_clean.py
"""
import re
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common import (INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR, ensure_dirs,
                    get_logger, require_file, write_json)

log = get_logger("clean")
BATCH_SIZE = 500_000
MIN_DATE = pd.Timestamp("1996-01-01", tz="UTC")
MAX_DATE = pd.Timestamp("2024-12-31", tz="UTC")
PRICE_RE = re.compile(r"(\d+(?:[.,]\d+)?)")


def parse_price(v):
    if v is None or pd.isna(v):
        return None
    m = PRICE_RE.search(str(v).replace(",", ""))
    if not m:
        return None
    p = float(m.group(1))
    return p if 0 < p < 10_000 else None


def clean_products():
    src = INTERIM_DIR / "products_raw.parquet"
    require_file(src, "Run `python src/01_ingest.py` first.")
    df = pq.read_table(src).to_pandas()
    rep = {"rows_in": len(df)}

    df = df[df["parent_asin"].notna() & (df["parent_asin"].str.strip() != "")]
    rep["dropped_missing_id"] = rep["rows_in"] - len(df)
    before = len(df)
    df = df.drop_duplicates(subset="parent_asin", keep="first")
    rep["dropped_duplicate_id"] = before - len(df)

    df["price"] = df["price_raw"].map(parse_price)
    rep["price_parsed"] = int(df["price"].notna().sum())
    rep["price_missing_or_invalid"] = int(df["price"].isna().sum())
    df = df.drop(columns=["price_raw"])

    df["main_category"] = df["main_category"].fillna("Unknown").replace("", "Unknown")
    for col in ["title", "store", "platform_group", "platform", "brand", "manufacturer", "content_rating"]:
        df[col] = df[col].str.strip().replace("", None)

    rd = pd.to_datetime(df["release_date_raw"], format="%B %d, %Y", errors="coerce")
    df["release_year"] = rd.dt.year.astype("Int32")
    rep["release_year_parsed"] = int(df["release_year"].notna().sum())

    rep["rows_out"] = len(df)
    df.to_parquet(PROCESSED_DIR / "products_clean.parquet", index=False)

    cats = pq.read_table(INTERIM_DIR / "product_categories_raw.parquet").to_pandas()
    cats["category"] = cats["category"].str.strip()
    cats = cats[cats["category"].ne("") & cats["parent_asin"].isin(df["parent_asin"])]
    cats = cats.drop_duplicates()
    cats.to_parquet(PROCESSED_DIR / "product_categories.parquet", index=False)
    rep["category_rows_out"] = len(cats)
    log.info("products: %s -> %s rows", f"{rep['rows_in']:,}", f"{rep['rows_out']:,}")
    return set(df["parent_asin"]), rep


def clean_reviews(catalog_ids):
    src = INTERIM_DIR / "reviews_raw.parquet"
    require_file(src, "Run `python src/01_ingest.py` first.")
    pf = pq.ParquetFile(src)
    out_path = PROCESSED_DIR / "reviews_clean.parquet"
    writer = None
    seen = set()
    rep = {"rows_in": 0, "dropped_missing_key": 0, "dropped_bad_rating": 0,
           "dropped_bad_date": 0, "dropped_duplicate": 0, "empty_text": 0,
           "not_in_catalog": 0, "rows_out": 0}
    t0 = time.time()

    for i, batch in enumerate(pf.iter_batches(batch_size=BATCH_SIZE)):
        df = batch.to_pandas()
        rep["rows_in"] += len(df)

        n = len(df)
        df = df.dropna(subset=["user_id", "parent_asin", "rating", "timestamp_ms"])
        rep["dropped_missing_key"] += n - len(df)

        n = len(df)
        df = df[df["rating"].between(1, 5)]
        rep["dropped_bad_rating"] += n - len(df)

        df["review_time"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
        n = len(df)
        df = df[df["review_time"].between(MIN_DATE, MAX_DATE)]
        rep["dropped_bad_date"] += n - len(df)

        # exact duplicates: same user, same product, same millisecond
        keys = pd.util.hash_pandas_object(df[["user_id", "parent_asin", "timestamp_ms"]], index=False).to_numpy()
        keep = []
        for k in keys:
            if k in seen:
                keep.append(False)
            else:
                seen.add(k)
                keep.append(True)
        n = len(df)
        df = df[keep]
        rep["dropped_duplicate"] += n - len(df)

        df["title"] = df["title"].fillna("").str.strip()
        df["text"] = df["text"].fillna("").str.strip()
        df["has_text"] = df["text"].str.len() > 0
        rep["empty_text"] += int((~df["has_text"]).sum())
        df["review_words"] = df["text"].str.split().str.len().fillna(0).astype("int32")
        df["rating"] = df["rating"].astype("int8")
        df["helpful_vote"] = df["helpful_vote"].fillna(0).astype("int32")
        df["verified_purchase"] = df["verified_purchase"].fillna(False)
        df["in_catalog"] = df["parent_asin"].isin(catalog_ids)
        rep["not_in_catalog"] += int((~df["in_catalog"]).sum())

        table = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
        writer.write_table(table)
        rep["rows_out"] += len(df)
        log.info("reviews batch %d: %s rows kept so far (%.0fs)", i + 1, f"{rep['rows_out']:,}", time.time() - t0)

    if writer is not None:
        writer.close()
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def build_ratings():
    """One rating per user-product pair (latest review wins) for collaborative filtering."""
    cols = ["user_id", "parent_asin", "rating", "timestamp_ms", "in_catalog"]
    df = pq.read_table(PROCESSED_DIR / "reviews_clean.parquet", columns=cols).to_pandas()
    for c in ["user_id", "parent_asin"]:
        df[c] = df[c].astype("category")
    n = len(df)
    df = df.sort_values("timestamp_ms").drop_duplicates(["user_id", "parent_asin"], keep="last")
    rep = {"review_rows": n, "rating_rows": len(df), "repeat_user_item_reviews_collapsed": n - len(df)}
    for c in ["user_id", "parent_asin"]:
        df[c] = df[c].astype(str)
    df.to_parquet(PROCESSED_DIR / "ratings.parquet", index=False)
    log.info("ratings: %s unique user-product pairs", f"{len(df):,}")
    return rep


def main():
    ensure_dirs(PROCESSED_DIR, REPORTS_DIR)
    catalog_ids, prod_rep = clean_products()
    rev_rep = clean_reviews(catalog_ids)
    rat_rep = build_ratings()
    write_json({"products": prod_rep, "reviews": rev_rep, "ratings": rat_rep},
               REPORTS_DIR / "cleaning_report.json")
    log.info("cleaning report -> reports/cleaning_report.json")


if __name__ == "__main__":
    main()
