# AI-assisted (Claude), 2026-12-06
"""Phase 3 - Step 9: Does review sentiment help ALS? (owner: Adib).

Uses the AFINN score from step 6 (table review_sentiment in SQLite) to nudge ratings:

    adjusted = clip(rating + lambda * afinn_mean, 1, 5)        lambda = 0 is the plain model

  Explicit ALS : trained on adjusted ratings, scored against the ORIGINAL held-out stars
  Implicit ALS : confidence = adjusted / mean(adjusted) instead of a flat 1 per review,
                 so happier reviews count more (mean stays 1, so alpha is comparable)

lambda is tuned on a validation split (lowest explicit RMSE, lambda = 0 included, so the plain
model can win; that is reported as chosen_lambda). The test set then compares plain with the best
non-zero lambda (sentiment_lambda), so the effect of sentiment is always visible.
Rank / regParam / alpha come from the step 7 winners (reports/als_tuning.json).
Relevant item for Precision@10 / Recall@10 = held-out ORIGINAL rating >= 4.

Output : reports/sentiment_als.json, data/processed/sentiment.parquet
Usage  : python src/09_sentiment_als.py
"""
import argparse
import importlib.util
import json
import os
import sqlite3
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession, functions as F

from common import DB_PATH, PROCESSED_DIR, REPORTS_DIR, SRC_DIR, get_logger, require_file, write_json

# Reuse step 5 / step 7 helpers (file names start with a digit, so import by path)
def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, SRC_DIR / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

als07 = _load("als07", "07_als_tuning.py")
kcore, fit_biases, add_bias, SEED = als07.kcore, als07.fit_biases, als07.add_bias, als07.SEED
explicit_scores, rank_eval, eval_set = als07.explicit_scores, als07.rank_eval, als07.eval_set

log = get_logger("sentiment_als")
LAMBDAS = [0.0, 0.1, 0.25, 0.5]


def export_sentiment(out):
    """One AFINN score per user-product pair (latest review, same rule as 02_clean.py) -> Parquet."""
    require_file(DB_PATH, "Run `python src/03_load_sql.py` first.")
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    has = con.execute("SELECT name FROM sqlite_master WHERE name = 'review_sentiment'").fetchone()
    if not has:
        con.close()
        raise SystemExit("[ERROR] Table review_sentiment not found.\n        Run `Rscript src/06_sentiment.R` first.")
    sql = """SELECT user_id, parent_asin, afinn_mean FROM (
               SELECT r.user_id, r.parent_asin, s.afinn_mean,
                      ROW_NUMBER() OVER (PARTITION BY r.user_id, r.parent_asin
                                         ORDER BY r.timestamp_ms DESC, r.review_id DESC) AS rn
               FROM reviews r JOIN review_sentiment s USING (review_id)) WHERE rn = 1"""
    writer, n = None, 0
    for chunk in pd.read_sql_query(sql, con, chunksize=500_000):
        tbl = pa.Table.from_pandas(chunk, preserve_index=False)
        writer = writer or pq.ParquetWriter(out, tbl.schema)
        writer.write_table(tbl)
        n += len(chunk)
    writer.close()
    con.close()
    log.info("sentiment per user-product pair: %s rows -> %s", f"{n:,}", out.name)


def adjusted(lam):
    return F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col("rating") + F.lit(lam) * F.col("afinn_mean")))


def fit_explicit(train, lam, rank, reg, ckpt, iters):
    tr = train.select("user_idx", "item_idx", adjusted(lam).alias("rating")).cache()
    mu = tr.agg(F.avg("rating")).first()[0]
    user_b, item_b = fit_biases(tr, mu)
    res = add_bias(tr, user_b, item_b, mu).withColumn("residual", F.col("rating") - F.col("baseline"))
    model = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="residual", rank=rank, maxIter=iters,
                regParam=reg, coldStartStrategy="drop", checkpointInterval=ckpt, seed=SEED).fit(res)
    return model, user_b.cache(), item_b.cache(), mu


def fit_implicit(train, lam, rank, alpha, ckpt, iters):
    adj = train.select("user_idx", "item_idx", adjusted(lam).alias("adj"))
    mean_adj = adj.agg(F.avg("adj")).first()[0]
    conf = adj.select("user_idx", "item_idx", (F.col("adj") / F.lit(mean_adj)).alias("rating"))
    return ALS(userCol="user_idx", itemCol="item_idx", ratingCol="rating", rank=rank, maxIter=iters,
               regParam=0.1, implicitPrefs=True, alpha=alpha, coldStartStrategy="drop",
               checkpointInterval=ckpt, seed=SEED).fit(conf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ratings", type=int, default=5)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--driver-memory", default="4g")
    args = ap.parse_args()

    tuning_path = REPORTS_DIR / "als_tuning.json"
    require_file(tuning_path, "Run `python src/07_als_tuning.py` first.")
    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    be, bi = tuning["best_explicit"], tuning["best_implicit"]
    ex_rank, ex_reg = int(be["rank"]), float(be["regParam"])
    im_rank, im_alpha = int(bi["rank"]), float(bi["alpha"])
    log.info("params from step 7: explicit rank %d reg %s | implicit rank %d alpha %s", ex_rank, ex_reg, im_rank, im_alpha)

    src = PROCESSED_DIR / "ratings.parquet"
    require_file(src, "Run `python src/02_clean.py` first.")
    sent_path = PROCESSED_DIR / "sentiment.parquet"
    export_sentiment(sent_path)

    spark = (SparkSession.builder.appName("bda-sentiment-als").master("local[*]")
             .config("spark.driver.memory", args.driver_memory)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    on_windows = os.name == "nt"
    if not on_windows:
        spark.sparkContext.setCheckpointDir(str(PROCESSED_DIR / "_spark_checkpoints"))
    ckpt = -1 if on_windows else 5
    t0 = time.time()

    ratings = spark.read.parquet(str(src)).select("user_id", "parent_asin", F.col("rating").cast("float"))
    sent = spark.read.parquet(str(sent_path)).select("user_id", "parent_asin", F.col("afinn_mean").cast("float"))
    core = kcore(ratings, args.min_ratings).join(sent, ["user_id", "parent_asin"], "left").fillna(0.0, subset=["afinn_mean"])
    core = StringIndexer(inputCol="user_id", outputCol="user_idx").fit(core).transform(core)
    core = StringIndexer(inputCol="parent_asin", outputCol="item_idx").fit(core).transform(core)
    core = core.select(F.col("user_idx").cast("int"), F.col("item_idx").cast("int"), "rating", "afinn_mean")
    train, val, test = core.randomSplit([0.7, 0.1, 0.2], seed=SEED)
    train.cache(); val.cache(); test.cache()
    log.info("split: train %s | validation %s | test %s", f"{train.count():,}", f"{val.count():,}", f"{test.count():,}")

    # 1. choose lambda on validation (explicit RMSE against the original stars)
    grid = []
    for lam in LAMBDAS:
        model, ub, ib, mu = fit_explicit(train, lam, ex_rank, ex_reg, ckpt, args.iters)
        s = explicit_scores(model, val, ub, ib, mu)
        grid.append({"lambda": lam, "val_rmse": round(s["rmse"], 4), "val_mae": round(s["mae"], 4)})
        log.info("lambda %-4s | val RMSE %.4f MAE %.4f%s", lam, s["rmse"], s["mae"], "  (plain)" if lam == 0 else "")
    best_lam = min(grid, key=lambda g: g["val_rmse"])["lambda"]
    # the test comparison always uses the best NON-ZERO lambda, so the table shows what sentiment does
    # even when plain wins on validation RMSE
    test_lam = min((g for g in grid if g["lambda"] > 0), key=lambda g: g["val_rmse"])["lambda"]
    log.info("validation prefers lambda = %s%s; test compares plain with lambda = %s", best_lam,
             " (sentiment did not help RMSE)" if best_lam == 0 else "", test_lam)

    # 2. test: plain vs sentiment-adjusted, explicit and implicit
    test_rel, test_users, test_seen = eval_set(test, train.unionByName(val), 2000)
    results = {}
    for label, lam in [("plain", 0.0), ("sentiment", test_lam)]:
        model, ub, ib, mu = fit_explicit(train, lam, ex_rank, ex_reg, ckpt, args.iters)
        s = explicit_scores(model, test, ub, ib, mu)
        r = rank_eval(model, test_users, test_seen, test_rel, ib)
        imp = rank_eval(fit_implicit(train, lam, im_rank, im_alpha, ckpt, args.iters), test_users, test_seen, test_rel)
        results[label] = {
            "lambda": lam,
            "explicit": {"rmse": round(s["rmse"], 4), "mae": round(s["mae"], 4),
                         "precision_at_10": r["precision_at_k"], "recall_at_10": r["recall_at_k"]},
            "implicit": {"precision_at_10": imp["precision_at_k"], "recall_at_10": imp["recall_at_k"]}}
        log.info("TEST %-9s explicit %s | implicit %s", label, results[label]["explicit"], results[label]["implicit"])

    write_json({
        "adjustment": "adjusted = clip(rating + lambda * afinn_mean, 1, 5); implicit confidence = adjusted / mean(adjusted)",
        "params": {"explicit_rank": ex_rank, "explicit_regParam": ex_reg, "implicit_rank": im_rank,
                   "implicit_alpha": im_alpha, "maxIter": args.iters, "seed": SEED},
        "lambda_validation": grid, "chosen_lambda": best_lam, "sentiment_lambda": test_lam,
        "test_results": results,
        "evaluation": "held-out original ratings; relevant = original rating >= 4",
        "timing_seconds": round(time.time() - t0, 1), "spark_version": spark.version,
    }, REPORTS_DIR / "sentiment_als.json")
    log.info("report -> reports/sentiment_als.json")
    spark.stop()


if __name__ == "__main__":
    main()
