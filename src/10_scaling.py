# AI-assisted (Claude), 2026-12-06
"""Phase 3 - Step 10 (Spark side): runtime vs data size (owner: Adib; R side: src/10_scaling_r.R).

Task, identical in both tools: train a collaborative-filtering recommender on x% of the
5-core ratings (829K ratings) and predict the held-out 20% (RMSE + wall-clock time).
  Spark : explicit ALS on bias residuals (rank 10, regParam 0.3, 10 iterations)
  R     : recommenderlab IBCF (k = 30)  - the R counterpart that works on a ratings matrix
Sizes: 1%, 2.5%, 5%, 10%, 25%, 50%, 100% of the ratings (nested random subsets).

This script (run first) writes the shared dataset data/processed/scaling_ratings.csv, so R
and Spark see exactly the same rows and train/test flags, then times Spark on each size.
The R script times IBCF on the same CSV and merges both into reports/scaling.csv with
speedup = Time_R / Time_Spark.

Timing covers subset + fit + predict + RMSE; the Spark session start-up and one warm-up
run (1% of the data) are excluded so the JVM start cost does not distort the 10% point.

Output : data/processed/scaling_ratings.csv, reports/scaling_spark.csv
Usage  : python src/10_scaling.py
"""
import argparse
import csv
import importlib.util
import os
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession, functions as F

from common import PROCESSED_DIR, REPORTS_DIR, SRC_DIR, get_logger, require_file

_spec = importlib.util.spec_from_file_location("als05", SRC_DIR / "05_als_baseline.py")
als05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(als05)
kcore, fit_biases, add_bias, SEED = als05.kcore, als05.fit_biases, als05.add_bias, als05.SEED

log = get_logger("scaling")
# 1-5% are extra small sizes so the R curve exists before IBCF runs out of time or memory
FRACTIONS = [0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 1.00]


def run_once(core, frac, ckpt):
    """Fit ALS on `frac` of the ratings, return (rows, rmse, seconds)."""
    t0 = time.time()
    sub = core.filter(F.col("u") < frac).cache()
    n = sub.count()
    train, test = sub.filter(~F.col("is_test")), sub.filter(F.col("is_test"))
    mu = train.agg(F.avg("rating")).first()[0]
    user_b, item_b = fit_biases(train, mu)
    res = add_bias(train, user_b, item_b, mu).withColumn("residual", F.col("rating") - F.col("baseline"))
    model = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="residual", rank=10, maxIter=10,
                regParam=0.3, coldStartStrategy="drop", checkpointInterval=ckpt, seed=SEED).fit(res)
    p = add_bias(model.transform(test), user_b, item_b, mu)
    p = p.withColumn("pred", F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col("baseline") + F.col("prediction"))))
    rmse = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="pred").evaluate(p)
    secs = time.time() - t0
    sub.unpersist()
    return n, rmse, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ratings", type=int, default=5)
    ap.add_argument("--driver-memory", default="4g")
    args = ap.parse_args()

    src = PROCESSED_DIR / "ratings.parquet"
    require_file(src, "Run `python src/02_clean.py` first.")
    spark = (SparkSession.builder.appName("bda-scaling").master("local[*]")
             .config("spark.driver.memory", args.driver_memory)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    on_windows = os.name == "nt"
    if not on_windows:
        spark.sparkContext.setCheckpointDir(str(PROCESSED_DIR / "_spark_checkpoints"))
    ckpt = -1 if on_windows else 5

    ratings = spark.read.parquet(str(src)).select("user_id", "parent_asin", F.col("rating").cast("float"))
    core = kcore(ratings, args.min_ratings)
    core = StringIndexer(inputCol="user_id", outputCol="user_idx").fit(core).transform(core)
    core = StringIndexer(inputCol="parent_asin", outputCol="item_idx").fit(core).transform(core)
    core = (core.select(F.col("user_idx").cast("int"), F.col("item_idx").cast("int"), "rating")
            .withColumn("u", F.rand(SEED))                       # which nested subset a row belongs to
            .withColumn("is_test", F.rand(SEED + 1) < 0.2)       # fixed 80/20 flag shared with R
            .cache())
    n_all = core.count()

    csv_path = PROCESSED_DIR / "scaling_ratings.csv"
    core.select("user_idx", "item_idx", "rating", F.round("u", 6).alias("u"),
                F.col("is_test").cast("int").alias("is_test")).toPandas().to_csv(csv_path, index=False)
    log.info("shared dataset: %s ratings -> %s", f"{n_all:,}", csv_path.name)

    log.info("warm-up run (1% of the data, not timed) ...")
    run_once(core, 0.01, ckpt)

    rows = []
    for frac in FRACTIONS:
        n, rmse, secs = run_once(core, frac, ckpt)
        log.info("Spark %3d%% | %s ratings | RMSE %.4f | %.1fs", round(frac * 100), f"{n:,}", rmse, secs)
        rows.append({"fraction": frac, "ratings": n, "spark_seconds": round(secs, 2),
                     "spark_rmse": round(rmse, 4), "cores": os.cpu_count(), "spark_version": spark.version})
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "scaling_spark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    log.info("report -> reports/scaling_spark.csv  (next: Rscript src/10_scaling_r.R)")
    spark.stop()


if __name__ == "__main__":
    main()
