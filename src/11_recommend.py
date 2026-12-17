# AI-assisted (Claude), 2026-12-06
"""Phase 3 - Step 11: Top-10 recommendations for a sample of users (owner: Adib).

Takes the model family with the higher test Precision@10 in reports/als_tuning.json
(explicit or implicit ALS, with its tuned parameters), retrains it on ALL 5-core ratings
and writes the top-10 products for a fixed-seed sample of users, with product titles.
Products the user has already rated are never recommended.

Output : outputs/recommendations_sample.csv  (user_id, rank, parent_asin, title, platform, item_type, score)
Usage  : python src/11_recommend.py [--users 50]
"""
import argparse
import importlib.util
import json
import os

import pandas as pd
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

from common import PROCESSED_DIR, REPORTS_DIR, ROOT, SRC_DIR, get_logger, require_file

_spec = importlib.util.spec_from_file_location("als05", SRC_DIR / "05_als_baseline.py")
als05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(als05)
kcore, fit_biases, add_bias, SEED = als05.kcore, als05.fit_biases, als05.add_bias, als05.SEED

log = get_logger("recommend")
K = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=50, help="number of users to recommend for")
    ap.add_argument("--min-ratings", type=int, default=5)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--driver-memory", default="4g")
    args = ap.parse_args()

    tuning_path = REPORTS_DIR / "als_tuning.json"
    require_file(tuning_path, "Run `python src/07_als_tuning.py` first.")
    require_file(PROCESSED_DIR / "ratings.parquet", "Run `python src/02_clean.py` first.")
    require_file(PROCESSED_DIR / "products_clean.parquet", "Run `python src/02_clean.py` first.")
    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    res = tuning["test_results"]
    use_implicit = res["implicit_als_tuned"]["precision_at_10"] >= res["explicit_als_tuned"]["precision_at_10"]
    best = tuning["best_implicit" if use_implicit else "best_explicit"]
    log.info("using %s ALS (rank %s, %s)", "implicit" if use_implicit else "explicit", best["rank"],
             f"alpha {best['alpha']}" if use_implicit else f"regParam {best['regParam']}")

    spark = (SparkSession.builder.appName("bda-recommend").master("local[*]")
             .config("spark.driver.memory", args.driver_memory)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    on_windows = os.name == "nt"
    if not on_windows:
        spark.sparkContext.setCheckpointDir(str(PROCESSED_DIR / "_spark_checkpoints"))
    ckpt = -1 if on_windows else 5

    ratings = spark.read.parquet(str(PROCESSED_DIR / "ratings.parquet")).select(
        "user_id", "parent_asin", F.col("rating").cast("float"))
    core = kcore(ratings, args.min_ratings)
    u_idx = StringIndexer(inputCol="user_id", outputCol="user_idx").fit(core)
    i_idx = StringIndexer(inputCol="parent_asin", outputCol="item_idx").fit(core)
    core = i_idx.transform(u_idx.transform(core))
    core = core.select(F.col("user_idx").cast("int"), F.col("item_idx").cast("int"), "rating").cache()
    user_labels, item_labels = u_idx.labelsArray[0], i_idx.labelsArray[0]

    # final model on all ratings
    item_bias = None
    if use_implicit:
        model = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="rating", rank=int(best["rank"]),
                    maxIter=args.iters, regParam=0.1, implicitPrefs=True, alpha=float(best["alpha"]),
                    coldStartStrategy="drop", checkpointInterval=ckpt, seed=SEED
                    ).fit(core.select("user_idx", "item_idx", F.lit(1.0).alias("rating")))
    else:
        mu = core.agg(F.avg("rating")).first()[0]
        user_b, item_bias = fit_biases(core, mu)
        resid = add_bias(core, user_b, item_bias, mu).withColumn("residual", F.col("rating") - F.col("baseline"))
        model = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="residual", rank=int(best["rank"]),
                    maxIter=args.iters, regParam=float(best["regParam"]), coldStartStrategy="drop",
                    checkpointInterval=ckpt, seed=SEED).fit(resid)

    users = core.select("user_idx").distinct().orderBy(F.rand(SEED)).limit(args.users).cache()
    seen = core.join(users, "user_idx").select("user_idx", "item_idx")
    uf = model.userFactors.withColumnRenamed("id", "user_idx").withColumnRenamed("features", "uf").join(users, "user_idx")
    itf = model.itemFactors.withColumnRenamed("id", "item_idx").withColumnRenamed("features", "itf")
    itf = itf.join(item_bias, "item_idx") if item_bias is not None else itf.withColumn("b_i", F.lit(0.0))
    dot = F.aggregate(F.zip_with("uf", "itf", lambda a, b: a * b), F.lit(0.0), lambda acc, x: acc + x)
    scored = (uf.crossJoin(itf).withColumn("score", dot + F.col("b_i"))
              .select("user_idx", "item_idx", "score")
              .join(seen, ["user_idx", "item_idx"], "left_anti"))
    w = Window.partitionBy("user_idx").orderBy(F.desc("score"))
    recs = (scored.withColumn("rank", F.row_number().over(w)).filter(F.col("rank") <= K)
            .toPandas())

    recs["user_id"] = recs["user_idx"].map(lambda i: user_labels[int(i)])
    recs["parent_asin"] = recs["item_idx"].map(lambda i: item_labels[int(i)])
    prod = pd.read_parquet(PROCESSED_DIR / "products_clean.parquet")
    keep = [c for c in ["parent_asin", "title", "platform", "item_type"] if c in prod.columns]
    out = (recs.merge(prod[keep], on="parent_asin", how="left")
           .sort_values(["user_id", "rank"])
           [["user_id", "rank", "parent_asin"] + [c for c in keep if c != "parent_asin"] + ["score"]])
    out["score"] = out["score"].round(4)
    path = ROOT / "outputs" / "recommendations_sample.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8")
    log.info("%s users x %d recommendations -> %s", out["user_id"].nunique(), K, path.relative_to(ROOT))
    spark.stop()


if __name__ == "__main__":
    main()
