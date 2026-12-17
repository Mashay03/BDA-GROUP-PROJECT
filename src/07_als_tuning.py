# AI-assisted (Claude), 2026-12-06
"""Phase 3 - Step 7: Tune explicit ALS and train implicit ALS (owner: Adib).

Same data and seed as step 5 (5-core ratings, StringIndexer ids), but the split is
70% train / 10% validation / 20% test so tuning never touches the test set.

  1. Explicit ALS on bias residuals: grid over rank x regParam, picked by validation RMSE
  2. Implicit ALS (implicitPrefs=True): every review is a positive signal; grid over
     rank x alpha, picked by validation Precision@10
  3. Best of each is scored once on the test set next to the simple baselines
     (global mean, product mean, user+product bias, most popular)

Relevant item for Precision@K / Recall@K = test rating >= 4 (same as step 5);
items the user already rated in train/validation are never recommended.

Outputs : reports/als_tuning.json, reports/als_tuning_grid.csv
Usage   : python src/07_als_tuning.py [--quick] [--min-ratings 5]
Windows : needs Java 17 and JAVA_HOME (see README).
"""
import argparse
import csv
import importlib.util
import itertools
import os
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

from common import PROCESSED_DIR, REPORTS_DIR, SRC_DIR, get_logger, require_file, write_json

# Reuse the helpers from step 5 (its file name starts with a digit, so import by path)
_spec = importlib.util.spec_from_file_location("als05", SRC_DIR / "05_als_baseline.py")
als05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(als05)
kcore, fit_biases, add_bias, score_topk, SEED = als05.kcore, als05.fit_biases, als05.add_bias, als05.score_topk, als05.SEED

log = get_logger("tuning")
K = 10

FULL_GRID = {"rank": [10, 20, 50], "reg": [0.05, 0.1, 0.3, 0.5]}
IMPLICIT_GRID = {"rank": [10, 50], "alpha": [1.0, 10.0, 40.0]}
QUICK_FULL_GRID = {"rank": [10, 20], "reg": [0.1, 0.5]}
QUICK_IMPLICIT_GRID = {"rank": [10], "alpha": [10.0, 40.0]}


def explicit_scores(model, df, user_b, item_b, mu):
    """RMSE/MAE of ALS-on-residuals on df (predictions clipped to 1-5)."""
    p = add_bias(model.transform(df), user_b, item_b, mu)
    p = p.withColumn("pred", F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col("baseline") + F.col("prediction")))).cache()
    out = {m: RegressionEvaluator(metricName=m, labelCol="rating", predictionCol="pred").evaluate(p)
           for m in ("rmse", "mae")}
    p.unpersist()
    return out


def rank_eval(model, users, seen, relevant, item_b=None):
    """Precision@K / Recall@K for `users`. Score = user.item factors (+ product bias if given)."""
    uf = model.userFactors.withColumnRenamed("id", "user_idx").withColumnRenamed("features", "uf").join(users, "user_idx")
    itf = model.itemFactors.withColumnRenamed("id", "item_idx").withColumnRenamed("features", "itf")
    itf = itf.join(item_b, "item_idx") if item_b is not None else itf.withColumn("b_i", F.lit(0.0))
    dot = F.aggregate(F.zip_with("uf", "itf", lambda a, b: a * b), F.lit(0.0), lambda acc, x: acc + x)
    scored = (uf.crossJoin(itf).withColumn("score", dot + F.col("b_i"))
              .select("user_idx", "item_idx", "score")
              .join(seen, ["user_idx", "item_idx"], "left_anti"))
    w = Window.partitionBy("user_idx").orderBy(F.desc("score"))
    recs = (scored.withColumn("r", F.row_number().over(w)).filter(F.col("r") <= K)
            .groupBy("user_idx").agg(F.collect_list("item_idx").alias("recommended")))
    return score_topk(recs, relevant, K)


def popular_eval(train, users, seen, relevant):
    popular = train.groupBy("item_idx").count().orderBy(F.desc("count")).limit(K + 500)
    pop = (users.crossJoin(popular).join(seen, ["user_idx", "item_idx"], "left_anti")
           .withColumn("r", F.row_number().over(Window.partitionBy("user_idx").orderBy(F.desc("count"))))
           .filter(F.col("r") <= K).groupBy("user_idx").agg(F.collect_list("item_idx").alias("recommended")))
    return score_topk(pop, relevant, K)


def eval_set(eval_df, known, n_users):
    """Sample users who have a rating >= 4 in eval_df; `known` = interactions to hide from the lists."""
    relevant = (eval_df.filter(F.col("rating") >= 4).groupBy("user_idx")
                .agg(F.collect_set("item_idx").alias("relevant")))
    users = (relevant.join(known.select("user_idx").distinct(), "user_idx")  # must exist in training
             .select("user_idx").orderBy(F.rand(SEED)).limit(n_users).cache())
    seen = known.join(users, "user_idx").select("user_idx", "item_idx").cache()
    return relevant, users, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ratings", type=int, default=5)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="small grid for a fast test")
    ap.add_argument("--driver-memory", default="4g")
    args = ap.parse_args()

    src = PROCESSED_DIR / "ratings.parquet"
    require_file(src, "Run `python src/02_clean.py` first.")
    spark = (SparkSession.builder.appName("bda-als-tuning").master("local[*]")
             .config("spark.driver.memory", args.driver_memory)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    on_windows = os.name == "nt"  # checkpointing needs winutils.exe on Windows, so skip it there
    if not on_windows:
        spark.sparkContext.setCheckpointDir(str(PROCESSED_DIR / "_spark_checkpoints"))
    ckpt = -1 if on_windows else 5
    t0 = time.time()

    ratings = spark.read.parquet(str(src)).select("user_id", "parent_asin", F.col("rating").cast("float"))
    core = kcore(ratings, args.min_ratings)
    core = StringIndexer(inputCol="user_id", outputCol="user_idx").fit(core).transform(core)
    core = StringIndexer(inputCol="parent_asin", outputCol="item_idx").fit(core).transform(core)
    core = core.select(F.col("user_idx").cast("int"), F.col("item_idx").cast("int"), "rating")
    train, val, test = core.randomSplit([0.7, 0.1, 0.2], seed=SEED)
    train.cache(); val.cache(); test.cache()
    log.info("split: train %s | validation %s | test %s", f"{train.count():,}", f"{val.count():,}", f"{test.count():,}")

    mu = train.agg(F.avg("rating")).first()[0]
    user_b, item_b = fit_biases(train, mu)
    user_b.cache(); item_b.cache()
    train_res = add_bias(train, user_b, item_b, mu).withColumn("residual", F.col("rating") - F.col("baseline")).cache()
    train_ones = train.select("user_idx", "item_idx", F.lit(1.0).alias("rating")).cache()  # implicit: review = signal

    val_rel, val_users, val_seen = eval_set(val, train, 1000)
    grid_rows = []

    # 1. Explicit ALS grid (validation RMSE)
    g = QUICK_FULL_GRID if args.quick else FULL_GRID
    best_exp, best_exp_model = None, None
    for rank, reg in itertools.product(g["rank"], g["reg"]):
        t = time.time()
        model = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="residual", rank=rank, maxIter=args.iters,
                    regParam=reg, coldStartStrategy="drop", checkpointInterval=ckpt, seed=SEED).fit(train_res)
        s = explicit_scores(model, val, user_b, item_b, mu)
        r = rank_eval(model, val_users, val_seen, val_rel, item_b)
        row = {"model": "explicit", "rank": rank, "regParam": reg, "alpha": "",
               "val_rmse": round(s["rmse"], 4), "val_mae": round(s["mae"], 4),
               "val_precision_at_10": r["precision_at_k"], "val_recall_at_10": r["recall_at_k"],
               "fit_seconds": round(time.time() - t, 1)}
        grid_rows.append(row)
        log.info("explicit rank %-3d reg %-4s | val RMSE %.4f MAE %.4f P@10 %.4f", rank, reg, s["rmse"], s["mae"], r["precision_at_k"])
        if best_exp is None or row["val_rmse"] < best_exp["val_rmse"]:
            best_exp, best_exp_model = row, model

    # 2. Implicit ALS grid (validation Precision@10)
    g = QUICK_IMPLICIT_GRID if args.quick else IMPLICIT_GRID
    best_imp, best_imp_model = None, None
    for rank, alpha in itertools.product(g["rank"], g["alpha"]):
        t = time.time()
        model = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="rating", rank=rank, maxIter=args.iters,
                    regParam=0.1, implicitPrefs=True, alpha=alpha, coldStartStrategy="drop",
                    checkpointInterval=ckpt, seed=SEED).fit(train_ones)
        r = rank_eval(model, val_users, val_seen, val_rel)
        row = {"model": "implicit", "rank": rank, "regParam": 0.1, "alpha": alpha,
               "val_rmse": "", "val_mae": "",
               "val_precision_at_10": r["precision_at_k"], "val_recall_at_10": r["recall_at_k"],
               "fit_seconds": round(time.time() - t, 1)}
        grid_rows.append(row)
        log.info("implicit rank %-3d alpha %-5s | val P@10 %.4f R@10 %.4f", rank, alpha, r["precision_at_k"], r["recall_at_k"])
        if best_imp is None or row["val_precision_at_10"] > best_imp["val_precision_at_10"]:
            best_imp, best_imp_model = row, model

    # 3. Test set: best models vs baselines (validation interactions are hidden from the lists too)
    test_rel, test_users, test_seen = eval_set(test, train.unionByName(val), 2000)
    item_mean = train.groupBy("item_idx").agg(F.avg("rating").alias("item_mean"))
    base = (add_bias(test, user_b, item_b, mu).join(item_mean, "item_idx", "left")
            .withColumn("bias_pred", F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col("baseline"))))
            .withColumn("item_pred", F.coalesce("item_mean", F.lit(mu))).withColumn("global_pred", F.lit(mu)).cache())
    def ev(col, m):
        return round(RegressionEvaluator(metricName=m, labelCol="rating", predictionCol=col).evaluate(base), 4)

    pop = popular_eval(train, test_users, test_seen, test_rel)
    exp_test = explicit_scores(best_exp_model, test, user_b, item_b, mu)
    exp_rank = rank_eval(best_exp_model, test_users, test_seen, test_rel, item_b)
    imp_rank = rank_eval(best_imp_model, test_users, test_seen, test_rel)
    test_table = {
        "global_mean": {"rmse": ev("global_pred", "rmse"), "mae": ev("global_pred", "mae")},
        "product_mean": {"rmse": ev("item_pred", "rmse"), "mae": ev("item_pred", "mae")},
        "user_product_bias": {"rmse": ev("bias_pred", "rmse"), "mae": ev("bias_pred", "mae")},
        "most_popular": {"precision_at_10": pop["precision_at_k"], "recall_at_10": pop["recall_at_k"]},
        "explicit_als_tuned": {"rmse": round(exp_test["rmse"], 4), "mae": round(exp_test["mae"], 4),
                               "precision_at_10": exp_rank["precision_at_k"], "recall_at_10": exp_rank["recall_at_k"]},
        "implicit_als_tuned": {"precision_at_10": imp_rank["precision_at_k"], "recall_at_10": imp_rank["recall_at_k"]},
    }

    report = {
        "split": {"train": train.count(), "validation": val.count(), "test": test.count(), "seed": SEED,
                  "min_ratings_filter": args.min_ratings},
        "best_explicit": best_exp, "best_implicit": best_imp,
        "test_results": test_table,
        "ranking_users": {"validation": 1000, "test": test_users.count()},
        "relevant_definition": "held-out rating >= 4",
        "timing_seconds": round(time.time() - t0, 1), "spark_version": spark.version,
    }
    write_json(report, REPORTS_DIR / "als_tuning.json")
    with open(REPORTS_DIR / "als_tuning_grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        w.writeheader(); w.writerows(grid_rows)
    for name, v in test_table.items():
        log.info("TEST %-20s %s", name, v)
    log.info("report -> reports/als_tuning.json, reports/als_tuning_grid.csv")
    spark.stop()


if __name__ == "__main__":
    main()
