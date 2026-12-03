# AI-assisted (Claude), 2026-12-03
"""Phase 2 - Step 5: Preliminary ALS model in Spark (owner: Adib).

A first end-to-end check that the cleaned ratings can be modelled with
Spark MLlib ALS. Not the final model: tuning, the R baseline comparison and
the scalability test come in Phase 3.

Steps
  1. Load data/processed/ratings.parquet (one rating per user-product pair)
  2. Keep users and products with at least MIN_RATINGS ratings (reduces cold start)
  3. Index string IDs to integers (StringIndexer), 80/20 random split
  4. Fit a bias baseline (global mean + user bias + product bias), then train
     ALS on the residuals - plain ALS has no bias terms and shrinks predictions
     towards 0 on data this sparse
  5. Compare RMSE/MAE with simple baselines (global mean, product mean, bias model)
  6. Precision@K and Recall@K on a sample of test users (relevant = rated >= 4),
     compared with a most-popular-products baseline

Output : reports/als_baseline.json
Usage  : python src/05_als_baseline.py [--min-ratings 5] [--rank 10]
Windows: needs Java 17 and the JAVA_HOME variable set (see README).
"""
import argparse
import os
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession, functions as F

from common import PROCESSED_DIR, REPORTS_DIR, get_logger, require_file, write_json

log = get_logger("als")
SEED = 42


def kcore(df, k, passes=3):
    """Drop users/products with fewer than k ratings; repeat because each drop affects the other side."""
    for _ in range(passes):
        users = df.groupBy("user_id").count().filter(F.col("count") >= k).select("user_id")
        items = df.groupBy("parent_asin").count().filter(F.col("count") >= k).select("parent_asin")
        df = df.join(users, "user_id").join(items, "parent_asin").cache()
    return df


DAMPING = 10  # shrinks biases of users/products with few ratings towards 0


def fit_biases(train, mu):
    item_b = (train.groupBy("item_idx")
              .agg((F.sum(F.col("rating") - mu) / (F.count("*") + DAMPING)).alias("b_i")))
    user_b = (train.join(item_b, "item_idx")
              .groupBy("user_idx")
              .agg((F.sum(F.col("rating") - mu - F.col("b_i")) / (F.count("*") + DAMPING)).alias("b_u")))
    return user_b, item_b


def add_bias(df, user_b, item_b, mu):
    return (df.join(user_b, "user_idx", "left").join(item_b, "item_idx", "left")
            .fillna(0.0, subset=["b_u", "b_i"])
            .withColumn("baseline", F.lit(mu) + F.col("b_u") + F.col("b_i")))


def score_topk(recs, relevant, k):
    joined = recs.join(relevant, "user_idx").withColumn(
        "hits", F.size(F.array_intersect("recommended", "relevant")))
    agg = joined.select(
        F.avg(F.col("hits") / F.lit(k)).alias("precision"),
        F.avg(F.col("hits") / F.size("relevant")).alias("recall"),
        F.count("*").alias("users")).first()
    return {"precision_at_k": round(agg["precision"], 5), "recall_at_k": round(agg["recall"], 5),
            "users_evaluated": agg["users"]}


def ranking_metrics(model, item_b, train, test, k, n_users):
    """Precision@K / Recall@K for a sample of test users, ALS vs most-popular baseline.
    ALS ranks by (residual factor score + product bias); products already rated in
    training are excluded from both lists."""
    relevant = (test.filter(F.col("rating") >= 4).groupBy("user_idx")
                .agg(F.collect_set("item_idx").alias("relevant")))
    users = relevant.select("user_idx").orderBy(F.rand(SEED)).limit(n_users).cache()
    seen = train.join(users, "user_idx").select("user_idx", "item_idx")

    # ALS: score every product for the sampled users, add product bias, drop seen items
    uf = model.userFactors.withColumnRenamed("id", "user_idx").withColumnRenamed("features", "uf").join(users, "user_idx")
    itf = model.itemFactors.withColumnRenamed("id", "item_idx").withColumnRenamed("features", "itf").join(item_b, "item_idx")
    dot = F.aggregate(F.zip_with("uf", "itf", lambda a, b: a * b), F.lit(0.0), lambda acc, x: acc + x)
    scored = (uf.crossJoin(itf).withColumn("score", dot + F.col("b_i"))
              .select("user_idx", "item_idx", "score")
              .join(seen, ["user_idx", "item_idx"], "left_anti"))
    from pyspark.sql.window import Window
    w = Window.partitionBy("user_idx").orderBy(F.desc("score"))
    als_recs = (scored.withColumn("r", F.row_number().over(w)).filter(F.col("r") <= k)
                .groupBy("user_idx").agg(F.collect_list("item_idx").alias("recommended")))

    # Popularity: products with the most ratings in training, minus ones the user has seen
    popular = train.groupBy("item_idx").count().orderBy(F.desc("count")).limit(k + 200)
    pop = (users.crossJoin(popular).join(seen, ["user_idx", "item_idx"], "left_anti")
           .withColumn("r", F.row_number().over(Window.partitionBy("user_idx").orderBy(F.desc("count"))))
           .filter(F.col("r") <= k).groupBy("user_idx").agg(F.collect_list("item_idx").alias("recommended")))

    return {"k": k, "relevant_definition": "test rating >= 4",
            "als": score_topk(als_recs, relevant, k),
            "baseline_most_popular": score_topk(pop, relevant, k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ratings", type=int, default=5)
    ap.add_argument("--rank", type=int, default=10)
    ap.add_argument("--reg", type=float, default=0.3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--driver-memory", default="4g")
    args = ap.parse_args()

    src = PROCESSED_DIR / "ratings.parquet"
    require_file(src, "Run `python src/02_clean.py` first.")
    spark = (SparkSession.builder.appName("bda-als-baseline").master("local[*]")
             .config("spark.driver.memory", args.driver_memory)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    # Checkpointing writes to local disk through Hadoop, which needs winutils.exe on
    # Windows; skip it there (fine for this data size).
    on_windows = os.name == "nt"
    if not on_windows:
        spark.sparkContext.setCheckpointDir(str(PROCESSED_DIR / "_spark_checkpoints"))
    t0 = time.time()

    ratings = spark.read.parquet(str(src)).select("user_id", "parent_asin", F.col("rating").cast("float"))
    n_all = ratings.count()
    core = kcore(ratings, args.min_ratings)
    n_core = core.count()
    n_users = core.select("user_id").distinct().count()
    n_items = core.select("parent_asin").distinct().count()
    log.info("ratings: %s total -> %s after %d-core filter (%s users, %s products)",
             f"{n_all:,}", f"{n_core:,}", args.min_ratings, f"{n_users:,}", f"{n_items:,}")

    core = StringIndexer(inputCol="user_id", outputCol="user_idx").fit(core).transform(core)
    core = StringIndexer(inputCol="parent_asin", outputCol="item_idx").fit(core).transform(core)
    core = core.select(F.col("user_idx").cast("int"), F.col("item_idx").cast("int"), "rating")
    train, test = core.randomSplit([0.8, 0.2], seed=SEED)
    train.cache(); test.cache()

    # Bias baseline, then ALS on what the biases cannot explain
    global_mean = train.agg(F.avg("rating")).first()[0]
    user_b, item_b = fit_biases(train, global_mean)
    user_b.cache(); item_b.cache()
    train_res = add_bias(train, user_b, item_b, global_mean).withColumn("residual", F.col("rating") - F.col("baseline"))

    t_fit = time.time()
    als = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="residual", rank=args.rank,
              maxIter=args.iters, regParam=args.reg, nonnegative=False,
              coldStartStrategy="drop", checkpointInterval=-1 if on_windows else 5, seed=SEED)
    model = als.fit(train_res)
    fit_seconds = time.time() - t_fit

    preds = add_bias(model.transform(test), user_b, item_b, global_mean)
    item_mean = train.groupBy("item_idx").agg(F.avg("rating").alias("item_mean"))
    preds = (preds.withColumn("als_pred", F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col("baseline") + F.col("prediction"))))
             .withColumn("bias_pred", F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col("baseline"))))
             .withColumn("global_pred", F.lit(global_mean))
             .join(item_mean, "item_idx", "left")
             .withColumn("item_pred", F.coalesce("item_mean", F.lit(global_mean)))
             .cache())

    def ev(col, metric):
        return RegressionEvaluator(metricName=metric, labelCol="rating", predictionCol=col).evaluate(preds)

    scores = {name: {"rmse": round(ev(col, "rmse"), 4), "mae": round(ev(col, "mae"), 4)}
              for name, col in [("als_on_bias_residuals", "als_pred"), ("baseline_user_item_bias", "bias_pred"),
                                ("baseline_product_mean", "item_pred"), ("baseline_global_mean", "global_pred")]}
    scores["baseline_global_mean"]["value"] = round(global_mean, 3)

    ranking = ranking_metrics(model, item_b, train, test, k=10, n_users=2000)

    report = {
        "data": {"ratings_total": n_all, "min_ratings_filter": args.min_ratings,
                 "ratings_after_filter": n_core, "users": n_users, "products": n_items,
                 "density_pct": round(100 * n_core / (n_users * n_items), 4),
                 "train_rows": train.count(), "test_rows": test.count(),
                 "test_rows_scored": preds.count()},
        "params": {"rank": args.rank, "regParam": args.reg, "maxIter": args.iters,
                   "bias_damping": DAMPING, "seed": SEED},
        "rating_prediction": scores,
        "ranking": ranking,
        "timing_seconds": {"als_fit": round(fit_seconds, 1), "total": round(time.time() - t0, 1)},
        "spark_version": spark.version,
    }
    write_json(report, REPORTS_DIR / "als_baseline.json")
    for name, v in scores.items():
        log.info("%-26s RMSE %.4f  MAE %.4f", name, v["rmse"], v["mae"])
    for name in ["als", "baseline_most_popular"]:
        log.info("%-26s Precision@10 %.4f  Recall@10 %.4f", name,
                 ranking[name]["precision_at_k"], ranking[name]["recall_at_k"])
    log.info("report -> reports/als_baseline.json")
    spark.stop()


if __name__ == "__main__":
    main()
