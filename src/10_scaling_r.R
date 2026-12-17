# AI-assisted (Claude), 2026-12-06
# Phase 3 - Step 10 (R side): runtime vs data size with recommenderlab IBCF (owner: Asran).
#
# Same rows and train/test flags as the Spark run (data/processed/scaling_ratings.csv, written
# by src/10_scaling.py): fit IBCF (k = 30) on 1/2.5/5/10/25/50/100% of the ratings, predict the held-out
# ratings in batches of users (to keep the dense prediction matrix small), report RMSE and time.
# Timing covers matrix build + fit + predict + RMSE, not reading the CSV.
#
# If a size fails (out of memory) or exceeds the time limit, it is recorded as failed and the
# larger sizes are skipped. That limit is the evidence for needing Spark.
#
# Merges with reports/scaling_spark.csv into reports/scaling.csv, speedup = Time_R / Time_Spark.
#
# Usage: Rscript src/10_scaling_r.R [timeout_seconds]     (default 600 per size)
# Packages: Matrix, recommenderlab

suppressPackageStartupMessages({
  library(Matrix)
  library(recommenderlab)
})

csv_path   <- file.path("data", "processed", "scaling_ratings.csv")
spark_path <- file.path("reports", "scaling_spark.csv")
if (!file.exists(csv_path) || !file.exists(spark_path)) {
  stop("Run `python src/10_scaling.py` first (it writes the shared dataset and the Spark timings).")
}
args <- commandArgs(trailingOnly = TRUE)
timeout <- if (length(args) >= 1) as.numeric(args[1]) else 600
if (is.na(timeout) || timeout <= 0) stop("timeout_seconds must be a positive number")

all <- read.csv(csv_path)
all$user_idx <- all$user_idx + 1L      # Spark ids start at 0
all$item_idx <- all$item_idx + 1L
fractions <- c(0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 1.00)

run_once <- function(frac) {
  sub <- all[all$u < frac, ]
  train <- sub[sub$is_test == 0, ]
  test  <- sub[sub$is_test == 1, ]
  # re-index to the ids present in this subset, so the matrix (and IBCF's item-item work)
  # grows with the data instead of always having the full 5-core dimensions
  us <- sort(unique(train$user_idx)); its <- sort(unique(train$item_idx))
  test <- test[test$user_idx %in% us & test$item_idx %in% its, ]          # drop cold start
  train_u <- match(train$user_idx, us); train_i <- match(train$item_idx, its)
  test_u  <- match(test$user_idx, us);  test_i  <- match(test$item_idx, its)
  mu <- mean(train$rating)

  t0 <- Sys.time()
  sm <- sparseMatrix(i = train_u, j = train_i, x = as.numeric(train$rating), dims = c(length(us), length(its)))
  rm <- as(sm, "realRatingMatrix")
  rec <- Recommender(rm, "IBCF", parameter = list(k = 30))

  users <- sort(unique(test_u))
  sq_err <- 0
  for (chunk in split(users, ceiling(seq_along(users) / 2000))) {
    pm <- as(predict(rec, rm[chunk, ], type = "ratings"), "matrix")
    keep <- test_u %in% chunk
    pred <- pm[cbind(match(test_u[keep], chunk), test_i[keep])]
    pred[is.na(pred)] <- mu
    pred <- pmin(5, pmax(1, pred))
    sq_err <- sq_err + sum((pred - test$rating[keep])^2)
  }
  list(ratings = nrow(sub), rmse = sqrt(sq_err / nrow(test)),
       seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")))
}

res <- data.frame()
failed <- FALSE
for (f in fractions) {
  if (failed) {
    res <- rbind(res, data.frame(fraction = f, r_seconds = NA, r_rmse = NA, r_status = "skipped (smaller size failed)"))
    next
  }
  message(sprintf("R IBCF on %d%% of the ratings ...", round(f * 100)))
  out <- tryCatch({
    setTimeLimit(elapsed = timeout, transient = TRUE)
    r <- run_once(f)
    setTimeLimit(elapsed = Inf)
    message(sprintf("  RMSE %.4f in %.1fs", r$rmse, r$seconds))
    data.frame(fraction = f, r_seconds = round(r$seconds, 2), r_rmse = round(r$rmse, 4), r_status = "ok")
  }, error = function(e) {
    setTimeLimit(elapsed = Inf)
    msg <- gsub("[\r\n,]+", " ", conditionMessage(e))
    message("  FAILED: ", msg)
    failed <<- TRUE
    data.frame(fraction = f, r_seconds = NA, r_rmse = NA, r_status = paste("failed:", substr(msg, 1, 80)))
  })
  res <- rbind(res, out)
  gc()
}

spark <- read.csv(spark_path)
merged <- merge(spark[, c("fraction", "ratings", "spark_seconds", "spark_rmse", "cores")], res, by = "fraction")
merged$speedup <- round(merged$r_seconds / merged$spark_seconds, 2)   # Time_R / Time_Spark
merged <- merged[order(merged$fraction), ]
write.csv(merged, file.path("reports", "scaling.csv"), row.names = FALSE)
print(merged)
message("saved reports/scaling.csv")
