# AI-assisted (Claude), 2026-12-06
# Phase 3 - Step 8: R baseline with recommenderlab (owner: Asran).
#
# UBCF, IBCF and POPULAR on a user sample small enough for R's memory, scored with the
# Uses the same random 20% test fraction as the Spark baselines,
# but a different data sample and evaluation-user set.
#   - random 80/20 split of the ratings (test rows whose user or product has no training
#     rating are dropped, like Spark's coldStartStrategy = "drop")
#   - RMSE / MAE on the held-out ratings; products a model cannot score fall back to the
#     training mean (share reported as share_filled)
#   - Precision@10 / Recall@10 for up to 1000 users, relevant = held-out rating >= 4,
#     products already rated in training are never recommended
# The full 4.5M-rating matrix does not fit in R; that limit is itself the case for Spark.
#
# Output : reports/r_baseline.csv
# Usage  : Rscript src/08_r_baseline.R [n_users]      (default 10000)
# Packages: DBI, RSQLite, Matrix, recommenderlab

suppressPackageStartupMessages({
  library(DBI)
  library(RSQLite)
  library(Matrix)
  library(recommenderlab)
})

db_path <- file.path("data", "db", "video_games.db")
if (!file.exists(db_path)) stop("Database not found: run `python src/03_load_sql.py` first.")
dir.create("reports", recursive = TRUE, showWarnings = FALSE)

args <- commandArgs(trailingOnly = TRUE)
n_users <- if (length(args) >= 1) as.integer(args[1]) else 10000L
if (is.na(n_users) || n_users < 100) stop("n_users must be a number >= 100, e.g. 5000")
MIN_RATINGS <- 5L   # same k-core as the Spark steps
SEED <- 42
set.seed(SEED)

# --- 1. sample users, fetch their ratings ------------------------------------
con <- dbConnect(RSQLite::SQLite(), db_path)
cand <- dbGetQuery(con, sprintf("SELECT user_id FROM users WHERE n_reviews >= %d", MIN_RATINGS))$user_id
if (length(cand) < n_users) n_users <- length(cand)
pick <- cand[sample.int(length(cand), n_users)]
dbWriteTable(con, "tmp_sample_users", data.frame(user_id = pick), temporary = TRUE, overwrite = TRUE)
rt <- dbGetQuery(con, "SELECT r.user_id, r.parent_asin, r.rating
                       FROM ratings r JOIN tmp_sample_users t USING (user_id)")
dbDisconnect(con)

# k-core inside the sample (each drop affects the other side, so repeat)
for (pass in 1:3) {
  rt <- rt[rt$user_id %in% names(which(table(rt$user_id) >= MIN_RATINGS)), ]
  rt <- rt[rt$parent_asin %in% names(which(table(rt$parent_asin) >= MIN_RATINGS)), ]
}
if (nrow(rt) < 1000) stop("Sample too small after the 5-core filter; use a larger n_users.")
message(sprintf("sample: %s ratings, %s users, %s products",
                format(nrow(rt), big.mark = ","), length(unique(rt$user_id)), length(unique(rt$parent_asin))))

# --- 2. split ratings 80/20, build the training matrix -----------------------
rt$u <- as.integer(factor(rt$user_id))
rt$i <- as.integer(factor(rt$parent_asin))
u_lab <- levels(factor(rt$user_id)); i_lab <- levels(factor(rt$parent_asin))
is_test <- runif(nrow(rt)) < 0.2
train <- rt[!is_test, ]
test  <- rt[is_test, ]
cold  <- !(test$u %in% train$u) | !(test$i %in% train$i)
test  <- test[!cold, ]
mu <- mean(train$rating)

sm <- sparseMatrix(i = train$u, j = train$i, x = as.numeric(train$rating),
                   dims = c(length(u_lab), length(i_lab)), dimnames = list(u_lab, i_lab))
train_rm <- as(sm, "realRatingMatrix")

# users for the top-10 evaluation: have at least one held-out rating >= 4
rel_rows <- test[test$rating >= 4, ]
ev_users <- sort(unique(rel_rows$u))
ev_users <- ev_users[sample.int(length(ev_users), min(1000L, length(ev_users)))]
relevant <- split(i_lab[rel_rows$i], u_lab[rel_rows$u])

evaluate <- function(name, method, params = list()) {
  message("fitting ", name, " ...")
  t0 <- Sys.time()
  rec <- Recommender(train_rm, method, parameter = params)

  rmse <- mae <- filled <- NA_real_
  pred <- tryCatch({
    pm <- as(predict(rec, train_rm, type = "ratings"), "matrix")
    pm[cbind(test$u, test$i)]
  }, error = function(e) { message("  no rating predictions for ", name, ": ", conditionMessage(e)); NULL })
  if (!is.null(pred)) {
    na <- is.na(pred)
    pred[na] <- mu
    pred <- pmin(5, pmax(1, pred))
    rmse <- sqrt(mean((pred - test$rating)^2))
    mae <- mean(abs(pred - test$rating))
    filled <- mean(na)
  }

  top <- as(predict(rec, train_rm[ev_users, ], n = 10, type = "topNList"), "list")
  # IBCF/UBCF name the lists "0", "1", ... instead of by user; the order follows ev_users
  stopifnot(length(top) == length(ev_users))
  names(top) <- u_lab[ev_users]
  hits <- vapply(u_lab[ev_users], function(u) length(intersect(top[[u]], relevant[[u]])), numeric(1))
  n_rel <- vapply(u_lab[ev_users], function(u) length(relevant[[u]]), numeric(1))
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  message(sprintf("  %s: RMSE %.4f MAE %.4f P@10 %.4f R@10 %.4f (%.0fs)", name, rmse, mae,
                  mean(hits / 10), mean(hits / n_rel), secs))
  data.frame(model = name, n_users = length(u_lab), n_products = length(i_lab),
             train_ratings = nrow(train), test_ratings = nrow(test), test_dropped_cold = sum(cold),
             rmse = rmse, mae = mae, share_filled = filled,
             precision_at_10 = mean(hits / 10), recall_at_10 = mean(hits / n_rel),
             users_evaluated = length(ev_users), seconds = secs)
}

res <- rbind(
  evaluate("R POPULAR", "POPULAR"),
  evaluate("R IBCF",    "IBCF", list(k = 30)),
  evaluate("R UBCF",    "UBCF", list(nn = 30, method = "cosine"))
)
write.csv(res, file.path("reports", "r_baseline.csv"), row.names = FALSE)
print(res[, c("model", "rmse", "mae", "precision_at_10", "recall_at_10", "seconds")])
message("saved reports/r_baseline.csv")
