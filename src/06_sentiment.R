# AI-assisted (Claude), 2026-12-06
# Phase 3 - Step 6: Review sentiment with tidytext + AFINN (owner: Asran).
#
# Scores every review (title + text) with the AFINN lexicon (words rated -5 to +5)
# and writes the result back to SQLite as table `review_sentiment`:
#   review_id, n_matched (AFINN words found), afinn_sum, afinn_mean (= sum / n_matched,
#   0 when no word matched, so range -5..+5)
# Also saves reports/sentiment_by_rating.csv (feeds dashboard figure 4) and
# reports/sentiment_summary.csv. Reviews are processed in chunks so R never holds all 4.5M.
#
# Known limit: bag-of-words, so "not good" scores positive (no negation handling).
#
# Usage (repo root):  Rscript src/06_sentiment.R [max_reviews]   e.g. 100000 for a quick test
# Packages: DBI, RSQLite, dplyr, tidytext, textdata

suppressPackageStartupMessages({
  library(DBI)
  library(RSQLite)
  library(dplyr)
  library(tidytext)
})

db_path <- file.path("data", "db", "video_games.db")
rep_dir <- "reports"
chunk   <- 100000L
if (!file.exists(db_path)) stop("Database not found: run `python src/03_load_sql.py` first.")
dir.create(rep_dir, recursive = TRUE, showWarnings = FALSE)

args <- commandArgs(trailingOnly = TRUE)
max_reviews <- if (length(args) >= 1) as.integer(args[1]) else Inf
if (is.na(max_reviews)) stop("max_reviews must be a number, e.g. 100000")

# AFINN comes from the textdata package and is downloaded once, then cached.
afinn <- tryCatch(get_sentiments("afinn"), error = function(e) NULL)
if (is.null(afinn)) {
  stop(paste0("Could not load the AFINN lexicon. Run this once in an R console and answer 1 (yes), ",
              "then run the pipeline again:\n    tidytext::get_sentiments(\"afinn\")"), call. = FALSE)
}

con <- dbConnect(RSQLite::SQLite(), db_path)
on.exit(dbDisconnect(con), add = TRUE)
invisible(dbExecute(con, "DROP TABLE IF EXISTS review_sentiment"))
invisible(dbExecute(con, "CREATE TABLE review_sentiment (
  review_id  INTEGER PRIMARY KEY REFERENCES reviews(review_id),
  n_matched  INTEGER NOT NULL,
  afinn_sum  REAL NOT NULL,
  afinn_mean REAL NOT NULL)"))

last_id <- 0L
done <- 0
t0 <- Sys.time()
repeat {
  n_take <- min(chunk, max_reviews - done)
  if (n_take <= 0) break
  rv <- dbGetQuery(con, sprintf(
    "SELECT review_id, title, text FROM reviews WHERE review_id > %d ORDER BY review_id LIMIT %d",
    last_id, as.integer(n_take)))
  if (nrow(rv) == 0) break
  last_id <- max(rv$review_id)

  rv$body <- paste(ifelse(is.na(rv$title), "", rv$title), ifelse(is.na(rv$text), "", rv$text))
  scored <- rv |>
    select(review_id, body) |>
    unnest_tokens(word, body) |>
    inner_join(afinn, by = "word") |>
    group_by(review_id) |>
    summarise(n_matched = n(), afinn_sum = sum(value), .groups = "drop")

  out <- rv |>
    select(review_id) |>
    left_join(scored, by = "review_id") |>
    mutate(n_matched  = coalesce(n_matched, 0L),
           afinn_sum  = coalesce(as.numeric(afinn_sum), 0),
           afinn_mean = ifelse(n_matched > 0, afinn_sum / n_matched, 0))
  dbWriteTable(con, "review_sentiment", out, append = TRUE)

  done <- done + nrow(rv)
  message(sprintf("scored %s reviews (%.1f min)", format(done, big.mark = ","),
                  as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}

# --- summaries (aggregated in SQL, so memory stays small) ---------------------
by_rating <- dbGetQuery(con, "
  SELECT r.rating,
         COUNT(*)                                        AS n_reviews,
         AVG(s.afinn_mean)                               AS mean_afinn,
         AVG(s.afinn_sum)                                AS mean_afinn_sum,
         AVG(s.afinn_sum > 0)                            AS share_positive,
         AVG(s.afinn_sum < 0)                            AS share_negative,
         AVG(s.n_matched = 0)                            AS share_no_match
  FROM reviews r JOIN review_sentiment s USING (review_id)
  GROUP BY r.rating ORDER BY r.rating")
write.csv(by_rating, file.path(rep_dir, "sentiment_by_rating.csv"), row.names = FALSE)

# Correlation is calculated on a deterministic hash-ordered sample
# of scored reviews to avoid ranking all 4.5M reviews in R.
smp <- dbGetQuery(con, "
  SELECT r.rating, s.afinn_mean FROM reviews r JOIN review_sentiment s USING (review_id)
  WHERE s.n_matched > 0 ORDER BY (r.review_id * 2654435761) % 1000003 LIMIT 500000")
summary <- data.frame(
  metric = c("reviews_scored", "reviews_with_a_matched_word", "pearson_rating_vs_afinn_mean",
             "spearman_rating_vs_afinn_mean"),
  value  = c(done,
             dbGetQuery(con, "SELECT COUNT(*) AS n FROM review_sentiment WHERE n_matched > 0")$n,
             cor(smp$rating, smp$afinn_mean),
             cor(smp$rating, smp$afinn_mean, method = "spearman")))
write.csv(summary, file.path(rep_dir, "sentiment_summary.csv"), row.names = FALSE)

print(by_rating)
print(summary)
message("table review_sentiment written; reports/sentiment_by_rating.csv, reports/sentiment_summary.csv")
