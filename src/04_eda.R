# AI-assisted (Claude), 2026-12-03
# Phase 2 - Step 4: Exploratory data analysis with ggplot2 (owner: Asran).
#
# Reads aggregates straight from the SQLite database built in step 3, so R
# never has to load the full 4.6M-row review table. Saves five figures to
# outputs/figures/ and the headline numbers to reports/eda_summary.csv.
# Interpretations of each figure are written by the team in the report.
#
# Usage (from the repo root):  Rscript src/04_eda.R
# Packages: DBI, RSQLite, ggplot2, dplyr, scales

suppressPackageStartupMessages({
  library(DBI)
  library(RSQLite)
  library(ggplot2)
  library(dplyr)
  library(scales)
})

db_path  <- file.path("data", "db", "video_games.db")
fig_dir  <- file.path("outputs", "figures")
rep_dir  <- "reports"
if (!file.exists(db_path)) stop("Database not found: run `python src/03_load_sql.py` first.")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(rep_dir, recursive = TRUE, showWarnings = FALSE)

con <- dbConnect(RSQLite::SQLite(), db_path, flags = RSQLite::SQLITE_RO)
on.exit(dbDisconnect(con), add = TRUE)
q <- function(sql) dbGetQuery(con, sql)

# Monochrome theme for publication-quality figures
ink   <- "#2B2B2B"
mid   <- "#8A8A8A"
light <- "#C9C9C9"
theme_report <- function() {
  theme_minimal(base_size = 11) +
    theme(
      plot.title       = element_text(face = "bold", size = 13, colour = ink),
      plot.subtitle    = element_text(size = 10, colour = "#555555", margin = margin(b = 8)),
      plot.caption     = element_text(size = 8, colour = "#777777", hjust = 0),
      axis.title       = element_text(size = 10, colour = "#444444"),
      axis.text        = element_text(colour = "#555555"),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = "#E6E6E6", linewidth = 0.3),
      strip.text       = element_text(face = "bold", colour = ink, hjust = 0),
      plot.title.position = "plot",
      plot.caption.position = "plot"
    )
}
save_fig <- function(p, name, w = 7, h = 4.5) {
  path <- file.path(fig_dir, name)
  ok <- tryCatch({
    ggsave(path, p, width = w, height = h, dpi = 300, bg = "white")
    TRUE
  }, error = function(e) FALSE)
  if (!ok) stop(sprintf(paste0(
    "Cannot write %s - it is probably open in another program (Photos, Clipchamp, Word, PowerPoint).\n",
    "  Close it there, then run:  python pipeline.py --from 4"), path), call. = FALSE)
  message("saved ", name)
}
src_caption <- "Source: Amazon Reviews 2023, Video Games category (McAuley Lab). Cleaned data, Group 4."
summary_rows <- list()
add_stat <- function(metric, value) summary_rows[[length(summary_rows) + 1]] <<- data.frame(metric = metric, value = value)

# ---------------------------------------------------------------------------
# Figure 1: Rating distribution (structured data)
# ---------------------------------------------------------------------------
ratings <- q("SELECT rating, COUNT(*) AS n FROM reviews GROUP BY rating ORDER BY rating") |>
  mutate(share = n / sum(n))
n_reviews <- sum(ratings$n)
mean_rating <- sum(ratings$rating * ratings$n) / n_reviews
add_stat("reviews_total", n_reviews)
add_stat("mean_rating", round(mean_rating, 3))
for (i in seq_len(nrow(ratings))) add_stat(paste0("share_", ratings$rating[i], "_star_pct"), round(100 * ratings$share[i], 1))

p1 <- ggplot(ratings, aes(factor(rating), share)) +
  geom_col(fill = ink, width = 0.7) +
  geom_text(aes(label = percent(share, accuracy = 0.1)), vjust = -0.5, size = 3.4, colour = ink) +
  scale_y_continuous(labels = percent_format(accuracy = 1), expand = expansion(mult = c(0, 0.1))) +
  labs(title = "Ratings are heavily skewed towards five stars",
       subtitle = sprintf("Share of %s reviews by star rating; mean rating %.2f",
                          comma(n_reviews), mean_rating),
       x = "Star rating", y = "Share of reviews", caption = src_caption) +
  theme_report() + theme(panel.grid.major.x = element_blank())
save_fig(p1, "fig1_rating_distribution.png")

# ---------------------------------------------------------------------------
# Figure 2: Interaction sparsity - ratings per user and per item
# ---------------------------------------------------------------------------
bucket_sql <- function(group_col) sprintf("
  SELECT CASE WHEN n = 1 THEN '1'
              WHEN n = 2 THEN '2'
              WHEN n <= 5 THEN '3-5'
              WHEN n <= 10 THEN '6-10'
              WHEN n <= 50 THEN '11-50'
              ELSE '51+' END AS bucket,
         COUNT(*) AS entities
  FROM (SELECT %s, COUNT(*) AS n FROM ratings GROUP BY %s)
  GROUP BY bucket", group_col, group_col)
levels_b <- c("1", "2", "3-5", "6-10", "11-50", "51+")
sparse <- bind_rows(
  q(bucket_sql("user_id"))     |> mutate(who = "Users"),
  q(bucket_sql("parent_asin")) |> mutate(who = "Products")
) |>
  group_by(who) |> mutate(share = entities / sum(entities)) |> ungroup() |>
  mutate(bucket = factor(bucket, levels = levels_b), who = factor(who, levels = c("Users", "Products")))

dims <- q("SELECT COUNT(*) AS n, COUNT(DISTINCT user_id) AS u, COUNT(DISTINCT parent_asin) AS i FROM ratings")
sparsity <- 1 - dims$n / (as.numeric(dims$u) * dims$i)
one_rating_users <- sparse |> filter(who == "Users", bucket == "1") |> pull(share)
add_stat("unique_user_item_ratings", dims$n)
add_stat("unique_users", dims$u)
add_stat("unique_products_rated", dims$i)
add_stat("matrix_sparsity_pct", round(100 * sparsity, 4))
add_stat("users_with_one_rating_pct", round(100 * one_rating_users, 1))
add_stat("products_with_one_rating_pct", round(100 * (sparse |> filter(who == "Products", bucket == "1") |> pull(share)), 1))

p2 <- ggplot(sparse, aes(bucket, share)) +
  geom_col(fill = ink, width = 0.7) +
  geom_text(aes(label = ifelse(share < 0.001, "<0.1%", percent(share, accuracy = 0.1))), vjust = -0.5, size = 3.1, colour = ink) +
  facet_wrap(~ who, nrow = 1) +
  scale_y_continuous(labels = percent_format(accuracy = 1), expand = expansion(mult = c(0, 0.12))) +
  labs(title = "Most users rate only one product: a sparse, cold-start-prone matrix",
       subtitle = sprintf("Distribution of ratings per user and per product; %s users x %s products, %.4f%% of cells empty",
                          comma(dims$u), comma(dims$i), 100 * sparsity),
       x = "Number of ratings", y = "Share of users / products", caption = src_caption) +
  theme_report() + theme(panel.grid.major.x = element_blank())
save_fig(p2, "fig2_interaction_sparsity.png", w = 8.5)

# ---------------------------------------------------------------------------
# Figure 3: Review volume over time
# ---------------------------------------------------------------------------
monthly <- q("SELECT substr(review_time, 1, 7) AS ym, COUNT(*) AS n FROM reviews GROUP BY ym ORDER BY ym") |>
  mutate(month = as.Date(paste0(ym, "-01"))) |>
  filter(month >= as.Date("2000-01-01"))
peak <- monthly[which.max(monthly$n), ]
yearly <- q("SELECT substr(review_time, 1, 4) AS yr, COUNT(*) AS n FROM reviews GROUP BY yr ORDER BY yr")
add_stat("first_review_month_plotted", min(monthly$ym))
add_stat("last_review_month", max(monthly$ym))
add_stat("peak_month", peak$ym)
add_stat("peak_month_reviews", peak$n)
add_stat("busiest_year", yearly$yr[which.max(yearly$n)])
add_stat("busiest_year_reviews", max(yearly$n))

p3 <- ggplot(monthly, aes(month, n)) +
  geom_line(colour = ink, linewidth = 0.6) +
  annotate("point", x = peak$month, y = peak$n, colour = ink, size = 2.2) +
  annotate("text", x = peak$month, y = peak$n, label = paste0("Peak: ", format(peak$month, "%b %Y"), " (", comma(peak$n), ")"),
           hjust = 1.05, vjust = 0.3, size = 3.2, colour = ink) +
  scale_x_date(date_breaks = "2 years", date_labels = "%Y", expand = expansion(mult = 0.01)) +
  scale_y_continuous(labels = comma, expand = expansion(mult = c(0, 0.08))) +
  labs(title = "Review activity grew sharply in the 2010s",
       subtitle = "Number of reviews per month, 2000 onwards (data collection ends September 2023, hence the final drop)",
       x = NULL, y = "Reviews per month", caption = src_caption) +
  theme_report()
save_fig(p3, "fig3_reviews_over_time.png", w = 8)

# ---------------------------------------------------------------------------
# Figure 4: Average rating by platform (joins semi-structured metadata)
# ---------------------------------------------------------------------------
plat <- q("
  SELECT p.platform, COUNT(*) AS n, AVG(r.rating) AS avg_rating,
         AVG(r.rating * r.rating) - AVG(r.rating) * AVG(r.rating) AS var_rating
  FROM reviews r JOIN products p ON p.parent_asin = r.parent_asin
  WHERE p.platform IS NOT NULL
  GROUP BY p.platform
  ORDER BY n DESC LIMIT 12") |>
  mutate(se = sqrt(var_rating / n), lo = avg_rating - 1.96 * se, hi = avg_rating + 1.96 * se,
         label = sprintf("%s  (n = %s)", platform, comma(n)),
         label = reorder(label, avg_rating))
add_stat("highest_rated_platform_top12", as.character(plat$platform[which.max(plat$avg_rating)]))
add_stat("highest_platform_avg", round(max(plat$avg_rating), 2))
add_stat("lowest_rated_platform_top12", as.character(plat$platform[which.min(plat$avg_rating)]))
add_stat("lowest_platform_avg", round(min(plat$avg_rating), 2))

p4 <- ggplot(plat, aes(avg_rating, label)) +
  geom_vline(xintercept = mean_rating, colour = mid, linetype = "dashed", linewidth = 0.4) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0, orientation = "y", colour = mid, linewidth = 0.5) +
  geom_point(colour = ink, size = 2.6) +
  annotate("text", x = mean_rating, y = 0.6, label = sprintf("overall mean %.2f", mean_rating),
           hjust = -0.05, size = 3, colour = "#555555") +
  scale_x_continuous(limits = c(3.6, 4.45), breaks = seq(3.6, 4.4, 0.2)) +
  labs(title = "Average rating differs by platform",
       subtitle = "Mean star rating for the 12 most-reviewed platforms, with 95% confidence intervals",
       x = "Mean rating (1-5 stars)", y = NULL, caption = src_caption) +
  theme_report() + theme(panel.grid.major.y = element_blank())
save_fig(p4, "fig4_rating_by_platform.png", w = 8, h = 5)

# ---------------------------------------------------------------------------
# Figure 5: Review length by rating (unstructured text)
# ---------------------------------------------------------------------------
len <- q("SELECT rating, review_words FROM reviews WHERE has_text = 1")
len_sum <- len |>
  group_by(rating) |>
  summarise(median = median(review_words), q1 = quantile(review_words, 0.25),
            q3 = quantile(review_words, 0.75), n = n(), .groups = "drop")
for (i in seq_len(nrow(len_sum))) add_stat(paste0("median_words_", len_sum$rating[i], "_star"), len_sum$median[i])

p5 <- ggplot(len_sum, aes(factor(rating), median)) +
  geom_linerange(aes(ymin = q1, ymax = q3), colour = light, linewidth = 6) +
  geom_point(colour = ink, size = 2.8) +
  geom_text(aes(label = median), hjust = -0.9, size = 3.3, colour = ink) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.05)), limits = c(0, NA)) +
  labs(title = "Five-star reviews are the shortest; critical reviews say more",
       subtitle = "Median words per review by star rating; bars show the middle 50% (interquartile range)",
       x = "Star rating", y = "Words per review", caption = src_caption) +
  theme_report() + theme(panel.grid.major.x = element_blank())
save_fig(p5, "fig5_review_length_by_rating.png")

# ---------------------------------------------------------------------------
# Extra numbers for the progress report
# ---------------------------------------------------------------------------
vp <- q("SELECT verified_purchase, COUNT(*) AS n, AVG(rating) AS avg FROM reviews GROUP BY 1")
add_stat("verified_share_pct", round(100 * vp$n[vp$verified_purchase == 1] / sum(vp$n), 1))
add_stat("verified_avg_rating", round(vp$avg[vp$verified_purchase == 1], 2))
add_stat("unverified_avg_rating", round(vp$avg[vp$verified_purchase == 0], 2))
it <- q("SELECT p.item_type, COUNT(*) AS n FROM reviews r JOIN products p ON p.parent_asin = r.parent_asin GROUP BY 1")
for (i in seq_len(nrow(it))) add_stat(paste0("reviews_item_type_", ifelse(is.na(it$item_type[i]), "unknown", it$item_type[i])), it$n[i])

summary_df <- do.call(rbind, summary_rows)
write.csv(summary_df, file.path(rep_dir, "eda_summary.csv"), row.names = FALSE)
message("summary -> reports/eda_summary.csv")
