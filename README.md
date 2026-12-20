# Amazon Video Games Recommendation Pipeline

KD44103 Big Data and Analytics, Group Assignment (Topic C), Group 4, UMS FKI.

An end-to-end big data pipeline on the Amazon Reviews 2023 Video Games dataset
(4.6M reviews, 137K products): streaming ingestion of semi-structured JSONL,
cleaning, SQL storage, exploratory analysis and sentiment scoring in R, ALS
collaborative filtering in Apache Spark (tuned explicit and implicit models), an R
baseline, a runtime comparison of R and Spark, and a results dashboard.

```
JSONL.gz -> 01_ingest -> 02_clean -> 03_load_sql -> SQLite DB -> 04_eda.R ---------> figures
 (raw)       Parquet      Parquet                       |
                            |                           +-> 06_sentiment.R (AFINN) -> review_sentiment table
                            |                           +-> 08_r_baseline.R (recommenderlab) -> R metrics
                            +-> 05_als_baseline (Spark, preliminary)
                            +-> 07_als_tuning (Spark: explicit grid + implicit ALS) -> best parameters
                            |        +-> 09_sentiment_als (sentiment-adjusted ALS vs plain)
                            |        +-> 11_recommend (top-10 lists with product titles)
                            +-> 10_scaling (Spark) + 10_scaling_r.R (R) -> runtime vs data size

reports/*.json, *.csv  ->  dashboard.Rmd  ->  dashboard.html (8 figures)
```

## Status

| Phase | Status |
|---|---|
| Phase 1: Proposal | Done (`BDA-group-project-phase-1-proposal.pdf`) |
| Phase 2: Ingestion, storage, cleaning, EDA, preliminary model (steps 1-5) | Done, run on the full dataset |
| Phase 3: Tuned models, sentiment, R baseline, scaling test, recommendations, dashboard (steps 6-11) | Completed; full pipeline executed and final deliverables prepared |

## Folder structure

```
src/
  common.py            shared paths and helpers
  01_ingest.py         stream JSONL.gz -> Parquet, flatten nested metadata, quality report
  02_clean.py          cleaning rules, duplicates, price/date parsing, ratings matrix
  03_load_sql.py       build SQLite DB, load in batches, index, validate
  04_eda.R             ggplot2 figures from SQL aggregates
  05_als_baseline.py   preliminary Spark ALS vs baselines (Phase 2)
  06_sentiment.R       tidytext AFINN score per review -> table review_sentiment
  07_als_tuning.py     explicit ALS grid (rank x regParam) + implicit ALS (rank x alpha)
  08_r_baseline.R      recommenderlab UBCF / IBCF / POPULAR on a user sample
  09_sentiment_als.py  does sentiment-adjusted rating help ALS?
  10_scaling.py        Spark runtimes on 1% to 100% of the data, writes the shared dataset
  10_scaling_r.R       R runtimes on the same data, merges into reports/scaling.csv
  11_recommend.py      top-10 recommendations with titles for a sample of users
sql/
  schema.sql           tables: products, product_categories, users, reviews, ratings
  indexes.sql          indexes created after the bulk load
  validation_queries.sql  checks run after loading
dashboard.Rmd          results dashboard (knits to dashboard.html)
outputs/figures/       EDA figures (PNG, 300 dpi)
outputs/recommendations_sample.csv   top-10 lists (step 11)
reports/               JSON/CSV reports written by each step
data/                  not in Git - raw, interim, processed and db/ live here
pipeline.py            run everything with one command (any OS)
```

## Setup

### 1. Get the data
Download these two files from <https://amazon-reviews-2023.github.io/> (Video_Games)
and put them in `data/raw/` without unzipping:

```
data/raw/Video_Games.jsonl.gz        (~814 MB)
data/raw/meta_Video_Games.jsonl.gz   (~103 MB)
```

### 2. Python (3.10 or newer)
```
pip install -r requirements.txt
```

### 3. R (4.2 or newer)
```r
install.packages(c("DBI", "RSQLite", "ggplot2", "dplyr", "scales",       # steps 4, 6
                   "tidytext", "textdata",                                # step 6
                   "Matrix", "recommenderlab",                            # steps 8, 10
                   "rmarkdown", "knitr", "tidyr", "jsonlite"))            # dashboard
```
Two one-off notes:

- **AFINN lexicon (step 6).** `textdata` asks permission before downloading it, and cannot ask
  inside `Rscript`. Run this once in an interactive R console and answer `1`:
  `tidytext::get_sentiments("afinn")`
- **recommenderlab on older R.** The newest release may not exist for your R version. On R 4.4,
  install version 1.0.6 from CRAN's Windows binaries
  (`https://cran.r-project.org/bin/windows/contrib/4.4/`) and its dependencies
  (`arules`, `proxy`, `registry`, `matrixStats`, `irlba`, `recosystem`).

### 4. Java (for Spark, steps 5, 7, 9, 10, 11)
Install **Java 17** (e.g. Eclipse Temurin 17) and set `JAVA_HOME` to its folder.
Check with `java -version`.

Windows note: the Spark steps skip checkpointing on Windows, so `winutils.exe` is not needed.

## Running

From the repo root (in Anaconda Prompt, Command Prompt, PowerShell or a terminal):

```
python pipeline.py                  # all steps, 1 to 11
python pipeline.py --from 6         # resume from step 6
python pipeline.py --only 7         # just the ALS tuning
python pipeline.py --limit 100000   # quick test: ingest only the first 100k reviews
```

Before starting, it checks the data files, Python packages, R (found even when it
is not on PATH) and its packages, and Java, and tells you exactly what is missing.
If a step fails, it stops and prints the `--from` command to resume.

Build the dashboard after the pipeline has finished:

```
Rscript -e "rmarkdown::render('dashboard.Rmd')"
```

Or run the steps yourself, one at a time:

| Step | Command | Output |
|---|---|---|
| 1 | `python src/01_ingest.py` | `data/interim/*.parquet`, `reports/ingest_quality.json` |
| 2 | `python src/02_clean.py` | `data/processed/*.parquet`, `reports/cleaning_report.json` |
| 3 | `python src/03_load_sql.py` | `data/db/video_games.db`, `reports/sql_validation.json` |
| 4 | `Rscript src/04_eda.R` | `outputs/figures/*.png`, `reports/eda_summary.csv` |
| 5 | `python src/05_als_baseline.py` | `reports/als_baseline.json` |
| 6 | `Rscript src/06_sentiment.R [max_reviews]` | table `review_sentiment`, `reports/sentiment_by_rating.csv`, `reports/sentiment_summary.csv` |
| 7 | `python src/07_als_tuning.py [--quick]` | `reports/als_tuning.json`, `reports/als_tuning_grid.csv` |
| 8 | `Rscript src/08_r_baseline.R [n_users]` | `reports/r_baseline.csv` |
| 9 | `python src/09_sentiment_als.py` | `reports/sentiment_als.json`, `data/processed/sentiment.parquet` |
| 10 | `python src/10_scaling.py`, then `Rscript src/10_scaling_r.R [timeout_s]` | `reports/scaling_spark.csv`, `reports/scaling.csv` |
| 11 | `python src/11_recommend.py [--users N]` | `outputs/recommendations_sample.csv` |

Steps 6 to 11 need the outputs of earlier steps: 6 needs step 3; 7 needs step 2; 9 needs steps 6 and 7;
11 needs step 7. `pipeline.py` runs them in a working order. Steps 1-3 need about 3 GB of RAM, and you
need about 8 GB of free disk for the interim and processed files and the database. On the full dataset
steps 1-11 took about 75 minutes on a 12-thread laptop, most of it in tuning (step 7) and the R timing (step 10).

Randomised operations use fixed seeds (42) where applicable to support reproducibility. Deterministic SQL-based selections use fixed ordering or selection rules.
## Method in brief

- **Split.** Ratings are filtered to users and products with at least 5 ratings (the "5-core": 828,982
  ratings), then split 70/10/20 into train, validation and test. Tuning uses the validation set only.
- **Explicit ALS** is trained on the residuals of a damped user + product bias model, because plain ALS
  has no bias terms and shrinks predictions on sparse data. Predictions are clipped to 1-5.
- **Implicit ALS** (`implicitPrefs=True`) treats every review as a positive signal, which suits top-10 ranking.
- **Ranking metrics.** Precision@10 and Recall@10 on a fixed-seed sample of users; a product is relevant if the
  held-out rating is 4 or more; products the user already rated are never recommended.
- **Sentiment.** AFINN scores each word from -5 to +5; the review score is the mean over matched words.
  It is a bag-of-words score, so negation ("not good") is not handled. Ratings are nudged as
  `clip(rating + lambda * score, 1, 5)`; lambda is tuned on validation, and the test table compares plain with the
  best non-zero lambda.
- **R baseline** uses a user sample because recommenderlab cannot hold the full matrix in memory;
  that limit is part of the case for Spark. Its numbers are not directly comparable with the Spark ones.
- **Scaling test** compares Spark ALS with recommenderlab IBCF on 1, 2.5, 5, 10, 25, 50 and 100% of the 5-core ratings (the sizes below 10% show
  the R curve before IBCF exceeds its 600 s limit).
  The algorithms differ, because R has no ALS in recommenderlab.

## Results

### Phase 2 (full dataset)

| Check | Result |
|---|---|
| Reviews ingested | 4,624,615 (0 JSON errors) |
| Products ingested | 137,269 |
| Exact duplicate reviews removed | 53,653 |
| Reviews after cleaning | 4,570,962 |
| Unique user-product ratings | 4,555,500 |
| Reviews without matching product | 0 |
| SQL validation | all checks passed |
| User-item matrix sparsity | 99.9988% empty |

Preliminary ALS (users and products with 5+ ratings; 828,982 ratings; 80/20 split):

| Model | RMSE | MAE |
|---|---|---|
| Global mean | 1.192 | 0.937 |
| Product mean | 1.156 | 0.866 |
| User + product bias | **1.065** | **0.787** |
| ALS on bias residuals (rank 10, reg 0.3) | 1.079 | 0.790 |

| Top-10 ranking | Precision@10 | Recall@10 |
|---|---|---|
| ALS | 0.00035 | 0.0013 |
| Most popular products | 0.0058 | 0.0312 |

### Phase 3 (full dataset)

Test set of the 5-core data (70/10/20 split). Ranking metrics use 2,000 sampled users.

| Model | RMSE | MAE | Precision@10 | Recall@10 |
|---|---|---|---|---|
| Global mean | 1.192 | 0.937 | | |
| Product mean | 1.161 | 0.867 | | |
| User + product bias | 1.070 | 0.793 | | |
| Most popular | | | 0.0062 | 0.0319 |
| Explicit ALS, tuned (rank 50, reg 0.5) | **1.070** | 0.793 | 0.0005 | 0.0030 |
| Implicit ALS, tuned (rank 50, alpha 40) | | | **0.0180** | **0.0945** |

Sentiment (separate run of step 9; plain model repeated for a like-for-like comparison):

| Model | RMSE | MAE | Precision@10 | Recall@10 |
|---|---|---|---|---|
| Explicit ALS, plain | 1.073 | 0.794 | 0.0005 | 0.0024 |
| Explicit ALS + sentiment (lambda 0.1) | 1.075 | 0.787 | 0.0004 | 0.0015 |
| Implicit ALS, plain | | | 0.0174 | 0.0957 |
| Implicit ALS + sentiment (lambda 0.1) | | | 0.0176 | 0.0969 |

R baseline (recommenderlab; 3,643-user sample, so not directly comparable with the tables above):

| Model | RMSE | MAE | Precision@10 | Recall@10 |
|---|---|---|---|---|
| POPULAR | 1.061 | 0.697 | 0.0083 | 0.0459 |
| IBCF | 1.172 | 0.828 | 0.0013 | 0.0107 |
| UBCF | 1.170 | 0.847 | 0.0025 | 0.0132 |

IBCF and UBCF could not score about 70% of the held-out ratings, which fall back to the training mean.

Scaling (12 logical cores; R limited to 600 s per size):

| Data size | Ratings | Spark ALS (s) | R IBCF (s) | Speedup (R / Spark) |
|---|---|---|---|---|
| 1% | 8,339 | 23.9 | 517.1 | 21.6 |
| 2.5% | 20,942 | 22.9 | did not finish | |
| 5% | 41,800 | 24.1 | skipped | |
| 10% | 83,089 | 23.2 | skipped | |
| 25% | 207,391 | 22.4 | skipped | |
| 50% | 415,118 | 22.4 | skipped | |
| 100% | 828,982 | 17.3 | skipped | |

## Team

| Member | Matric | Phase 2 responsibility | Phase 3 responsibility | Files |
|---|---|---|---|---|
| Alan Syahmi bin Sanih @ Sani | BI23110344 | Data ingestion and cleaning | Presents Phase 1; own reflection | `01_ingest.py`, `02_clean.py` |
| Mohammad Nur Shamir bin Affandi | BI23110189 | SQL storage | Presents Phase 2; own reflection | `03_load_sql.py`, `sql/` |
| Mohd Asran bin Lataga | BI23110327 | EDA | Sentiment, R baseline, R timing, dashboard, report editing | `04_eda.R`, `06_sentiment.R`, `08_r_baseline.R`, `10_scaling_r.R`, `dashboard.Rmd` |
| Adib Muazzam bin Adnan | BI23110346 | Preliminary modelling | Spark modelling, scaling, recommendations, pipeline | `05_als_baseline.py`, `07_als_tuning.py`, `09_sentiment_als.py`, `10_scaling.py`, `11_recommend.py`, `pipeline.py` |

## AI usage

Code in `src/`, `sql/`, `dashboard.Rmd` and `pipeline.py` was written with AI assistance
(Claude, Anthropic). Each file is labelled `AI-assisted (Claude), <date>` at the top
(2026-12-03 for Phase 2, 2026-12-06 for Phase 3), as the assignment requires. Every team member should be able to explain the files they
own. Report text and the dashboard interpretations must be written in the team's own words. Data source: Hou
et al. (2024), *Bridging Language and Items for Retrieval and Recommendation*, Amazon Reviews 2023.
