# Amazon Video Games Recommendation Pipeline

KT44102 Big Data and Analytics, Group Assignment (Topic C), Group 4, UMS FKI.

An end-to-end big data pipeline on the Amazon Reviews 2023 Video Games dataset
(4.6M reviews, 137K products): streaming ingestion of semi-structured JSONL,
cleaning, SQL storage, exploratory analysis in R, and ALS collaborative
filtering in Apache Spark.

```
JSONL.gz ──> 01_ingest ──> 02_clean ──> 03_load_sql ──> SQLite DB ──> 04_eda.R ──> figures
 (raw)        Parquet       Parquet                                 
                              └──────────────> 05_als_baseline (Spark) ──> metrics
```

## Status

| Phase | Status |
|---|---|
| Phase 1: Proposal | Done (`BDA-group-project-phase-1-proposal.pdf`) |
| Phase 2: Ingestion, storage, cleaning, EDA, preliminary model | Pipeline built and run on the full dataset |
| Phase 3: Tuned models, R baseline, scalability test, dashboard | Not started |

## Folder structure

```
src/
  common.py            shared paths and helpers
  01_ingest.py         stream JSONL.gz -> Parquet, flatten nested metadata, quality report
  02_clean.py          cleaning rules, duplicates, price/date parsing, ratings matrix
  03_load_sql.py       build SQLite DB, load in batches, index, validate
  04_eda.R             ggplot2 figures from SQL aggregates
  05_als_baseline.py   Spark MLlib ALS vs baselines (RMSE, MAE, Precision@10, Recall@10)
sql/
  schema.sql           tables: products, product_categories, users, reviews, ratings
  indexes.sql          indexes created after the bulk load
  validation_queries.sql  checks run after loading
outputs/figures/       EDA figures (PNG, 300 dpi)
reports/               JSON/CSV reports written by each step
data/                  not in Git - raw, interim, processed and db/ live here
pipeline.py        run everything with one command (any OS)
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
install.packages(c("DBI", "RSQLite", "ggplot2", "dplyr", "scales"))
```

### 4. Java (for Spark, step 5 only)
Install **Java 17** (e.g. Eclipse Temurin 17) and set `JAVA_HOME` to its folder.
Check with `java -version`.

Windows note: step 5 skips Spark checkpointing on Windows, so `winutils.exe` is not needed.

## Running

From the repo root (in Anaconda Prompt, Command Prompt, PowerShell or a terminal):

```
python pipeline.py                  # all five steps
python pipeline.py --from 3         # resume from step 3
python pipeline.py --only 4         # just the EDA figures
python pipeline.py --limit 100000   # quick test on the first 100k lines
```

Before starting, it checks the data files, Python packages, R (found even when it
is not on PATH) and its packages, and Java, and tells you exactly what is missing.
If a step fails, it stops and prints the `--from` command to resume.

Or run the steps yourself, one at a time:

| Step | Command | Time* | Output |
|---|---|---|---|
| 1 | `python src/01_ingest.py` | ~1 min | `data/interim/*.parquet`, `reports/ingest_quality.json` |
| 2 | `python src/02_clean.py` | ~1 min | `data/processed/*.parquet`, `reports/cleaning_report.json` |
| 3 | `python src/03_load_sql.py` | ~2 min | `data/db/video_games.db` (3.8 GB), `reports/sql_validation.json` |
| 4 | `Rscript src/04_eda.R` | ~30 s | `outputs/figures/*.png`, `reports/eda_summary.csv` |
| 5 | `python src/05_als_baseline.py` | ~2.5 min | `reports/als_baseline.json` |

*Measured on a 2-core, 7 GB machine. Steps 1-3 stream data in batches and need about 3 GB of RAM.

A full run takes about 7-11 minutes depending on the machine.

You need about 8 GB of free disk for the interim/processed files and the database.

## Results so far (full dataset)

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

ALS does not yet beat the simple baselines; tuning and implicit-feedback ALS are planned for Phase 3.

## Team

| Member | Matric | Phase 2 responsibility | Files |
|---|---|---|---|
| Alan Syahmi bin Sanih @ Sani | BI23110344 | Data ingestion and cleaning | `01_ingest.py`, `02_clean.py` |
| Mohammad Nur Shamir bin Affandi | BI23110189 | SQL storage | `03_load_sql.py`, `sql/` |
| Mohd Asran bin Lataga | BI23110327 | EDA | `04_eda.R` |
| Adib Muazzam bin Adnan | BI23110346 | Preliminary modelling | `05_als_baseline.py` |

## AI usage

Code in `src/`, `sql/` and the run scripts was written with AI assistance
(Claude, Anthropic) and is labelled `# AI-assisted (Claude), 2026-12-03` at the
top of each file, as the assignment requires. Every team member should be able
to explain the files they own. Data source: Hou et al. (2024), *Bridging Language
and Items for Retrieval and Recommendation*, Amazon Reviews 2023.
