# Phase 2 notes for the team (not submission text)

Raw numbers and pointers for writing the plot interpretations and the
1-page progress report. The brief requires written report content to be the
team's own work, so write those in your own words from these facts.

## Figure facts (from reports/eda_summary.csv)

**Fig 1 - rating distribution**
- 61.2% five-star, 13.3% four, 7.4% three, 5.4% two, 12.7% one; mean 4.05
- J-shaped: more 1-star than 2- or 3-star

**Fig 2 - sparsity**
- 2,766,656 users x 137,249 products; 99.9988% of the matrix empty
- 73.1% of users rated only one product; 27.9% of products have one rating
- Links to the cold-start problem named in the proposal (section 1.2)

**Fig 3 - reviews over time**
- Data runs to Sep 2023 (final months are incomplete)
- Busiest year 2020 (515,613 reviews); peak month Jan 2020 (68,625)
- Big step up around 2013; yearly spikes each December/January

**Fig 4 - rating by platform (top 12 by review count)**
- Highest: Nintendo 3DS & 2DS 4.38, Wii U, Nintendo Switch 4.28
- Lowest: PC 3.90, Xbox One; PC is also the most-reviewed platform (1.2M)
- Confidence intervals are tiny because n is large

**Fig 5 - review length vs rating (unstructured text)**
- Median words: 1-star 31, 2-star 46, 3-star 43, 4-star 38, 5-star 19
- Five-star reviews are shortest; 2-3 star reviews longest

**Other**
- 86.1% verified purchases; verified average 4.10 vs unverified 3.73
- Reviews by item type: Accessories 2.25M, Games 1.50M, Other 0.49M, Consoles 0.19M

## Challenges worth mentioning in the progress report
- File size: 2.68 GB reviews file, so ingestion streams line by line instead of loading it whole
- Nested metadata (categories, details, features) had to be flattened; categories normalised into their own table
- "Legacy Systems" category hid the real console (e.g. PlayStation 2) one or two levels down; fixed in ingestion
- 55% of products have no price; 53,653 exact duplicate reviews removed
- ALS without bias terms predicted far too low; switched to ALS on bias residuals
- Preliminary ALS does not beat a user + product bias baseline or a popularity baseline yet

## Suggested Phase 3 next steps
- Tune rank / regParam with cross-validation; try a denser filter (10+ ratings)
- Implicit-feedback ALS (`implicitPrefs=True`) for top-N ranking
- R recommenderlab baseline (as promised in the proposal) and Spark vs R runtime test
- tidytext sentiment on review text and test a sentiment-adjusted rating
