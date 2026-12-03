-- AI-assisted (Claude), 2026-12-03
-- SQLite schema for the Amazon Video Games recommendation pipeline (owner: Shamir).
-- Loaded by src/03_load_sql.py. Indexes are created after the bulk load (see bottom).

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS ratings;
DROP TABLE IF EXISTS reviews;
DROP TABLE IF EXISTS product_categories;
DROP TABLE IF EXISTS users;
DROP TABLE IF EXISTS products;

-- One row per product (parent_asin groups colour/edition variants of the same item)
CREATE TABLE products (
    parent_asin      TEXT PRIMARY KEY,
    title            TEXT,
    main_category    TEXT NOT NULL,
    store            TEXT,
    platform_group   TEXT,            -- level-1 category, e.g. 'PC', 'Legacy Systems'
    platform         TEXT,            -- actual console/platform, e.g. 'PlayStation 2'
    item_type        TEXT,            -- 'Games', 'Accessories', 'Consoles' or 'Other'
    category_path    TEXT,            -- e.g. 'Video Games > PC > Games'
    average_rating   REAL CHECK (average_rating IS NULL OR average_rating BETWEEN 0 AND 5),
    rating_number    INTEGER,
    price            REAL CHECK (price IS NULL OR price > 0),
    release_year     INTEGER,
    brand            TEXT,
    manufacturer     TEXT,
    content_rating   TEXT,            -- ESRB-style rating from details, e.g. 'Everyone'
    n_features       INTEGER,
    n_images         INTEGER,
    n_videos         INTEGER,
    features_text    TEXT,            -- semi-structured list flattened to ' | ' joined text
    description_text TEXT,
    details_json     TEXT             -- original nested 'details' object kept as JSON
);

-- Hierarchical categories, one row per level (normalised from the nested list)
CREATE TABLE product_categories (
    parent_asin TEXT NOT NULL REFERENCES products(parent_asin),
    level       INTEGER NOT NULL,
    category    TEXT NOT NULL,
    PRIMARY KEY (parent_asin, level)
);

-- One row per user, derived from reviews after loading
CREATE TABLE users (
    user_id       TEXT PRIMARY KEY,
    n_reviews     INTEGER NOT NULL,
    avg_rating    REAL,
    first_review  TEXT,
    last_review   TEXT
);

-- Every cleaned review (structured fields + unstructured title/text)
CREATE TABLE reviews (
    review_id         INTEGER PRIMARY KEY,
    user_id           TEXT NOT NULL,
    parent_asin       TEXT NOT NULL REFERENCES products(parent_asin),
    asin              TEXT,
    rating            INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    title             TEXT,
    text              TEXT,
    review_time       TEXT NOT NULL,   -- ISO-8601 UTC
    timestamp_ms      INTEGER NOT NULL,
    helpful_vote      INTEGER NOT NULL DEFAULT 0,
    verified_purchase INTEGER NOT NULL CHECK (verified_purchase IN (0, 1)),
    n_images          INTEGER NOT NULL DEFAULT 0,
    has_text          INTEGER NOT NULL CHECK (has_text IN (0, 1)),
    review_words      INTEGER NOT NULL DEFAULT 0
);

-- User-item interaction matrix for ALS: one (latest) rating per user-product pair
CREATE TABLE ratings (
    user_id      TEXT NOT NULL,
    parent_asin  TEXT NOT NULL REFERENCES products(parent_asin),
    rating       INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    timestamp_ms INTEGER NOT NULL,
    PRIMARY KEY (user_id, parent_asin)
) WITHOUT ROWID;
