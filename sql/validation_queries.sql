-- AI-assisted (Claude), 2026-12-03
-- Checks run by src/03_load_sql.py after loading. Each query should return the value noted.

-- name: row_counts
SELECT 'products' AS tbl, COUNT(*) AS n FROM products
UNION ALL SELECT 'product_categories', COUNT(*) FROM product_categories
UNION ALL SELECT 'users', COUNT(*) FROM users
UNION ALL SELECT 'reviews', COUNT(*) FROM reviews
UNION ALL SELECT 'ratings', COUNT(*) FROM ratings;

-- name: orphan_reviews   (expect 0: every review links to a product)
SELECT COUNT(*) AS orphan_reviews
FROM reviews r LEFT JOIN products p ON p.parent_asin = r.parent_asin
WHERE p.parent_asin IS NULL;

-- name: duplicate_user_item_ratings   (expect 0)
SELECT COUNT(*) AS duplicates FROM (
    SELECT user_id, parent_asin FROM ratings GROUP BY 1, 2 HAVING COUNT(*) > 1
);

-- name: rating_out_of_range   (expect 0)
SELECT COUNT(*) AS bad_ratings FROM reviews WHERE rating NOT BETWEEN 1 AND 5;

-- name: rating_distribution
SELECT rating, COUNT(*) AS n, ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM reviews), 1) AS pct
FROM reviews GROUP BY rating ORDER BY rating;

-- name: matrix_sparsity   (share of the user x item matrix that is empty)
SELECT COUNT(*) AS n_ratings,
       COUNT(DISTINCT user_id) AS n_users,
       COUNT(DISTINCT parent_asin) AS n_items,
       ROUND(100.0 * (1 - COUNT(*) * 1.0 / (COUNT(DISTINCT user_id) * 1.0 * COUNT(DISTINCT parent_asin))), 5) AS sparsity_pct
FROM ratings;

-- name: top_platforms
SELECT p.platform, COUNT(*) AS n_reviews, ROUND(AVG(r.rating), 2) AS avg_rating
FROM reviews r JOIN products p ON p.parent_asin = r.parent_asin
WHERE p.platform IS NOT NULL
GROUP BY p.platform ORDER BY n_reviews DESC LIMIT 10;
