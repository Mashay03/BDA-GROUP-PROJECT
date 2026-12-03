-- AI-assisted (Claude), 2026-12-03
-- Created after the bulk load because inserting into indexed tables is much slower.
CREATE INDEX IF NOT EXISTS idx_reviews_user    ON reviews(user_id);
CREATE INDEX IF NOT EXISTS idx_reviews_product ON reviews(parent_asin);
CREATE INDEX IF NOT EXISTS idx_reviews_time    ON reviews(review_time);
CREATE INDEX IF NOT EXISTS idx_ratings_product ON ratings(parent_asin);
CREATE INDEX IF NOT EXISTS idx_products_platform ON products(platform);
CREATE INDEX IF NOT EXISTS idx_categories_cat  ON product_categories(category);
