-- Staging and data validation queries for Bengaluru property listings

-- 1. Check data integrity and count missing values
SELECT 
    COUNT(*) AS total_listings,
    COUNT(CASE WHEN price IS NULL THEN 1 END) AS missing_price,
    COUNT(CASE WHEN total_sqft IS NULL THEN 1 END) AS missing_sqft,
    COUNT(CASE WHEN location IS NULL THEN 1 END) AS missing_location
FROM bengaluru_house_data;

-- 2. Inspect price distribution and identify location volume (< 10 listings)
SELECT 
    location,
    COUNT(*) AS listing_count,
    ROUND(AVG(price), 2) AS avg_price_lakhs,
    MIN(price) AS min_price,
    MAX(price) AS max_price
FROM bengaluru_house_data
WHERE price IS NOT NULL AND total_sqft > 0
GROUP BY location
HAVING COUNT(*) >= 10
ORDER BY listing_count DESC;

-- 3. Outlier sanity check: Verify minimum sqft per BHK threshold
SELECT 
    location,
    total_sqft,
    bath,
    bhk,
    price,
    ROUND((price * 100000) / total_sqft, 2) AS price_per_sqft
FROM bengaluru_house_data
WHERE (total_sqft / NULLIF(bhk, 0)) < 300;
