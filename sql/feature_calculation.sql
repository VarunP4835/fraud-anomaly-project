-- Define feature_source in the session before installing the shared calculation.
CREATE OR REPLACE TEMP VIEW calculated_features AS
WITH windowed AS (
    SELECT transaction_id, cc_num, trans_date_trans_time, amt, category, is_fraud,
           merchant, lat, long, merch_lat, merch_long,
           COUNT(*) OVER customer_prior AS txn_count_prior,
           AVG(amt) OVER customer_prior AS amt_avg_prior,
           STDDEV_SAMP(amt) OVER customer_prior AS amt_std_prior,
           LAG(trans_date_trans_time) OVER customer_order AS previous_time,
           COUNT(*) OVER category_prior AS category_count_prior,
           COUNT(*) OVER merchant_prior AS merchant_count_prior,
           COUNT(*) OVER (customer_time RANGE BETWEEN INTERVAL '1 hour' PRECEDING
                          AND INTERVAL '1 microsecond' PRECEDING) AS txn_count_last_1h,
           COUNT(*) OVER (customer_time RANGE BETWEEN INTERVAL '24 hours' PRECEDING
                          AND INTERVAL '1 microsecond' PRECEDING) AS txn_count_last_24h
    FROM pg_temp.feature_source
    WINDOW customer_time AS (PARTITION BY cc_num ORDER BY trans_date_trans_time),
           customer_order AS (PARTITION BY cc_num ORDER BY trans_date_trans_time, transaction_id),
           customer_prior AS (customer_order ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
           category_prior AS (PARTITION BY cc_num, category
                              ORDER BY trans_date_trans_time, transaction_id
                              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
           merchant_prior AS (PARTITION BY cc_num, merchant
                              ORDER BY trans_date_trans_time, transaction_id
                              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
), strictly_prior AS (
    -- Transactions at the same timestamp share prior stats. The first peer's
    -- preceding frame ends before every transaction at that timestamp.
    SELECT transaction_id, cc_num, trans_date_trans_time, amt, category, is_fraud,
           merchant, lat, long, merch_lat, merch_long,
           EXTRACT(HOUR FROM trans_date_trans_time)::integer AS hour_of_day,
           EXTRACT(DOW FROM trans_date_trans_time)::integer AS day_of_week,
           FIRST_VALUE(txn_count_prior) OVER time_peers AS txn_count_prior,
           FIRST_VALUE(amt_avg_prior) OVER time_peers AS amt_avg_prior,
           FIRST_VALUE(amt_std_prior) OVER time_peers AS amt_std_prior,
           FIRST_VALUE(previous_time) OVER time_peers AS previous_time,
           FIRST_VALUE(category_count_prior) OVER category_peers AS category_count_prior,
           FIRST_VALUE(merchant_count_prior) OVER merchant_peers AS merchant_count_prior,
           txn_count_last_1h, txn_count_last_24h
    FROM windowed
    WINDOW time_peers AS (PARTITION BY cc_num, trans_date_trans_time ORDER BY transaction_id),
           category_peers AS (PARTITION BY cc_num, trans_date_trans_time, category ORDER BY transaction_id),
           merchant_peers AS (PARTITION BY cc_num, trans_date_trans_time, merchant ORDER BY transaction_id)
)
SELECT transaction_id, cc_num, trans_date_trans_time, amt, category, is_fraud,
       hour_of_day, day_of_week, (hour_of_day >= 22 OR hour_of_day < 6) AS is_night,
       txn_count_prior,
       COALESCE(amt_avg_prior, 0)::double precision AS amt_avg_prior,
       COALESCE(amt_std_prior, 0)::double precision AS amt_std_prior,
       COALESCE((amt - amt_avg_prior) / NULLIF(amt_std_prior, 0), 0)::double precision AS amt_zscore,
       COALESCE(amt / NULLIF(amt_avg_prior, 0), 1)::double precision AS amt_ratio_to_avg,
       COALESCE(EXTRACT(EPOCH FROM trans_date_trans_time - previous_time), 0)::double precision
           AS seconds_since_prev_txn,
       txn_count_last_1h, txn_count_last_24h,
       CASE WHEN category IS NULL THEN 0
            ELSE COALESCE(category_count_prior::double precision / NULLIF(txn_count_prior, 0), 0)
       END AS category_share_prior,
       (category IS NOT NULL AND category_count_prior = 0) AS is_new_category,
       (merchant IS NOT NULL AND merchant_count_prior = 0) AS is_new_merchant,
       -- Clamp the haversine term for floating-point roundoff at the endpoints.
       CASE WHEN lat IS NOT NULL AND long IS NOT NULL AND merch_lat IS NOT NULL AND merch_long IS NOT NULL
            THEN 2 * 6371.0088 * ASIN(SQRT(LEAST(1.0, GREATEST(0.0,
                POWER(SIN(RADIANS(merch_lat - lat) / 2), 2)
                + COS(RADIANS(lat)) * COS(RADIANS(merch_lat))
                  * POWER(SIN(RADIANS(merch_long - long) / 2), 2)
            ))))
       END AS distance_km,
       (txn_count_prior > 0) AS has_history
FROM strictly_prior;
