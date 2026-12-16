# Frozen-threshold shift diagnostic

At the frozen Isolation Forest threshold `0.50288338929549303`, validation had 261/77,703 false positives (0.34%) and full test history had 1,564/55,957 (2.80%), a 8.3× increase. These rates use only normal rows, so a difference in fraud prevalence cannot explain the increase.

Low-history rows (0–99 prior transactions) contain **1,335 of 1,564 test false positives (85.4%)** and 17.3% of test normals. Their false-positive rate is 13.82%, compared with 0.49% for 100+ prior transactions. Rows with fewer than 20 prior transactions account for 1,012 false positives (64.7%).

Test calendar-month false-positive rates range from 0.33% (2020-11) to 35.95% (2020-06). The largest input shifts by Wasserstein distance are `txn_count_prior` (1.633), `is_new_merchant` (0.465), `amt_std_prior` (0.458), `amt_avg_prior` (0.236), `category_share_prior` (0.220). Calendar month and elapsed history are related in this cohort, so these comparisons alone cannot establish seasonality.

The predeclared warm-up criterion requires low-history rows to account for a majority of test false positives and have a higher rate than the 100+ bucket. **Criterion met.** The concentration supports testing warm-up history with the frozen models.

## False-positive rate by prior transaction count

| Sample | Bucket | Normal rows | IF false positives | IF FPR | AE false positives | AE FPR |
| --- | --- | --- | --- | --- | --- | --- |
| Validation | 0 | 0 | 0 | — | 0 | — |
| Validation | 1–4 | 0 | 0 | — | 0 | — |
| Validation | 5–19 | 0 | 0 | — | 0 | — |
| Validation | 20–99 | 0 | 0 | — | 0 | — |
| Validation | 100+ | 77,703 | 261 | 0.34% | 10 | 0.01% |
| Full test history | 0 | 96 | 96 | 100.00% | 0 | 0.00% |
| Full test history | 1–4 | 387 | 348 | 89.92% | 146 | 37.73% |
| Full test history | 5–19 | 1,453 | 568 | 39.09% | 87 | 5.99% |
| Full test history | 20–99 | 7,721 | 323 | 4.18% | 63 | 0.82% |
| Full test history | 100+ | 46,300 | 229 | 0.49% | 1 | 0.00% |

## False-positive rate by months since first transaction

Elapsed months are completed 30.437-day intervals since each customer's first transaction in the source table. Validation uses the first transaction in all of `features_train`. Full test uses the first transaction in the cold full-history table. Empty cohorts have no rate.

| Sample | Bucket | Normal rows | IF false positives | IF FPR | AE false positives | AE FPR |
| --- | --- | --- | --- | --- | --- | --- |
| Validation | 14 | 65 | 1 | 1.54% | 0 | 0.00% |
| Validation | 15 | 26,045 | 91 | 0.35% | 5 | 0.02% |
| Validation | 16 | 29,859 | 99 | 0.33% | 2 | 0.01% |
| Validation | 17 | 21,734 | 70 | 0.32% | 3 | 0.01% |
| Full test history | 0 | 9,042 | 1,292 | 14.29% | 281 | 3.11% |
| Full test history | 1 | 8,580 | 89 | 1.04% | 14 | 0.16% |
| Full test history | 2 | 7,688 | 49 | 0.64% | 2 | 0.03% |
| Full test history | 3 | 7,091 | 30 | 0.42% | 0 | 0.00% |
| Full test history | 4 | 6,795 | 23 | 0.34% | 0 | 0.00% |
| Full test history | 5 | 11,906 | 51 | 0.43% | 0 | 0.00% |
| Full test history | 6 | 4,855 | 30 | 0.62% | 0 | 0.00% |

## False-positive rate by test calendar month

| Sample | Bucket | Normal rows | IF false positives | IF FPR | AE false positives | AE FPR |
| --- | --- | --- | --- | --- | --- | --- |
| Full test history | 2020-06 | 2,965 | 1,066 | 35.95% | 264 | 8.90% |
| Full test history | 2020-07 | 8,703 | 260 | 2.99% | 19 | 0.22% |
| Full test history | 2020-08 | 8,999 | 78 | 0.87% | 13 | 0.14% |
| Full test history | 2020-09 | 7,032 | 42 | 0.60% | 1 | 0.01% |
| Full test history | 2020-10 | 6,923 | 23 | 0.33% | 0 | 0.00% |
| Full test history | 2020-11 | 7,233 | 24 | 0.33% | 0 | 0.00% |
| Full test history | 2020-12 | 14,102 | 71 | 0.50% | 0 | 0.00% |

## Model input distributions

The fitted preprocessor was reused without fitting. Columns include all transformed numeric inputs and category indicators. An indicator's mean is its prevalence. Wasserstein distance is measured in the actual input units seen by the models.

| Model input | Wasserstein distance | Validation mean | Test mean | Validation p01 / p10 / p50 / p90 / p99 | Test p01 / p10 / p50 / p90 / p99 |
| --- | --- | --- | --- | --- | --- |
| txn_count_prior | 1.6326 | 0.9782 | -0.6545 | -0.1380 / 0.4766 / 1.0926 / 1.4987 / 1.6041 | -4.0336 / -1.9626 / -0.4392 / 0.4086 / 0.7834 |
| is_new_merchant | 0.4647 | 0.1360 | 0.6007 | 0.0000 / 0.0000 / 0.0000 / 1.0000 / 1.0000 | 0.0000 / 0.0000 / 1.0000 / 1.0000 / 1.0000 |
| amt_std_prior | 0.4579 | 0.2286 | -0.2124 | -0.9344 / -0.4944 / 0.1149 / 1.2218 / 2.2173 | -2.7553 / -1.3990 / -0.1899 / 1.0476 / 2.4949 |
| amt_avg_prior | 0.2359 | 0.0353 | -0.1560 | -1.3516 / -0.8099 / -0.1485 / 1.1455 / 1.4767 | -2.2591 / -1.1335 / -0.2677 / 1.0694 / 2.2400 |
| category_share_prior | 0.2197 | 0.0022 | 0.0093 | -1.7458 / -0.9849 / -0.0249 / 0.9801 / 1.9855 | -2.4246 / -1.2421 / -0.0773 / 1.2920 / 3.2932 |
| txn_count_last_24h | 0.1712 | -0.0180 | 0.1532 | -2.0788 / -1.0395 / -0.0001 / 1.0392 / 1.7672 | -2.0788 / -1.0395 / 0.3345 / 1.3738 / 2.1694 |
| amt_zscore | 0.1496 | 0.0003 | 0.0117 | -1.1303 / -0.8164 / -0.2084 / 1.0606 / 3.7018 | -1.4397 / -1.0105 / -0.2268 / 1.3849 / 4.1159 |
| seconds_since_prev_txn | 0.1012 | 0.0098 | -0.0914 | -2.8292 / -1.2488 / 0.1165 / 1.1324 / 1.8480 | -3.0555 / -1.3751 / 0.0240 / 1.0662 / 1.7813 |
| txn_count_last_1h | 0.0672 | -0.0152 | 0.0520 | -0.4310 / -0.4310 / -0.4310 / 2.0005 / 3.4228 | -0.4310 / -0.4310 / -0.4310 / 2.0005 / 3.4228 |
| amt_ratio_to_avg | 0.0383 | -0.0119 | 0.0108 | -1.1710 / -1.0794 / -0.0886 / 1.2246 / 3.1684 | -1.1707 / -1.0819 / -0.1064 / 1.3035 / 3.3881 |
| amt | 0.0317 | -0.0039 | -0.0341 | -2.1211 / -1.4910 / 0.2696 / 1.0921 / 2.0935 | -2.1073 / -1.5114 / 0.2288 / 1.0863 / 2.0665 |
| day_of_week | 0.0259 | -0.0603 | -0.0791 | -1.2695 / -1.2695 / -0.3411 / 1.5157 / 1.5157 | -1.2695 / -1.2695 / -0.3411 / 1.5157 / 1.5157 |
| is_new_category | 0.0241 | 0.0000 | 0.0241 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| distance_km | 0.0202 | 0.0027 | -0.0175 | -2.2289 / -1.4145 / 0.0763 / 1.2636 / 1.9311 | -2.2496 / -1.4279 / 0.0518 / 1.2403 / 1.8966 |
| hour_of_day | 0.0058 | -0.0006 | -0.0058 | -1.8870 / -1.4455 / 0.1732 / 1.3504 / 1.4976 | -1.8870 / -1.4455 / 0.1732 / 1.3504 / 1.4976 |
| category_gas_transport | 0.0048 | 0.1013 | 0.1061 | 0.0000 / 0.0000 / 0.0000 / 1.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 1.0000 / 1.0000 |
| category_personal_care | 0.0036 | 0.0696 | 0.0733 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| category_grocery_net | 0.0036 | 0.0364 | 0.0328 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| category_home | 0.0034 | 0.0927 | 0.0961 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| is_night | 0.0026 | 0.2961 | 0.2987 | 0.0000 / 0.0000 / 0.0000 / 1.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 1.0000 / 1.0000 |
| category_shopping_pos | 0.0020 | 0.0918 | 0.0899 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| category_misc_net | 0.0019 | 0.0501 | 0.0520 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| category_health_fitness | 0.0018 | 0.0678 | 0.0660 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| category_food_dining | 0.0018 | 0.0694 | 0.0676 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| has_history | 0.0017 | 1.0000 | 0.9983 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 |
| category_kids_pets | 0.0016 | 0.0873 | 0.0857 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| category_shopping_net | 0.0015 | 0.0756 | 0.0741 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| category_travel | 0.0013 | 0.0320 | 0.0306 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| category_grocery_pos | 0.0006 | 0.0940 | 0.0934 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| category_misc_pos | 0.0003 | 0.0601 | 0.0604 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |
| category_entertainment | 0.0002 | 0.0719 | 0.0721 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 1.0000 |

## Warm-up outcome

Loaded 131,156 earlier transactions for 97 of 100 test customers. **3 customers had no earlier transactions.** The leakage check matched the first 100 test rows for one customer with warm-up history. Both models and thresholds were reused from Stage 3.

The fixed-threshold before/after metrics are in [results.md](results.md).
