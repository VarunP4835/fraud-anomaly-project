# RAG grounding evaluation

Active Isolation Forest flags on the warmed, enriched test set. The first three candidates from the same similarity ranking reproduce the baseline. The expanded retrieval checks six candidates and displays up to three satisfied reasons.

| Retrieval | Flagged group | Transactions | At least one satisfied rule | Mean satisfied retrieved | Mean displayed reasons | Retrieval noise |
|---|---|---:|---:|---:|---:|---:|
| Top 3 | True fraud | 114 | 80/114 (70.18%) | 1.763 | 1.763 | 141/342 (41.23%) |
| Top 3 | False positives | 10 | 10/10 (100.00%) | 1.300 | 1.300 | 17/30 (56.67%) |
| Top 6 | True fraud | 114 | 83/114 (72.81%) | 2.693 | 2.061 | 377/684 (55.12%) |
| Top 6 | False positives | 10 | 10/10 (100.00%) | 2.300 | 2.200 | 37/60 (61.67%) |

Coverage measures how often the retriever finds at least one applicable project rule. The noise rate counts failed trigger checks among all retrieved rules, including cases with a useful match. A false positive can satisfy a rule because these are review cues. The counts check grounding in policy and transaction data. They do not identify the true cause of the model flag or establish fraud.

## Examples

The examples are the first three true frauds and first two false positives by transaction time, with ties ordered by transaction ID.

### True fraud 1

Transaction `f6838c01f5d2262006e6b71d33ba7c6d`. Isolation Forest score `0.5237494061490192` exceeded the frozen threshold `0.502883389295493` (flagged).

**Satisfied retrieved rules**

- **R-01 — High amount versus customer history.** `amt_zscore=7.872358059591862` (requires `>= 2.5`). **History precondition met.** `txn_count_prior=2050` (requires `>= 20`). Review recent purchase amounts and confirm whether the customer expected this payment.
- **R-17 — Large repeat purchase after recent activity.** `is_new_merchant=false` (requires `== false`), `txn_count_last_1h=1` (requires `>= 1`), `amt_ratio_to_avg=13.41255734626124` (requires `>= 3`). **History precondition met.** `txn_count_prior=2050` (requires `>= 20`). Compare recent authorizations and check for duplicate charges or an unusual increase in amount.
- **R-02 — Amount several times the usual spend.** `amt_ratio_to_avg=13.41255734626124` (requires `>= 4`). **History precondition met.** `txn_count_prior=2050` (requires `>= 20`). Check prior high-value purchases and verify the order through an established contact channel if needed.

**Retrieved but not applicable**

- **R-16 — Unusually large grocery purchase.** Unmet conditions were `category=shopping_pos` (requires `== grocery_pos`).
- **R-15 — Large payment in a seldom-used category.** Unmet conditions were `category_share_prior=0.06878048780487805` (requires `<= 0.02`).

### True fraud 2

Transaction `913d395d3dfc5d93fdf25dc9f7870653`. Isolation Forest score `0.5406741068190488` exceeded the frozen threshold `0.502883389295493` (flagged).

**Satisfied retrieved rules**

- **R-01 — High amount versus customer history.** `amt_zscore=9.476949126489357` (requires `>= 2.5`). **History precondition met.** `txn_count_prior=1545` (requires `>= 20`). Review recent purchase amounts and confirm whether the customer expected this payment.
- **R-07 — Night-time amount outlier.** `is_night=true` (requires `== true`), `amt_zscore=9.476949126489357` (requires `>= 2.5`). **History precondition met.** `txn_count_prior=1545` (requires `>= 20`). Review the timestamp and recent spending history, then verify the purchase if the context is unclear.
- **R-12 — Unusually large online retail payment.** `category=shopping_net` (requires `== shopping_net`), `amt_zscore=9.476949126489357` (requires `>= 2.5`). **History precondition met.** `txn_count_prior=1545` (requires `>= 20`). Review checkout authentication and order details for this online retail payment.

**Retrieved but not applicable**

- **R-17 — Large repeat purchase after recent activity.** Unmet conditions were `txn_count_last_1h=0` (requires `>= 1`).
- **R-09 — Distant merchant with an unusual amount.** Unmet conditions were `distance_km=11.118862298386073` (requires `>= 140`).

### True fraud 3

Transaction `9d24c700341ca7aa0e9b3d48fcf4e2b1`. Isolation Forest score `0.5428659084156666` exceeded the frozen threshold `0.502883389295493` (flagged).

**Satisfied retrieved rules**

- **R-01 — High amount versus customer history.** `amt_zscore=9.057430075243554` (requires `>= 2.5`). **History precondition met.** `txn_count_prior=1546` (requires `>= 20`). Review recent purchase amounts and confirm whether the customer expected this payment.
- **R-07 — Night-time amount outlier.** `is_night=true` (requires `== true`), `amt_zscore=9.057430075243554` (requires `>= 2.5`). **History precondition met.** `txn_count_prior=1546` (requires `>= 20`). Review the timestamp and recent spending history, then verify the purchase if the context is unclear.
- **R-12 — Unusually large online retail payment.** `category=shopping_net` (requires `== shopping_net`), `amt_zscore=9.057430075243554` (requires `>= 2.5`). **History precondition met.** `txn_count_prior=1546` (requires `>= 20`). Review checkout authentication and order details for this online retail payment.

**Retrieved but not applicable**

- **R-15 — Large payment in a seldom-used category.** Unmet conditions were `category_share_prior=0.0685640362225097` (requires `<= 0.02`).

### False positive 1

Transaction `ae3ec9a03725b42e3305c2eb6e663b34`. Isolation Forest score `0.5054420353717519` exceeded the frozen threshold `0.502883389295493` (flagged).

**Satisfied retrieved rules**

- **R-01 — High amount versus customer history.** `amt_zscore=5.075928889255383` (requires `>= 2.5`). **History precondition met.** `txn_count_prior=3187` (requires `>= 20`). Review recent purchase amounts and confirm whether the customer expected this payment.
- **R-17 — Large repeat purchase after recent activity.** `is_new_merchant=false` (requires `== false`), `txn_count_last_1h=1` (requires `>= 1`), `amt_ratio_to_avg=12.092476729922733` (requires `>= 3`). **History precondition met.** `txn_count_prior=3187` (requires `>= 20`). Compare recent authorizations and check for duplicate charges or an unusual increase in amount.

**Retrieved but not applicable**

- **R-16 — Unusually large grocery purchase.** Unmet conditions were `category=shopping_pos` (requires `== grocery_pos`).
- **R-07 — Night-time amount outlier.** Unmet conditions were `is_night=false` (requires `== true`).
- **R-12 — Unusually large online retail payment.** Unmet conditions were `category=shopping_pos` (requires `== shopping_net`).
- **R-09 — Distant merchant with an unusual amount.** Unmet conditions were `distance_km=74.80886023003751` (requires `>= 140`).

### False positive 2

Transaction `9bd97ee366a5e2516d5e772123630567`. Isolation Forest score `0.5124826037617973` exceeded the frozen threshold `0.502883389295493` (flagged).

**Satisfied retrieved rules**

- **R-01 — High amount versus customer history.** `amt_zscore=6.436370136615192` (requires `>= 2.5`). **History precondition met.** `txn_count_prior=2674` (requires `>= 20`). Review recent purchase amounts and confirm whether the customer expected this payment.
- **R-02 — Amount several times the usual spend.** `amt_ratio_to_avg=15.26881680450904` (requires `>= 4`). **History precondition met.** `txn_count_prior=2674` (requires `>= 20`). Check prior high-value purchases and verify the order through an established contact channel if needed.

**Retrieved but not applicable**

- **R-16 — Unusually large grocery purchase.** Unmet conditions were `category=shopping_pos` (requires `== grocery_pos`).
- **R-17 — Large repeat purchase after recent activity.** Unmet conditions were `txn_count_last_1h=0` (requires `>= 1`).
- **R-15 — Large payment in a seldom-used category.** Unmet conditions were `category_share_prior=0.10396409872849663` (requires `<= 0.02`).
- **R-09 — Distant merchant with an unusual amount.** Unmet conditions were `distance_km=27.208584642115973` (requires `>= 140`).
