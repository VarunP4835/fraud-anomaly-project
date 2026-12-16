# Anomaly detection results

| Dataset | Rows | Fraud | Model | Precision | Recall | F1 | PR-AUC (AP) | ROC-AUC | TN / FP / FN / TP | P@50 | P@100 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| Validation | 78,174 | 471 | Isolation Forest | 0.4663 | 0.4841 | 0.4750 | 0.4254 | 0.9385 | 77,442 / 261 / 243 / 228 | 0.8800 | 0.7700 |
| Validation | 78,174 | 471 | Autoencoder | 0.8795 | 0.1550 | 0.2635 | 0.2142 | 0.8082 | 77,693 / 10 / 398 / 73 | 1.0000 | 0.7300 |
| Test (enriched) | 2,048 | 256 | Isolation Forest | 0.6474 | 0.4805 | 0.5516 | 0.5934 | 0.9064 | 1,725 / 67 / 133 / 123 | 0.7400 | 0.7200 |
| Test (enriched) | 2,048 | 256 | Autoencoder | 0.7755 | 0.1484 | 0.2492 | 0.4354 | 0.7952 | 1,781 / 11 / 218 / 38 | 0.7800 | 0.6100 |
| Test (full history) | 56,213 | 256 | Isolation Forest | 0.0729 | 0.4805 | 0.1266 | 0.0725 | 0.9123 | 54,393 / 1,564 / 133 / 123 | 0.0600 | 0.0500 |
| Test (full history) | 56,213 | 256 | Autoencoder | 0.1134 | 0.1484 | 0.1286 | 0.0610 | 0.7994 | 55,660 / 297 / 218 / 38 | 0.4200 | 0.2400 |

## Validation-selected thresholds

- Isolation Forest `0.50288338929549303`
- Autoencoder `0.87549936771392822`

The 2,048-row test set is enriched to 12.5% fraud, so its precision is higher than would be expected in production at lower prevalence and similar error rates. On the full customer histories (56,213 transactions, 0.46% fraud), Isolation Forest reached 7.29% precision and 48.05% recall, and the autoencoder reached 11.34% precision and 14.84% recall. At their fixed thresholds, they generated 1,564 and 297 false positives, respectively. Full-history average precision was 0.0725 and 0.0610, respectively, against a random-ranking baseline of 0.0046. The full history retains every transaction for the 100 selected simulation customers, so the customer selection still limits how well these results generalize to a production population.

## Warm-up history comparison

Loaded 131,156 earlier transactions for 97 of 100 test customers. **3 customers had no earlier transactions.** The leakage check matched the first 100 test rows for one customer with warm-up history. Both models and thresholds were reused from Stage 3.

| Dataset | Model | History | Precision | Recall | F1 | PR-AUC (AP) | ROC-AUC | FPR | P@50 | P@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Test (enriched) | Isolation Forest | Cold | 0.6474 | 0.4805 | 0.5516 | 0.5934 | 0.9064 | 3.7388% | 0.7400 | 0.7200 |
| Test (enriched) | Isolation Forest | Warm | 0.9194 | 0.4453 | 0.6000 | 0.7440 | 0.9267 | 0.5580% | 0.9600 | 0.9200 |
| Test (enriched) | Autoencoder | Cold | 0.7755 | 0.1484 | 0.2492 | 0.4354 | 0.7952 | 0.6138% | 0.7800 | 0.6100 |
| Test (enriched) | Autoencoder | Warm | 1.0000 | 0.0977 | 0.1779 | 0.5177 | 0.8292 | 0.0000% | 0.8800 | 0.7000 |
| Test (full history) | Isolation Forest | Cold | 0.0729 | 0.4805 | 0.1266 | 0.0725 | 0.9123 | 2.7950% | 0.0600 | 0.0500 |
| Test (full history) | Isolation Forest | Warm | 0.3314 | 0.4453 | 0.3800 | 0.2825 | 0.9271 | 0.4110% | 0.5600 | 0.4800 |
| Test (full history) | Autoencoder | Cold | 0.1134 | 0.1484 | 0.1286 | 0.0610 | 0.7994 | 0.5308% | 0.4200 | 0.2400 |
| Test (full history) | Autoencoder | Warm | 1.0000 | 0.0977 | 0.1779 | 0.1433 | 0.8233 | 0.0000% | 0.5600 | 0.3000 |
