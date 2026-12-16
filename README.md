# Financial Transaction Anomaly Detection and Insight Dashboard

The dashboard ranks simulated card transactions for analyst review. It combines PostgreSQL behavioral features, two saved anomaly models, and applicable rules retrieved from a small project policy library. Analysts can inspect scores, review customer timelines, and explore alert volume at different thresholds.

```text
Kaggle fraudTrain.csv / fraudTest.csv
                  |
                  v
PostgreSQL customer histories and 16 behavioral features
                  |
                  v
Isolation Forest / PyTorch autoencoder -> saved scores and validation thresholds
                  |
                  v
MiniLM + LangChain FAISS -> policy retrieval -> trigger checks -> Streamlit review
```

**Tech stack** Python, PostgreSQL, scikit-learn, PyTorch, Hugging Face MiniLM, FAISS, LangChain, Streamlit, and Matplotlib.

## Transaction samples

The sampling script uses seed `42` and keeps every training transaction for 400 randomly selected customers, including at least 200 who have a fraud transaction. For the test history it reserves enough randomly drawn fraud customers to include at least 130 fraud transactions, then randomly fills the 100-customer sample from the remaining customers. It writes all those customers' transactions to `test_history.csv`. The evaluation sample includes all fraud rows from that history and seven randomly sampled normal rows from the same history per fraud row.

Every sample keeps `cc_num` for grouping, uses the original `trans_num` as `transaction_id`, and omits the source index, `first`, `last`, `street`, and `dob`. PostgreSQL enforces unique transaction IDs and an evaluation-to-history foreign key.

| Dataset | Rows | Fraud | Fraud rate |
|---|---:|---:|---:|
| Training | 521,157 | 3,273 | 0.63% |
| Enriched test | 2,048 | 256 | 12.50% |
| Full test histories | 56,213 | 256 | 0.46% |

The enriched set changes the class mix by sampling its normal rows. The full-history set keeps every test-period transaction for the 100 selected customers, so 0.46% is the observed rate for that cohort. Customer selection prioritized coverage of fraud examples.

Put `fraudTrain.csv` and `fraudTest.csv` in `data/raw/`. Use the existing `.env` with the connection settings for the local PostgreSQL database `fraud_db`. See `.env.example` for the variable names. Quote a password that contains special characters, as shown in the example. Set up `.venv` with the dependencies in `requirements.txt` and install only packages that are missing from that environment.

```powershell
python -m venv .venv --system-site-packages
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the pipeline from the project root.

```powershell
& .\.venv\Scripts\python.exe src/sample_data.py
& .\.venv\Scripts\python.exe src/load_to_postgres.py
& .\.venv\Scripts\python.exe src/build_features.py
```

The sampler overwrites the three CSVs in `data/processed/`. The loader replaces the three transaction tables and indexes from `sql/schema.sql`, then loads all three CSVs in one transaction. It queries the row and fraud counts after commit. Rebuild the feature tables after replacing the transaction samples.

## SQL features

`sql/feature_calculation.sql` contains the shared feature windows. `src/build_features.py` computes `features_train` from `transactions_train` and uses `sql/features.sql` to materialize `features_test_full` and its labeled subset `features_test`. Historical features use strictly earlier timestamps within the supplied history and exclude all transactions at the current timestamp. The one-hour and 24-hour boundaries include transactions exactly one or 24 hours earlier. Hours use the dataset timestamp, night covers 22:00 through 05:59, and day of week uses Sunday as 0.

- With no prior history, `has_history` is false. Prior counts, mean, standard deviation, time since the previous transaction, and category share default to zero.
- The prior standard deviation is the sample standard deviation and defaults to zero with fewer than two prior transactions. The z-score defaults to zero when the prior standard deviation is zero or undefined. The amount ratio defaults to one when the prior mean is zero or undefined.
- A known category or merchant is new on its first occurrence. A missing category has zero share and a false novelty flag. A missing merchant also has a false novelty flag. Distance uses the current transaction's coordinates and stays NULL when any coordinate is missing.

The feature builder prints row counts, null counts, and three sample rows per table. It compares the first 100 transactions of one test customer between a full-history build and a prefix-only build using the same SQL.

## Exploratory analysis

`notebooks/01_eda.ipynb` uses PostgreSQL training data and saves eight plots to `reports/figures/`. The final cell records six observations from the executed notebook.

```powershell
& .\.venv\Scripts\python.exe -m nbconvert --execute --to notebook --inplace notebooks/01_eda.ipynb
```

## Modeling and evaluation

Run from the project root after building the feature tables.

```powershell
& .\.venv\Scripts\python.exe src/evaluate.py
```

The final 15% of `features_train` by transaction time forms validation. All transactions tied at the boundary go into validation. Model inputs are the 16 engineered features, amount, and one-hot category. The earlier normal training rows fit all imputation, scaling, and category encoding. Preprocessing applies `log1p` to nonnegative amounts, prior amount statistics, counts, gaps, and the amount ratio, and `arcsinh` to the signed amount z-score. The numeric blocks are standardized and the flags and one-hot columns retain their binary scale.

Isolation Forest fits the full earlier training portion and uses `-score_samples` as its anomaly score. The autoencoder fits only normal rows from that portion, uses per-row reconstruction MSE for scoring, and restores the weights with the lowest normal-validation MSE. Training uses seed 42. Architecture and training settings are saved with the model configuration.

For each model, the threshold maximizes F1 across the labeled validation rows. Exact ties favor the higher threshold. A score at or above that threshold flags the transaction. The thresholds are saved before either test set is read, and both test sets use those fixed values. The report uses non-interpolated average precision for PR-AUC and breaks score ties for precision@50 and precision@100 by transaction ID.

The run writes the fitted scaler and encoder in `models/preprocessor.joblib`, the Isolation Forest in `models/isolation_forest.joblib`, the PyTorch weights in `models/autoencoder.pt`, and the settings and thresholds in `models/config.json`. It writes `reports/results.md` and four plots in `reports/figures/`. It also replaces the PostgreSQL `anomaly_scores` rows in one transaction. The score table key is `(evaluation_set, model_name, transaction_id)`, and transactions shared by the two sets have identical scores and flags.

## Frozen-threshold shift diagnostic

```powershell
& .\.venv\Scripts\python.exe src/diagnose_shift.py
```

The diagnostic compares normal rows in chronological validation and cold full test history. It uses the cold archive when available. Run warm-up when rows with fewer than 100 prior transactions account for most false positives and have a higher false-positive rate than the 100+ group.

```powershell
& .\.venv\Scripts\python.exe src/warmup_test_history.py
```

Warm-up loads the earlier transactions for the test customers, preserves the original test feature tables and score model names with `_cold` suffixes, and updates the active test features and scores in one transaction. Both scripts reuse the Stage 3 artifacts and thresholds. The results report contains the fixed-threshold comparison.

Warm-up was chosen after diagnosing test behavior. In the cold full-history run, 85.4% of Isolation Forest false positives had fewer than 100 prior transactions. Adding 131,156 earlier transactions lowered its full-history false-positive rate from 2.80% to 0.41% and raised precision from 7.29% to 33.14%. Recall fell from 48.05% to 44.53%. The autoencoder registered zero false positives on the warmed test cohort and caught 25 of 256 fraud cases. These comparisons use the original validation thresholds, `0.50288338929549303` for Isolation Forest and `0.87549936771392822` for the autoencoder. [Model results](reports/results.md) · [Shift diagnosis](reports/diagnostics.md)

| Warm test set | Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Enriched | Isolation Forest | 0.9194 | 0.4453 | 0.6000 | 0.9267 |
| Enriched | Autoencoder | 1.0000 | 0.0977 | 0.1779 | 0.8292 |
| Full history | Isolation Forest | 0.3314 | 0.4453 | 0.3800 | 0.9271 |
| Full history | Autoencoder | 1.0000 | 0.0977 | 0.1779 | 0.8233 |

## Policy retrieval and explanations

Run from the project root.

```powershell
& .\.venv\Scripts\python.exe src/rag.py build-index
& .\.venv\Scripts\python.exe src/evaluate_rag.py
& .\.venv\Scripts\python.exe src/export_demo.py
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The build creates a LangChain FAISS index for the illustrative Markdown rules in `rag/policies/` using the pinned `sentence-transformers/all-MiniLM-L6-v2` checkpoint. It stores the index, manifest, and checkpoint cache in `models/rag_index/`. Once cached, explanation runs load the encoder locally. Rebuild the index after editing policies.

Call `src.rag.explain_transaction(transaction_id, model_name)` with `isolation_forest` or `autoencoder`. It returns display-ready Markdown in `text` and six structured trigger checks in `checks`. The CLI exposes the same call as `src/rag.py explain <transaction_id> <model_name>`. The score and transaction facts come from the active warmed PostgreSQL data. The deterministic template shows up to three applicable rules, cites the real values, marks history requirements as preconditions, and displays unmet rules separately.

In the Stage 4 top-three evaluation, 80 of 114 flagged true frauds had at least one satisfied rule (70.2%). The trigger failed for 141 of the 342 retrieved rules (41.2% retrieval noise). The later six-candidate version raised coverage to 72.81% and noise to 55.12%. All 10 flagged false positives matched a rule at both depths. [Grounding evaluation](reports/rag_eval.md)

## Dashboard

The four-section dashboard reads cached PostgreSQL queries in read-only transactions. It uses active warm-history scores, the original validation thresholds, and the saved local policy index. Its rule table shows cosine similarity and trigger status for each candidate. Launch from the project root with `streamlit run app.py` after activating `.venv`, or use the environment interpreter directly.

```powershell
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.headless=true
```

The portable demo has a separate entry point for its dashboard. Use `requirements.txt` for PostgreSQL mode and `.env.example` as a configuration reference.

```powershell
$env:DATA_BACKEND = 'postgres'
& 'C:\fraud-anomaly-project\.venv\Scripts\python.exe' -m streamlit run app/streamlit_app.py --server.headless=true
```

The snapshot contains compressed test data, anonymized customer indexes, timelines, the rule documents, and explanations for all 369 frozen model flags. It uses `requirements-app.txt` and its runtime works independently of PostgreSQL and the embedding packages. For a portable deployment, copy the `app/` directory and `requirements-app.txt`. The dashboard defaults to the frozen threshold, and label reveal is off. Exploratory threshold changes apply to the view. Explanations in the snapshot cover the original frozen flags.

```powershell
& 'C:\fraud-anomaly-project\.venv\Scripts\python.exe' -m pip install -r requirements-app.txt
$env:DATA_BACKEND = 'snapshot'
& 'C:\fraud-anomaly-project\.venv\Scripts\python.exe' -m streamlit run app/streamlit_app.py --server.headless=true
```

Streamlit serves the dashboard at `http://localhost:8501` by default. The sidebar switches the model and dataset, filters by category and time, and controls label visibility. The detail tab shows prior customer behavior, rule evidence, and the full customer timeline.

## Project structure

| Path | Purpose |
|---|---|
| `data/raw/`, `data/processed/` | Kaggle simulation inputs and derived samples |
| `sql/`, `src/` | Database loading, feature generation, modeling, diagnostics, retrieval, and snapshot export |
| `notebooks/01_eda.ipynb` | Executed training-data exploration |
| `rag/policies/` | 21 self-written project rules |
| `models/` | Fitted preprocessing, models, frozen thresholds, and policy index |
| `reports/` | Results, diagnostics, grounding evaluation, and figures |
| `app.py`, `app/`, `tests/` | PostgreSQL review dashboard, portable data and dashboard, smoke and grounding checks |

## Limitations

- The transactions are simulated. The 256 test frauds come from 100 selected customers, so small differences in metrics carry limited weight.
- The enriched and full-history sets share fraud transactions. Their different class mixes affect precision and related metrics.
- Warm-up was selected using test diagnostics, and three customers had no train-period history. A separate holdout would be needed to estimate how the fix generalizes.
- The autoencoder has low recall at the frozen threshold. Its zero observed warm false positives should be read alongside the 231 fraud cases it missed.
- The policy rules were written for this project as review cues. The Stage 4 top-three retrieval had 41.2% noise among the true-fraud flags. Explanations describe recorded transaction facts and applicable rules. Explaining a model's internal decision requires separate attribution analysis.

## Screenshots

_Placeholder for overview and transaction-detail screenshots._
