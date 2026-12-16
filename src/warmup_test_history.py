"""Preserve cold results and re-score test features with earlier customer history."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from build_features import check_leakage, materialize_test_features
from diagnose_shift import WARMUP_HEADING, load_frozen_artifacts, markdown_table
from evaluate import DATASETS, MODELS, TEST_TABLES, measure, replace_test_scores, score_models
from load_to_postgres import ROOT, connect, copy_sample
from preprocess import ID_COLUMN, LABEL_COLUMN, TIME_COLUMN, feature_query, transform
from sample_data import RAW_DIR, read_transactions

RESULTS_HEADING = "\n## Warm-up history comparison\n"


def archive_cold_results(cursor):
    cursor.execute("""SELECT to_regclass('public.features_test_cold') IS NOT NULL,
                             to_regclass('public.features_test_full_cold') IS NOT NULL""")
    archived, full_archived = cursor.fetchone()
    if archived != full_archived:
        raise ValueError("The cold archive is incomplete")
    if archived:
        cursor.execute("DROP TABLE public.features_test, public.features_test_full")
        return

    cursor.execute("""ALTER TABLE public.features_test RENAME TO features_test_cold;
        ALTER TABLE public.features_test_full RENAME TO features_test_full_cold;
        ALTER TABLE public.anomaly_scores DROP CONSTRAINT anomaly_scores_model_name_check;
        ALTER TABLE public.anomaly_scores ADD CONSTRAINT anomaly_scores_model_name_check
            CHECK (model_name IN ('isolation_forest', 'autoencoder', 'isolation_forest_cold', 'autoencoder_cold'));
        UPDATE public.anomaly_scores SET model_name = model_name || '_cold'
        WHERE model_name IN ('isolation_forest', 'autoencoder');""")


def load_warmup(cursor):
    cursor.execute("SELECT DISTINCT cc_num FROM public.transactions_test_history")
    customers = {row[0] for row in cursor.fetchall()}
    raw = read_transactions(RAW_DIR / "fraudTrain.csv")
    warmup = raw.loc[raw["cc_num"].isin(customers)]
    covered = set(warmup["cc_num"])
    cursor.execute("""DROP TABLE IF EXISTS public.transactions_warmup;
        CREATE TABLE public.transactions_warmup (LIKE public.transactions_test_history INCLUDING ALL)""")
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "warmup.csv"
        warmup.to_csv(source, index=False)
        copy_sample(cursor, "transactions_warmup", source)

    cursor.execute("""SELECT COUNT(*), COUNT(DISTINCT cc_num),
        MAX(trans_date_trans_time) < (SELECT MIN(trans_date_trans_time) FROM public.transactions_test_history)
        FROM public.transactions_warmup""")
    count, customer_count, strictly_earlier = cursor.fetchone()
    if (count, customer_count) != (len(warmup), len(covered)) or not strictly_earlier:
        raise ValueError("Warm-up row totals or chronological boundary failed verification")
    return count, len(customers - covered), len(customers)


def read_test_rows(cursor, table):
    cursor.execute(feature_query(table))
    return pd.DataFrame.from_records(cursor.fetchall(), columns=[col.name for col in cursor.description])


def archived_scores(cursor, test_rows, thresholds):
    datasets = {}
    for dataset, rows in test_rows.items():
        by_model = {}
        for model in MODELS:
            cursor.execute("""SELECT transaction_id, anomaly_score, flagged FROM public.anomaly_scores
                WHERE evaluation_set = %s AND model_name = %s""", (dataset, model + "_cold"))
            scores = pd.DataFrame.from_records(cursor.fetchall(), columns=[ID_COLUMN, "score", "flagged"])
            if len(scores) != len(rows):
                raise ValueError(f"Archived score count differs for {dataset} / {model}")
            scores = scores.set_index(ID_COLUMN).reindex(rows[ID_COLUMN])
            values = scores["score"].to_numpy()
            if not np.isfinite(values).all() or not np.array_equal(scores["flagged"], values >= thresholds[model]):
                raise ValueError(f"Archived scores cannot be reproduced for {dataset} / {model}")
            by_model[model] = values
        datasets[dataset] = by_model
    return datasets


def compare(test_rows, scores_before, scores_after, thresholds):
    rows = []
    for dataset, test in test_rows.items():
        for model, model_name in MODELS.items():
            for name, scores in (("Cold", scores_before), ("Warm", scores_after)):
                result = measure(test, scores[dataset][model], thresholds[model])
                tn, fp = result.matrix[0]
                rows.append((DATASETS[dataset], model_name, name, f"{result.precision:.4f}",
                             f"{result.recall:.4f}", f"{result.f1:.4f}", f"{result.pr_auc:.4f}",
                             f"{result.roc_auc:.4f}", f"{fp / (tn + fp):.4%}",
                             f"{result.precision_at_50:.4f}", f"{result.precision_at_100:.4f}"))
    return markdown_table(("Dataset", "Model", "History", "Precision", "Recall", "F1", "PR-AUC (AP)",
                           "ROC-AUC", "FPR", "P@50", "P@100"), rows)


def add_report_section(path, heading, body):
    original = path.read_text(encoding="utf-8").split(heading, 1)[0].rstrip()
    path.write_text(f"{original}\n{heading}\n{body}\n", encoding="utf-8")


def main():
    config, preprocessor, forest, autoencoder = load_frozen_artifacts()
    thresholds = config["thresholds"]
    metadata = [ID_COLUMN, TIME_COLUMN, LABEL_COLUMN]
    with closing(connect()) as connection, connection, connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        archive_cold_results(cursor)
        count, missing, customers = load_warmup(cursor)
        materialize_test_features(cursor, warmup=True)
        check_leakage(cursor, warmup=True)
        cold_rows = {table: read_test_rows(cursor, table + "_cold") for table in TEST_TABLES}
        warm_rows = {table: read_test_rows(cursor, table) for table in TEST_TABLES}
        for table in TEST_TABLES:
            pd.testing.assert_frame_equal(cold_rows[table][metadata], warm_rows[table][metadata])
        scores_before = archived_scores(cursor, cold_rows, thresholds)

        enriched, full = (warm_rows[table] for table in TEST_TABLES)
        subset = pd.Index(full[ID_COLUMN]).get_indexer(enriched[ID_COLUMN])
        if (subset < 0).any():
            raise ValueError("An enriched test transaction is absent from the warm full history")
        pd.testing.assert_frame_equal(full.iloc[subset].reset_index(drop=True), enriched)
        full_scores = score_models(forest, autoencoder, transform(preprocessor, full))
        scores_after = {"features_test": {model: values[subset] for model, values in full_scores.items()},
                        "features_test_full": full_scores}
        persisted = replace_test_scores(cursor, warm_rows, scores_after, thresholds)
        table = compare(warm_rows, scores_before, scores_after, thresholds)

    coverage = (f"Loaded {count:,} earlier transactions for {customers - missing} of {customers} test customers. "
                f"**{missing} customers had no earlier transactions.** The leakage check matched the first 100 "
                "test rows for one customer with warm-up history. Both models and thresholds were reused from Stage 3.")
    report = ROOT / "reports"
    add_report_section(report / "results.md", RESULTS_HEADING, f"{coverage}\n\n{table}")
    add_report_section(report / "diagnostics.md", WARMUP_HEADING,
                       f"{coverage}\n\nThe fixed-threshold before/after metrics are in [results.md](results.md).")
    print(coverage, flush=True)
    print(f"Archived the cold scores and wrote {persisted:,} active warm scores.", flush=True)
    print(table, flush=True)


if __name__ == "__main__":
    main()
