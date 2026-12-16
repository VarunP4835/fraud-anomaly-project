"""Common read-only dashboard data contract for both backends."""

from contextlib import closing
import gzip
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "app" / "demo_data"
MODELS = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder"}
FEATURE_COLUMNS = (
    "hour_of_day", "day_of_week", "is_night", "txn_count_prior", "amt_avg_prior",
    "amt_std_prior", "amt_zscore", "amt_ratio_to_avg", "seconds_since_prev_txn",
    "txn_count_last_1h", "txn_count_last_24h", "category_share_prior", "is_new_category",
    "is_new_merchant", "distance_km", "has_history",
)
CUSTOMERS = """WITH customers AS (
    SELECT cc_num, ROW_NUMBER() OVER (ORDER BY cc_num) AS customer
    FROM (SELECT DISTINCT cc_num FROM public.transactions_test_history) AS selected
)"""


def postgres_frame(query):
    from src.load_to_postgres import connect

    with closing(connect()) as connection, connection.cursor() as cursor:
        connection.set_session(readonly=True)
        cursor.execute(query)
        return pd.DataFrame.from_records(cursor.fetchall(), columns=[col.name for col in cursor.description])


def transactions(backend):
    if backend == "snapshot":
        return pd.read_csv(DEMO / "transactions.csv.gz", parse_dates=["time"], float_precision="round_trip")
    features = ", ".join(f"f.{name}" for name in FEATURE_COLUMNS)
    return postgres_frame(CUSTOMERS + f"""
        SELECT f.transaction_id, c.customer, f.trans_date_trans_time AS time, f.category,
               f.amt::double precision AS amount, f.is_fraud, {features},
               e.transaction_id IS NOT NULL AS enriched,
               i.anomaly_score AS isolation_forest, a.anomaly_score AS autoencoder
        FROM public.features_test_full AS f JOIN customers AS c USING (cc_num)
        LEFT JOIN public.features_test AS e USING (transaction_id)
        JOIN public.anomaly_scores AS i ON i.transaction_id = f.transaction_id
         AND i.evaluation_set = 'features_test_full' AND i.model_name = 'isolation_forest'
        JOIN public.anomaly_scores AS a ON a.transaction_id = f.transaction_id
         AND a.evaluation_set = 'features_test_full' AND a.model_name = 'autoencoder'
        ORDER BY f.trans_date_trans_time, f.transaction_id
    """)


def timelines(backend):
    if backend == "snapshot":
        return pd.read_csv(DEMO / "timelines.csv.gz", parse_dates=["time"], float_precision="round_trip")
    return postgres_frame(CUSTOMERS + """
        SELECT c.customer, t.trans_date_trans_time AS time, t.amt::double precision AS amount,
               t.transaction_id, 'Test' AS period
        FROM public.transactions_test_history AS t JOIN customers AS c USING (cc_num)
        UNION ALL
        SELECT c.customer, w.trans_date_trans_time AS time, w.amt::double precision AS amount,
               NULL AS transaction_id, 'Warm-up' AS period
        FROM public.transactions_warmup AS w JOIN customers AS c USING (cc_num)
        ORDER BY customer, time, transaction_id
    """)


def thresholds(backend):
    path = DEMO / "thresholds.json" if backend == "snapshot" else ROOT / "models" / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))["thresholds"]


def explanation_payload(item):
    return {"header": item.header, "reasons": item.reasons, "unmet": item.unmet}


def snapshot_explanations():
    with gzip.open(DEMO / "explanations.json.gz", "rt", encoding="utf-8") as source:
        return json.load(source)
