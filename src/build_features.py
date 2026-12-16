"""Build the PostgreSQL feature tables and verify their counts and chronology."""

from contextlib import closing

from psycopg2 import sql

from load_to_postgres import ROOT, connect

FEATURES = (
    "hour_of_day", "day_of_week", "is_night", "txn_count_prior", "amt_avg_prior",
    "amt_std_prior", "amt_zscore", "amt_ratio_to_avg", "seconds_since_prev_txn",
    "txn_count_last_1h", "txn_count_last_24h", "category_share_prior",
    "is_new_category", "is_new_merchant", "distance_km", "has_history",
)
PREFIX_LENGTH = 100


def install_feature_calculation(cursor) -> None:
    cursor.execute((ROOT / "sql" / "feature_calculation.sql").read_text(encoding="utf-8"))


def materialize_test_features(cursor, *, warmup: bool) -> None:
    source = "SELECT * FROM public.transactions_test_history"
    if warmup:
        source += " UNION ALL SELECT * FROM public.transactions_warmup"
    cursor.execute("CREATE OR REPLACE TEMP VIEW feature_source AS " + source)
    install_feature_calculation(cursor)
    cursor.execute((ROOT / "sql" / "features.sql").read_text(encoding="utf-8"))


def check_leakage(cursor, *, warmup: bool = False) -> None:
    eligible = """
        WHERE EXISTS (SELECT 1 FROM public.transactions_warmup AS w WHERE w.cc_num = h.cc_num)
    """ if warmup else ""
    cursor.execute(
        f"""SELECT h.cc_num FROM public.transactions_test_history AS h {eligible}
            GROUP BY h.cc_num HAVING COUNT(*) > %s
            ORDER BY COUNT(*) DESC, h.cc_num LIMIT 1""",
        (PREFIX_LENGTH,),
    )
    customer = cursor.fetchone()
    if customer is None:
        raise ValueError(f"Leakage check needs a test customer with more than {PREFIX_LENGTH} rows")

    cursor.execute(
        """SELECT * FROM public.features_test_full WHERE cc_num = %s
           ORDER BY trans_date_trans_time, transaction_id LIMIT %s""",
        (customer[0], PREFIX_LENGTH),
    )
    baseline = cursor.fetchall()
    prefix = """(SELECT * FROM public.transactions_test_history WHERE cc_num = %s
                 ORDER BY trans_date_trans_time, transaction_id LIMIT %s)"""
    params = (customer[0], PREFIX_LENGTH)
    if warmup:
        prefix += " UNION ALL SELECT * FROM public.transactions_warmup WHERE cc_num = %s"
        params += (customer[0],)
    cursor.execute("CREATE OR REPLACE TEMP VIEW feature_source AS " + prefix, params)
    cursor.execute(
        """SELECT c.* FROM pg_temp.calculated_features AS c
           JOIN public.transactions_test_history AS h USING (transaction_id)
           ORDER BY c.trans_date_trans_time, c.transaction_id"""
    )
    if len(baseline) != PREFIX_LENGTH or baseline != cursor.fetchall():
        raise ValueError("Leakage check failed: prefix values differ from full-history values")
    print(f"Leakage check PASS | first {PREFIX_LENGTH} rows match full-history results exactly")


def verify_table(cursor, table: str, source: str) -> None:
    identifier = sql.Identifier("public", table)
    null_counts = sql.SQL(", ").join(
        sql.SQL("COUNT(*) - COUNT({})").format(sql.Identifier(feature)) for feature in FEATURES
    )
    cursor.execute(
        sql.SQL("SELECT COUNT(*), COUNT(*) FILTER (WHERE is_fraud = 1), {} FROM {}").format(
            null_counts, identifier
        )
    )
    rows, fraud, *nulls = cursor.fetchone()
    cursor.execute(
        sql.SQL("SELECT COUNT(*), COUNT(*) FILTER (WHERE is_fraud = 1) FROM {}").format(
            sql.Identifier("public", source)
        )
    )
    if (rows, fraud) != cursor.fetchone():
        raise ValueError(f"{table} counts differ from {source}")

    print(f"{table} | rows={rows:,} | fraud={fraud:,}")
    print("Nulls | " + " | ".join(f"{name}={count:,}" for name, count in zip(FEATURES, nulls)))
    cursor.execute(
        sql.SQL(
            """SELECT transaction_id, trans_date_trans_time, amt, category, is_fraud,
                      txn_count_prior, amt_zscore, distance_km, has_history
               FROM {} ORDER BY trans_date_trans_time, transaction_id LIMIT 3"""
        ).format(identifier)
    )
    print(" | ".join(column.name for column in cursor.description))
    for row in cursor.fetchall():
        print(" | ".join(map(str, row)))


def main() -> None:
    with closing(connect()) as connection, connection, connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        cursor.execute("SELECT to_regclass('public.features_test_full_cold') IS NOT NULL")
        warmup = cursor.fetchone()[0]
        cursor.execute("DROP TABLE IF EXISTS public.features_train, public.features_test, public.features_test_full")
        cursor.execute("CREATE TEMP VIEW feature_source AS SELECT * FROM public.transactions_train")
        install_feature_calculation(cursor)
        cursor.execute("""CREATE TABLE public.features_train AS SELECT * FROM pg_temp.calculated_features;
                          ALTER TABLE public.features_train ADD PRIMARY KEY (transaction_id)""")
        materialize_test_features(cursor, warmup=warmup)
        check_leakage(cursor, warmup=warmup)
        verify_table(cursor, "features_train", "transactions_train")
        verify_table(cursor, "features_test", "transactions_test")
        verify_table(cursor, "features_test_full", "transactions_test_history")


if __name__ == "__main__":
    main()
