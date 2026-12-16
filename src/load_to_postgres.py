"""Replace the PostgreSQL sample tables and report SQL verification results."""

import csv
from contextlib import closing
from pathlib import Path

import psycopg2
from dotenv import dotenv_values
from psycopg2 import sql

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
SAMPLES = {
    "transactions_train": "train_sample.csv",
    "transactions_test_history": "test_history.csv",
    "transactions_test": "test_sample.csv",
}
DB_KEYS = {
    "host": "DB_HOST",
    "port": "DB_PORT",
    "user": "DB_USER",
    "password": "DB_PASSWORD",
    "dbname": "DB_NAME",
}


def connect():
    # Read the file directly and pass values to libpq without URL parsing.
    settings = dotenv_values(ROOT / ".env", interpolate=False)
    missing = [key for key in DB_KEYS.values() if not settings.get(key)]
    if missing:
        raise SystemExit(f"Set these values in {ROOT / '.env'}: {', '.join(missing)}")

    parameters = {parameter: settings[key] for parameter, key in DB_KEYS.items()}
    try:
        return psycopg2.connect(**parameters, connect_timeout=5)
    except psycopg2.OperationalError as error:
        message = str(error).replace(parameters["password"], "[redacted]").strip()
        raise SystemExit(f"PostgreSQL connection failed: {message}") from None


def copy_sample(cursor, table: str, path: Path) -> None:
    with path.open(encoding="utf-8", newline="") as source:
        columns = next(csv.reader(source), [])
        if not columns:
            raise ValueError(f"Missing CSV header in {path}")
        source.seek(0)
        statement = sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT CSV, HEADER TRUE)").format(
            sql.Identifier("public", table), sql.SQL(", ").join(map(sql.Identifier, columns))
        )
        cursor.copy_expert(statement, source)


def load_samples(connection) -> None:
    # PostgreSQL rolls back the schema replacement and all three copies on failure.
    with connection, connection.cursor() as cursor:
        cursor.execute((ROOT / "sql" / "schema.sql").read_text(encoding="utf-8"))
        for table, filename in SAMPLES.items():
            copy_sample(cursor, table, PROCESSED_DIR / filename)


def verify_samples(connection) -> None:
    with connection, connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        for table in SAMPLES:
            identifier = sql.Identifier("public", table)
            cursor.execute(
                sql.SQL("SELECT COUNT(*), COUNT(*) FILTER (WHERE is_fraud = 1) FROM {}").format(
                    identifier
                )
            )
            rows, fraud = cursor.fetchone()
            rate = f"{fraud / rows:.2%}" if rows else "n/a"
            print(f"{table} | rows={rows:,} | fraud={fraud:,} | rate={rate}")
            cursor.execute(
                sql.SQL(
                    """SELECT trans_date_trans_time, merchant, category, amt, is_fraud
                       FROM {}
                       ORDER BY trans_date_trans_time, cc_num, merchant, amt
                       LIMIT 5"""
                ).format(identifier)
            )
            print("trans_date_trans_time | merchant | category | amt | is_fraud")
            for row in cursor.fetchall():
                print(" | ".join(map(str, row)))


def main() -> None:
    with closing(connect()) as connection:
        load_samples(connection)
        verify_samples(connection)


if __name__ == "__main__":
    main()
