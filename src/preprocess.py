"""Read feature tables and fit preprocessing on chronological, normal training rows."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sqlalchemy import create_engine, text

from build_features import FEATURES
from load_to_postgres import connect

TIME_COLUMN = "trans_date_trans_time"
ID_COLUMN = "transaction_id"
LABEL_COLUMN = "is_fraud"
MODEL_INPUTS = (*FEATURES, "amt", "category")
TABLES = ("features_train", "features_test", "features_test_full")
LOG_COLUMNS = (
    "amt", "txn_count_prior", "amt_avg_prior", "amt_std_prior", "amt_ratio_to_avg",
    "seconds_since_prev_txn", "txn_count_last_1h", "txn_count_last_24h",
)
FLAG_COLUMNS = ("is_night", "is_new_category", "is_new_merchant", "has_history")
LINEAR_COLUMNS = ("hour_of_day", "day_of_week", "category_share_prior", "distance_km")


def feature_engine():
    return create_engine("postgresql+psycopg2://", creator=connect)


def feature_query(table: str) -> str:
    if table not in (*TABLES, "features_test_cold", "features_test_full_cold"):
        raise ValueError(f"Unexpected feature table: {table}")
    columns = ", ".join((ID_COLUMN, TIME_COLUMN, LABEL_COLUMN, *FEATURES,
                         "amt::double precision AS amt", "category"))
    return f"SELECT {columns} FROM public.{table} ORDER BY {TIME_COLUMN}, {ID_COLUMN}"


def read_feature_table(connection, table: str) -> pd.DataFrame:
    return pd.read_sql_query(text(feature_query(table)), connection)


def chronological_split(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    times = rows[TIME_COLUMN]
    if not times.is_monotonic_increasing or times.hasnans:
        raise ValueError("Training rows must be ordered by a non-null transaction timestamp")
    # Keep all transactions at the boundary time in validation if that time is tied.
    boundary = times.iloc[len(rows) * 85 // 100]
    split = times.searchsorted(boundary, side="left")
    if split == 0:
        raise ValueError("The chronological split leaves no earlier training transactions")
    return rows.iloc[:split], rows.iloc[split:]


def model_inputs(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.loc[:, list(MODEL_INPUTS)].astype(dict.fromkeys(FLAG_COLUMNS, np.float32))


def fit_preprocessor(training: pd.DataFrame) -> ColumnTransformer:
    preprocessor = ColumnTransformer(
        [
            ("log", make_pipeline(
                SimpleImputer(strategy="median"),
                FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                StandardScaler(),
            ), list(LOG_COLUMNS)),
            ("signed", make_pipeline(
                SimpleImputer(strategy="median"),
                FunctionTransformer(np.arcsinh, feature_names_out="one-to-one"),
                StandardScaler(),
            ), ["amt_zscore"]),
            ("linear", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
             list(LINEAR_COLUMNS)),
            ("flags", SimpleImputer(strategy="constant", fill_value=0), list(FLAG_COLUMNS)),
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["category"]),
        ],
        verbose_feature_names_out=False,
    )
    normal = training[LABEL_COLUMN].eq(0)
    return preprocessor.fit(model_inputs(training.loc[normal]))


def transform(preprocessor: ColumnTransformer, rows: pd.DataFrame) -> np.ndarray:
    matrix = np.asarray(preprocessor.transform(model_inputs(rows)), dtype=np.float32, order="C")
    if not np.isfinite(matrix).all():
        raise ValueError("Preprocessing produced a non-finite model input")
    return matrix
