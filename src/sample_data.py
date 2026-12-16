"""Build reproducible training and labeled test samples from the raw CSVs."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SEED = 42
TRAIN_CUSTOMERS = 400
TRAIN_FRAUD_CUSTOMERS = 200
TEST_CUSTOMERS = 100
MIN_TEST_FRAUD_ROWS = 130
TEST_NORMALS_PER_FRAUD = 7
DROP_COLUMNS = {"first", "last", "street", "dob"}


def read_transactions(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as source:
        header = next(csv.reader(source))
    if header[0] and not header[0].startswith("Unnamed:"):
        raise ValueError(f"Expected an unnamed index in the first column of {path}")

    columns = [name for name in header[1:] if name not in DROP_COLUMNS]
    transactions = pd.read_csv(
        path, usecols=columns, dtype={"cc_num": "string", "zip": "string", "trans_num": "string"}
    )
    return transactions.rename(columns={"trans_num": "transaction_id"})


def sample_train(transactions: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    fraud_customers = transactions.loc[transactions["is_fraud"].eq(1), "cc_num"].unique()
    selected_fraud = rng.choice(fraud_customers, size=TRAIN_FRAUD_CUSTOMERS, replace=False)
    remaining = transactions.loc[~transactions["cc_num"].isin(selected_fraud), "cc_num"].unique()
    selected_other = rng.choice(
        remaining, size=TRAIN_CUSTOMERS - TRAIN_FRAUD_CUSTOMERS, replace=False
    )
    selected = np.concatenate((selected_fraud, selected_other))
    sample = transactions.loc[transactions["cc_num"].isin(selected)]
    if len(sample) < 10_000:
        raise ValueError(f"Training sample contains only {len(sample):,} rows")
    return sample


def sample_test(transactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    fraud = transactions.loc[transactions["is_fraud"].eq(1)]
    if len(fraud) < MIN_TEST_FRAUD_ROWS:
        raise ValueError(f"Test source contains only {len(fraud):,} fraud rows")

    # Reserve enough randomly drawn fraud customers to meet the fraud minimum.
    fraud_counts = fraud.groupby("cc_num", sort=False).size()
    ordered_counts = fraud_counts.iloc[rng.permutation(len(fraud_counts))]
    last_customer = ordered_counts.cumsum().searchsorted(MIN_TEST_FRAUD_ROWS)
    priority = ordered_counts.index[: last_customer + 1]
    if len(priority) > TEST_CUSTOMERS:
        raise ValueError("The randomized fraud groups exceed the test customer budget")
    remaining = transactions.loc[~transactions["cc_num"].isin(priority), "cc_num"].unique()
    selected_other = rng.choice(remaining, size=TEST_CUSTOMERS - len(priority), replace=False)
    selected = np.concatenate((priority, selected_other))

    history = transactions.loc[transactions["cc_num"].isin(selected)]
    selected_fraud = history.loc[history["is_fraud"].eq(1)]
    normal = history.loc[history["is_fraud"].eq(0)].sample(
        n=len(selected_fraud) * TEST_NORMALS_PER_FRAUD, random_state=SEED
    )
    evaluation = pd.concat([selected_fraud, normal]).sample(frac=1, random_state=SEED)
    return history, evaluation


def write_sample(path: Path, sample: pd.DataFrame) -> None:
    # Keep the previous CSV available until its replacement has been written in full.
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        sample.to_csv(temporary_path, index=False)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train = sample_train(read_transactions(RAW_DIR / "fraudTrain.csv"))
    test_history, test = sample_test(read_transactions(RAW_DIR / "fraudTest.csv"))

    for name, sample in (
        ("train_sample.csv", train), ("test_history.csv", test_history), ("test_sample.csv", test)
    ):
        write_sample(PROCESSED_DIR / name, sample)
        fraud_count = sample["is_fraud"].sum()
        print(
            f"{name} | rows={len(sample):,} | fraud={fraud_count:,} "
            f"| rate={fraud_count / len(sample):.2%}"
        )


if __name__ == "__main__":
    main()
