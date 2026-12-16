"""Compare normal-row false alarms at the saved Stage 3 operating points."""

import json

from joblib import load
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sqlalchemy import text
import torch

from autoencoder import Autoencoder, reconstruction_scores
from load_to_postgres import ROOT
from preprocess import ID_COLUMN, MODEL_INPUTS, TIME_COLUMN, feature_engine, transform

MODELS = ("isolation_forest", "autoencoder")
HISTORY_LABELS = ("0", "1–4", "5–19", "20–99", "100+")
AGE_MONTH_DAYS = 365.2425 / 12
WARMUP_HEADING = "\n## Warm-up outcome\n"


def read_normals(connection, table, *, start=None):
    if table not in {"features_train", "features_test_full", "features_test_full_cold"}:
        raise ValueError(f"Unexpected diagnostic input: {table}")
    model_columns = ", ".join(
        "f.amt::double precision AS amt" if name == "amt" else f"f.{name}" for name in MODEL_INPUTS
    )
    cutoff = f"AND f.{TIME_COLUMN} >= :start" if start is not None else ""
    return pd.read_sql_query(text(f"""
        WITH first_transaction AS (
            SELECT cc_num, MIN({TIME_COLUMN}) AS first_time FROM public.{table} GROUP BY cc_num
        )
        SELECT f.{ID_COLUMN}, f.{TIME_COLUMN}, t.first_time, {model_columns}
        FROM public.{table} AS f JOIN first_transaction AS t USING (cc_num)
        WHERE f.is_fraud = 0 {cutoff}
        ORDER BY f.{TIME_COLUMN}, f.{ID_COLUMN}
    """), connection, params={"start": start} if start is not None else None)


def read_test_flags(connection, normals, thresholds, suffix):
    results = {}
    for model in MODELS:
        stored = pd.read_sql_query(text("""
            SELECT transaction_id, anomaly_score, flagged FROM public.anomaly_scores
            WHERE evaluation_set = 'features_test_full' AND model_name = :model
        """), connection, params={"model": model + suffix}).set_index(ID_COLUMN)
        stored = stored.reindex(normals[ID_COLUMN])
        expected = stored["anomaly_score"].ge(thresholds[model]).to_numpy()
        if stored.isna().any().any() or not np.array_equal(stored["flagged"].to_numpy(), expected):
            raise ValueError(f"Stored test flags disagree with the frozen {model} threshold")
        results[model] = expected
    return results


def group_rates(rows, flags, key):
    frame = pd.DataFrame({"bucket": key, **flags}, index=rows.index)
    grouped = frame.groupby("bucket", observed=False)
    counts = grouped.size().rename("normals").to_frame().join(grouped[list(MODELS)].sum())
    return counts.sort_index()


def group_tables(rows, flags):
    history = pd.cut(rows["txn_count_prior"], [-1, 0, 4, 19, 99, np.inf], labels=HISTORY_LABELS)
    age = ((rows[TIME_COLUMN] - rows["first_time"]).dt.total_seconds() / (86400 * AGE_MONTH_DAYS))
    age = np.floor(age).astype(int)
    month = rows[TIME_COLUMN].dt.to_period("M").astype(str)
    return group_rates(rows, flags, history), group_rates(rows, flags, age), group_rates(rows, flags, month)


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def summarize_rates(groups):
    rows = []
    for sample, group in groups.items():
        for bucket, row in group.iterrows():
            count, forest, ae = map(int, row)
            forest_rate = f"{forest / count:.2%}" if count else "—"
            ae_rate = f"{ae / count:.2%}" if count else "—"
            rows.append((sample, bucket, f"{count:,}", f"{forest:,}", forest_rate, f"{ae:,}", ae_rate))
    return markdown_table(("Sample", "Bucket", "Normal rows", "IF false positives", "IF FPR",
                           "AE false positives", "AE FPR"), rows)


def compare_inputs(validation, test, names):
    distances = [wasserstein_distance(a, b) for a, b in zip(validation.T, test.T, strict=True)]
    quantiles = (.01, .10, .50, .90, .99)
    stats = []
    for index in np.argsort(-np.asarray(distances), kind="stable"):
        a, b = validation[:, index], test[:, index]
        stats.append((names[index], distances[index], a.mean(dtype=np.float64),
                      b.mean(dtype=np.float64), np.quantile(a, quantiles), np.quantile(b, quantiles)))
    return stats


def format_inputs(stats):
    def series(values):
        return " / ".join(f"{value:.4f}" for value in values)

    return markdown_table(("Model input", "Wasserstein distance", "Validation mean", "Test mean",
                           "Validation p01 / p10 / p50 / p90 / p99", "Test p01 / p10 / p50 / p90 / p99"),
                          ((name, f"{distance:.4f}", f"{a:.4f}", f"{b:.4f}", series(qa), series(qb))
                           for name, distance, a, b, qa, qb in stats))


def plot_rates(directory, history, age, months, stats):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    for ax, groups, xlabel in zip(axes, (history, age, months),
                                  ("Prior transactions", "Elapsed months in source table", "Calendar month")):
        for sample, group in groups.items():
            rate = group["isolation_forest"] / group["normals"].replace(0, np.nan)
            ax.plot(group.index, rate, marker="o", label=sample)
        ax.set_xlabel(xlabel)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.25)
        ax.legend()
    axes[0].set_ylabel("False-positive rate on normal rows")
    axes[1].set_xticks(sorted(set().union(*(set(group.index) for group in age.values()))))
    fig.suptitle("Isolation Forest false positives at the frozen threshold")
    fig.savefig(directory / "shift_false_positive_rates.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    ax.barh([row[0] for row in stats[:10]], [row[1] for row in stats[:10]], color="#24618f")
    ax.invert_yaxis()
    ax.set(xlabel="Wasserstein distance in model-input units", title="Largest normal-row input shifts")
    ax.grid(axis="x", alpha=.25)
    fig.savefig(directory / "shift_model_inputs.png", dpi=150)
    plt.close(fig)


def build_report(validation, test, flags, matrices, names, thresholds, *, archived):
    samples = ("Validation", "Full test history")
    val_groups, test_groups = (group_tables(rows, preds) for rows, preds in zip((validation, test), flags))
    history = dict(zip(samples, (val_groups[0], test_groups[0])))
    age = dict(zip(samples, (val_groups[1], test_groups[1])))
    months = {samples[1]: test_groups[2]}
    stats = compare_inputs(*matrices, names)
    test_history = test_groups[0]
    low_normals, low_fp = test_history.iloc[:-1][["normals", "isolation_forest"]].sum()
    high_normals, high_fp = test_history.iloc[-1][["normals", "isolation_forest"]]
    val_fp = int(flags[0]["isolation_forest"].sum())
    test_fp = int(flags[1]["isolation_forest"].sum())
    low_share = low_fp / test_fp
    low_rate, high_rate = low_fp / low_normals, high_fp / high_normals
    warmup = bool(low_share > .5 and low_rate > high_rate)
    early_fp = int(test_history.iloc[:3]["isolation_forest"].sum())
    val_rate, test_rate = val_fp / len(validation), test_fp / len(test)
    by_month = test_groups[2]
    month_rates = by_month["isolation_forest"] / by_month["normals"]
    top = ", ".join(f"`{name}` ({distance:.3f})" for name, distance, *_ in stats[:5])
    summary = (
        f"At the frozen Isolation Forest threshold `{thresholds['isolation_forest']:.17g}`, "
        f"validation had {val_fp:,}/{len(validation):,} false positives ({val_rate:.2%}) and full test history had "
        f"{test_fp:,}/{len(test):,} ({test_rate:.2%}), a {test_rate / val_rate:.1f}× increase. "
        "These rates use only normal rows, so a difference in fraud prevalence cannot explain the increase.\n\n"
        f"Low-history rows (0–99 prior transactions) contain **{low_fp:,} of {test_fp:,} test false positives "
        f"({low_share:.1%})** and {low_normals / len(test):.1%} of test normals. Their false-positive rate "
        f"is {low_rate:.2%}, compared with {high_rate:.2%} for 100+ prior transactions. "
        f"Rows with fewer than 20 prior transactions account for {early_fp:,} false positives "
        f"({early_fp / test_fp:.1%}).\n\n"
        f"Test calendar-month false-positive rates range from {month_rates.min():.2%} "
        f"({month_rates.idxmin()}) to {month_rates.max():.2%} ({month_rates.idxmax()}). "
        f"The largest input shifts by Wasserstein distance are {top}. "
        "Calendar month and elapsed history are related in this cohort, so these comparisons alone cannot establish seasonality.\n\n"
        "The predeclared warm-up criterion requires low-history rows to account for a majority of test "
        "false positives and have a higher rate than the 100+ bucket. "
        + ("**Criterion met.** The concentration supports testing warm-up history with the frozen models."
           if warmup else "**Criterion unmet.** The false positives extend beyond low-history transactions. "
           "The normal-input distribution shifts and the rate variation across the test period provide evidence of drift, "
           "with no basis here to isolate a seasonal effect.")
    )
    report = (
        f"# Frozen-threshold shift diagnostic\n\n{summary}\n\n"
        "## False-positive rate by prior transaction count\n\n" + summarize_rates(history) + "\n\n"
        "## False-positive rate by months since first transaction\n\n"
        "Elapsed months are completed 30.437-day intervals since each customer's first transaction in the "
        "source table. Validation uses the first transaction in all of `features_train`. Full test uses "
        "the first transaction in the cold full-history table. Empty cohorts have no rate.\n\n"
        + summarize_rates(age) + "\n\n## False-positive rate by test calendar month\n\n"
        + summarize_rates(months) + "\n\n## Model input distributions\n\n"
        "The fitted preprocessor was reused without fitting. Columns include all transformed numeric inputs "
        "and category indicators. An indicator's mean is its prevalence. Wasserstein distance is measured "
        "in the actual input units seen by the models.\n\n" + format_inputs(stats) + "\n"
    )
    directory = ROOT / "reports" / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    plot_rates(directory, history, age, months, stats)
    path = directory.parent / "diagnostics.md"
    if archived and path.exists():
        _, separator, outcome = path.read_text(encoding="utf-8").partition(WARMUP_HEADING)
        report += separator + outcome
    path.write_text(report, encoding="utf-8")
    # Windows PowerShell subprocesses may default to a legacy console encoding.
    print(summary.replace("×", "x").replace("–", "-"), flush=True)
    print(f"Warm-up criterion: {'MET' if warmup else 'UNMET'}", flush=True)


def load_frozen_artifacts():
    models_path = ROOT / "models"
    config = json.loads((models_path / "config.json").read_text(encoding="utf-8"))
    preprocessor = load(models_path / "preprocessor.joblib")
    forest = load(models_path / "isolation_forest.joblib")
    autoencoder = Autoencoder(config["autoencoder"]["input_width"])
    autoencoder.load_state_dict(torch.load(models_path / "autoencoder.pt", weights_only=True, map_location="cpu"))
    torch.set_num_threads(config["autoencoder"]["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    return config, preprocessor, forest, autoencoder


def main():
    config, preprocessor, forest, autoencoder = load_frozen_artifacts()
    thresholds = config["thresholds"]
    engine = feature_engine()
    try:
        with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
            cold = connection.execute(text("SELECT to_regclass('public.features_test_full_cold')")).scalar()
            table = "features_test_full_cold" if cold else "features_test_full"
            validation = read_normals(connection, "features_train", start=config["validation_start"])
            test = read_normals(connection, table)
            test_flags = read_test_flags(connection, test, thresholds, "_cold" if cold else "")
    finally:
        engine.dispose()

    validation_inputs, test_inputs = (transform(preprocessor, rows) for rows in (validation, test))
    validation_flags = {
        "isolation_forest": -forest.score_samples(validation_inputs) >= thresholds["isolation_forest"],
        "autoencoder": reconstruction_scores(autoencoder, validation_inputs) >= thresholds["autoencoder"],
    }
    build_report(validation, test, (validation_flags, test_flags), (validation_inputs, test_inputs),
                 preprocessor.get_feature_names_out(), thresholds, archived=bool(cold))


if __name__ == "__main__":
    main()
