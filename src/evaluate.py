"""Train fixed baselines, freeze validation thresholds, and evaluate held-out data."""

from contextlib import closing
import csv
from dataclasses import dataclass
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from joblib import dump
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
    precision_recall_curve, precision_recall_fscore_support, roc_auc_score,
)
import torch

from autoencoder import SEED, reconstruction_scores, train_autoencoder
from load_to_postgres import ROOT, connect
from preprocess import (
    ID_COLUMN, LABEL_COLUMN, MODEL_INPUTS, TIME_COLUMN, chronological_split,
    feature_engine, fit_preprocessor, read_feature_table, transform,
)

MODELS = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder"}
DATASETS = {"validation": "Validation", "features_test": "Test (enriched)",
            "features_test_full": "Test (full history)"}
IF_SETTINGS = {"n_estimators": 200, "max_samples": 2048, "contamination": "auto",
               "random_state": SEED, "n_jobs": 2}
THRESHOLD_RULE = "Maximize validation F1 with score >= threshold; prefer the higher threshold on ties."
TEST_TABLES = ("features_test", "features_test_full")


@dataclass(frozen=True)
class Metrics:
    precision: float
    recall: float
    f1: float
    pr_auc: float
    roc_auc: float
    matrix: np.ndarray
    precision_at_50: float
    precision_at_100: float


def validation_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], total,
                   out=np.zeros_like(total), where=total > 0)
    return float(thresholds[len(f1) - 1 - np.argmax(f1[::-1])])


def measure(rows: pd.DataFrame, scores: np.ndarray, threshold: float) -> Metrics:
    labels = rows[LABEL_COLUMN].to_numpy()
    flagged = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, flagged, average="binary", zero_division=0
    )
    ranking = np.lexsort((rows[ID_COLUMN].to_numpy(dtype=str), -scores))
    return Metrics(
        precision, recall, f1, average_precision_score(labels, scores),
        roc_auc_score(labels, scores), confusion_matrix(labels, flagged, labels=[0, 1]),
        labels[ranking[:50]].mean(), labels[ranking[:100]].mean(),
    )


def score_models(forest, autoencoder, inputs: np.ndarray) -> dict[str, np.ndarray]:
    scores = {"isolation_forest": -forest.score_samples(inputs),
              "autoencoder": reconstruction_scores(autoencoder, inputs)}
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("A model produced non-finite anomaly scores")
    return scores


def save_models(preprocessor, forest, autoencoder, config: dict) -> None:
    destination = ROOT / "models"
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp)
        dump(preprocessor, staging / "preprocessor.joblib")
        dump(forest, staging / "isolation_forest.joblib")
        torch.save(autoencoder.state_dict(), staging / "autoencoder.pt")
        (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for file in staging.iterdir():
            file.replace(destination / file.name)


def replace_test_scores(cursor, datasets, scores, thresholds) -> int:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    expected = []
    for dataset in TEST_TABLES:
        ids = datasets[dataset][ID_COLUMN]
        for model, values in scores[dataset].items():
            flags = (values >= thresholds[model]).astype(np.int8)
            writer.writerows((dataset, tx_id, model, float(value), flag)
                             for tx_id, value, flag in zip(ids, values, flags, strict=True))
            expected.append((dataset, model, len(ids), int(flags.sum())))

    buffer.seek(0)
    cursor.execute("""CREATE TABLE IF NOT EXISTS public.anomaly_scores (
            evaluation_set TEXT NOT NULL CHECK (evaluation_set IN ('features_test', 'features_test_full')),
            transaction_id TEXT NOT NULL,
            model_name TEXT NOT NULL CHECK (model_name IN ('isolation_forest', 'autoencoder')),
            anomaly_score DOUBLE PRECISION NOT NULL,
            flagged SMALLINT NOT NULL CHECK (flagged IN (0, 1)),
            PRIMARY KEY (evaluation_set, model_name, transaction_id)
        );""")
    cursor.execute("DELETE FROM public.anomaly_scores WHERE model_name IN %s", (tuple(MODELS),))
    cursor.copy_expert("COPY public.anomaly_scores FROM STDIN WITH (FORMAT CSV)", buffer)
    cursor.execute("""SELECT evaluation_set, model_name, COUNT(*), SUM(flagged)
                      FROM public.anomaly_scores WHERE model_name IN %s
                      GROUP BY evaluation_set, model_name""", (tuple(MODELS),))
    if sorted(cursor.fetchall()) != sorted(expected):
        raise ValueError("PostgreSQL anomaly score totals differ from evaluated totals")
    return sum(group[2] for group in expected)


def persist_scores(datasets, scores, thresholds) -> None:
    with closing(connect()) as connection, connection, connection.cursor() as cursor:
        count = replace_test_scores(cursor, datasets, scores, thresholds)
    print(f"Persisted {count:,} test scores to anomaly_scores.")


def save_plots(datasets, scores, metrics, thresholds) -> None:
    directory = ROOT / "reports" / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    colors = {"isolation_forest": "#24618f", "autoencoder": "#b8462a"}

    def save(fig, name):
        fig.savefig(directory / name, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        labels = datasets[dataset][LABEL_COLUMN]
        prevalence = labels.mean()
        for model, name in MODELS.items():
            precision, recall, _ = precision_recall_curve(labels, scores[dataset][model])
            ap = metrics[dataset, model].pr_auc
            ax.step(recall[::-1], precision[::-1], where="pre", color=colors[model],
                    label=f"{name} (AP {ap:.3f})")
        ax.axhline(prevalence, color="#66717e", linestyle=":", label=f"Prevalence {prevalence:.2%}")
        ax.set(title=title, xlabel="Recall", xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Precision")
    fig.suptitle("Precision-recall curves")
    save(fig, "stage3_precision_recall_curves.png")

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    for index, (model, name) in enumerate(MODELS.items()):
        for column, (dataset, title) in enumerate(DATASETS.items()):
            ax = axes[index, column]
            ConfusionMatrixDisplay(metrics[dataset, model].matrix,
                                   display_labels=("Normal", "Fraud")).plot(
                ax=ax, colorbar=False, values_format=",d", cmap="Blues"
            )
            ax.set_title(f"{name} | {title}", fontsize=10)
    fig.suptitle("Confusion matrices at the validation-selected thresholds")
    save(fig, "stage3_confusion_matrices.png")

    full = "features_test_full"
    labels = datasets[full][LABEL_COLUMN].to_numpy()
    for model, filename, title, x_label in (
        ("autoencoder", "stage3_autoencoder_reconstruction_error.png",
         "Autoencoder reconstruction error", "log(1 + reconstruction MSE)"),
        ("isolation_forest", "stage3_isolation_forest_scores.png",
         "Isolation Forest anomaly scores", "Anomaly score (-score_samples)"),
    ):
        values, threshold = scores[full][model], thresholds[model]
        if model == "autoencoder":
            values, threshold = np.log1p(values), np.log1p(threshold)
        edges = np.linspace(values.min(), values.max(), 51)
        fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
        for label, name, color in [(0, "Normal", "#24618f"), (1, "Fraud", "#b8462a")]:
            group = values[labels == label]
            ax.hist(group, bins=edges, weights=np.full(len(group), 1 / len(group)),
                    histtype="step", linewidth=2, color=color, label=f"{name} (n={len(group):,})")
        ax.axvline(threshold, color="#414954", linestyle="--", label="Validation threshold")
        ax.set(title=f"{title} | Full test history", xlabel=x_label, ylabel="Share within class")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        save(fig, filename)


def comparison_table(datasets, metrics) -> str:
    lines = [
        "| Dataset | Rows | Fraud | Model | Precision | Recall | F1 | PR-AUC (AP) | ROC-AUC | TN / FP / FN / TP | P@50 | P@100 |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for dataset, title in DATASETS.items():
        rows = datasets[dataset]
        fraud = rows[LABEL_COLUMN].sum()
        for model, name in MODELS.items():
            result = metrics[dataset, model]
            matrix = " / ".join(f"{n:,}" for n in result.matrix.ravel())
            lines.append(
                f"| {title} | {len(rows):,} | {fraud:,} | {name} | {result.precision:.4f} | "
                f"{result.recall:.4f} | {result.f1:.4f} | {result.pr_auc:.4f} | "
                f"{result.roc_auc:.4f} | {matrix} | {result.precision_at_50:.4f} | "
                f"{result.precision_at_100:.4f} |"
            )
    return "\n".join(lines)


def write_report(datasets, metrics, thresholds) -> None:
    threshold_text = "\n".join(f"- {name} `{thresholds[model]:.17g}`" for model, name in MODELS.items())
    table = comparison_table(datasets, metrics)
    full = "features_test_full"
    forest, ae = (metrics[full, model] for model in MODELS)
    rate = datasets[full][LABEL_COLUMN].mean()
    enriched = datasets["features_test"]
    interpretation = (
        f"The {len(enriched):,}-row test set is enriched to {enriched[LABEL_COLUMN].mean():.1%} fraud, "
        "so its precision is higher than would be expected in production at lower prevalence and similar error rates. "
        f"On the full customer histories ({len(datasets[full]):,} transactions, {rate:.2%} fraud), "
        f"Isolation Forest reached {forest.precision:.2%} precision and {forest.recall:.2%} recall, "
        f"and the autoencoder reached {ae.precision:.2%} precision and {ae.recall:.2%} recall. "
        f"At their fixed thresholds, they generated {forest.matrix[0, 1]:,} and {ae.matrix[0, 1]:,} false positives, respectively. "
        f"Full-history average precision was {forest.pr_auc:.4f} and {ae.pr_auc:.4f}, respectively, "
        f"against a random-ranking baseline of {rate:.4f}. "
        "The full history retains every transaction for the 100 selected simulation customers, "
        "so the customer selection still limits how well these results generalize to a production population."
    )
    report = (f"# Anomaly detection results\n\n{table}\n\n"
              f"## Validation-selected thresholds\n\n{threshold_text}\n\n{interpretation}\n")
    (ROOT / "reports" / "results.md").write_text(report, encoding="utf-8")
    print(f"\n{table}\n\nValidation-selected thresholds\n{threshold_text}", flush=True)


def train_and_evaluate(engine) -> None:
    with engine.connect() as connection:
        training, validation = chronological_split(read_feature_table(connection, "features_train"))
    preprocessor = fit_preprocessor(training)
    training_inputs = transform(preprocessor, training)
    validation_inputs = transform(preprocessor, validation)
    normal_train = training[LABEL_COLUMN].eq(0).to_numpy()
    normal_val = validation[LABEL_COLUMN].eq(0).to_numpy()
    print(f"Chronological split | train={len(training):,} ({normal_train.sum():,} normal) "
          f"| validation={len(validation):,} ({normal_val.sum():,} normal)", flush=True)

    forest = IsolationForest(**IF_SETTINGS).fit(training_inputs)
    print("Isolation Forest fit complete.", flush=True)
    autoencoder, ae_config = train_autoencoder(training_inputs[normal_train], validation_inputs[normal_val])

    validation_scores = score_models(forest, autoencoder, validation_inputs)
    thresholds = {model: validation_threshold(validation[LABEL_COLUMN].to_numpy(), values)
                  for model, values in validation_scores.items()}
    save_models(preprocessor, forest, autoencoder, {
        "seed": SEED,
        "model_inputs": MODEL_INPUTS,
        "transformed_features": preprocessor.get_feature_names_out().tolist(),
        "train_rows": len(training),
        "validation_rows": len(validation),
        "validation_start": validation[TIME_COLUMN].iloc[0].isoformat(),
        "scaler_fit_rows": int(normal_train.sum()),
        "isolation_forest": IF_SETTINGS,
        "autoencoder": ae_config,
        "threshold_rule": THRESHOLD_RULE,
        "thresholds": thresholds,
    })
    print("Validation thresholds saved. Scoring held-out test data.", flush=True)

    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
        enriched, full = (read_feature_table(connection, dataset) for dataset in TEST_TABLES)
    subset = pd.Index(full[ID_COLUMN]).get_indexer(enriched[ID_COLUMN])
    if (subset < 0).any():
        raise ValueError("The enriched test set contains an ID absent from the full history")
    pd.testing.assert_frame_equal(full.iloc[subset].reset_index(drop=True), enriched)
    full_scores = score_models(forest, autoencoder, transform(preprocessor, full))
    datasets = dict(zip(DATASETS, (validation, enriched, full), strict=True))
    scores = {
        "validation": validation_scores,
        "features_test": {model: values[subset] for model, values in full_scores.items()},
        "features_test_full": full_scores,
    }
    metrics = {(dataset, model): measure(rows, scores[dataset][model], thresholds[model])
               for dataset, rows in datasets.items() for model in MODELS}
    persist_scores(datasets, scores, thresholds)
    save_plots(datasets, scores, metrics, thresholds)
    write_report(datasets, metrics, thresholds)


def main() -> None:
    engine = feature_engine()
    try:
        train_and_evaluate(engine)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
