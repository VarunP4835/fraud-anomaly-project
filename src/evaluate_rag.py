"""Measure grounding for active Isolation Forest flags in the enriched test set."""

from contextlib import closing

from psycopg2 import sql
from psycopg2.extras import RealDictCursor
import torch

if __package__:
    from .rag import MAX_REASONS, ROOT, SCORE_PROJECTION, TOP_K, connect, load_explainer
else:
    from rag import MAX_REASONS, ROOT, SCORE_PROJECTION, TOP_K, connect, load_explainer


def load_flagged_rows():
    with closing(connect()) as connection, connection.cursor(cursor_factory=RealDictCursor) as cursor:
        cursor.execute(sql.SQL("""SELECT {}, f.is_fraud FROM public.features_test AS f
            JOIN public.anomaly_scores AS s USING (transaction_id)
            WHERE s.evaluation_set = 'features_test' AND s.model_name = 'isolation_forest'
              AND s.flagged = 1
            ORDER BY f.trans_date_trans_time, f.transaction_id
        """).format(SCORE_PROJECTION))
        return cursor.fetchall()


def report_row(label, explanations, k):
    counts = [sum(check.satisfied for check in item.checks[:k]) for item in explanations]
    n = len(counts)
    covered = sum(count > 0 for count in counts)
    retrieved = sum(len(item.checks[:k]) for item in explanations)
    if not n or retrieved != n * k:
        raise ValueError(f"Evaluation group {label} must have rows and exactly {k} rules per row")
    matched = sum(counts)
    noisy = retrieved - matched
    mean_displayed = sum(min(count, MAX_REASONS) for count in counts) / n
    return (f"| Top {k} | {label} | {n} | {covered}/{n} ({covered/n:.2%}) | {matched/n:.3f} | "
            f"{mean_displayed:.3f} | "
            f"{noisy}/{retrieved} ({noisy/retrieved:.2%}) |")


def main():
    torch.set_num_threads(2)
    explainer = load_explainer()
    groups = {1: [], 0: []}
    for row in load_flagged_rows():
        groups[row["is_fraud"]].append(explainer.explain(row))

    sections = [
        "# RAG grounding evaluation",
        "Active Isolation Forest flags on the warmed, enriched test set. The first three candidates from "
        "the same similarity ranking reproduce the baseline. The expanded retrieval checks six candidates "
        "and displays up to three satisfied reasons.",
        "\n".join([
            "| Retrieval | Flagged group | Transactions | At least one satisfied rule | Mean satisfied retrieved | Mean displayed reasons | Retrieval noise |",
            "|---|---|---:|---:|---:|---:|---:|",
            *(report_row(label, groups[truth], k) for k in (3, TOP_K)
              for label, truth in (("True fraud", 1), ("False positives", 0))),
        ]),
        "Coverage measures how often the retriever finds at least one applicable project rule. The noise rate "
        "counts failed trigger checks among all retrieved rules, including cases with a useful match. "
        "A false positive can satisfy a rule because these are review cues. The counts check grounding in "
        "policy and transaction data. They do not identify the true cause of the model flag or establish fraud.",
        "## Examples",
        "The examples are the first three true frauds and first two false positives by transaction time, "
        "with ties ordered by transaction ID.",
    ]
    for label, title, count in ((1, "True fraud", 3), (0, "False positive", 2)):
        if len(groups[label]) < count:
            raise ValueError(f"Expected {count} examples in {title}")
        for index, explanation in enumerate(groups[label][:count], start=1):
            sections.append(f"### {title} {index}\n\n{explanation.text}")

    report = "\n\n".join(sections) + "\n"
    destination = ROOT / "reports" / "rag_eval.md"
    destination.write_text(report, encoding="utf-8")
    print(report, end="", flush=True)


if __name__ == "__main__":
    main()
