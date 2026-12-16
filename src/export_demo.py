"""Export anonymized active test data and precomputed frozen-flag explanations."""

import gzip
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

from psycopg2 import sql
from psycopg2.extras import RealDictCursor
from contextlib import closing
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.dashboard_data import DEMO, ROOT, explanation_payload, thresholds, timelines, transactions
from src.rag import POLICY_DIR, SCORE_PROJECTION, connect, load_explainer


def flagged_transactions():
    with closing(connect()) as connection, connection.cursor(cursor_factory=RealDictCursor) as cursor:
        connection.set_session(readonly=True)
        cursor.execute(sql.SQL("""SELECT {} FROM public.features_test_full AS f
            JOIN public.anomaly_scores AS s USING (transaction_id)
            WHERE s.evaluation_set = 'features_test_full' AND s.flagged = 1
              AND s.model_name IN ('isolation_forest', 'autoencoder')
            ORDER BY f.transaction_id, s.model_name""").format(SCORE_PROJECTION))
        return cursor.fetchall()


def main():
    torch.set_num_threads(2)
    rows = transactions("postgres")
    timeline = timelines("postgres")
    frozen = thresholds("postgres")
    flagged = flagged_transactions()
    expected = {(model, tx) for model, threshold in frozen.items()
                for tx in rows.loc[rows[model].ge(threshold), "transaction_id"]}
    if set((row["model_name"], row["transaction_id"]) for row in flagged) != expected:
        raise ValueError("Snapshot frozen flags differ from the active PostgreSQL flags")
    print(f"Precomputing {len(flagged):,} explanations", flush=True)
    payload = {model: {} for model in frozen}
    for row, item in zip(flagged, load_explainer().explain_many(flagged), strict=True):
        payload[row["model_name"]][row["transaction_id"]] = explanation_payload(item)

    DEMO.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DEMO) as temporary:
        stage = Path(temporary)
        rows.to_csv(stage / "transactions.csv.gz", index=False, compression="gzip")
        timeline.to_csv(stage / "timelines.csv.gz", index=False, compression="gzip")
        with gzip.open(stage / "explanations.json.gz", "wt", encoding="utf-8") as target:
            json.dump(payload, target, ensure_ascii=False, separators=(",", ":"))
        (stage / "thresholds.json").write_text(json.dumps({"thresholds": frozen}, indent=2), encoding="utf-8")
        copyfile(ROOT / "reports" / "results.md", stage / "model_results.md")
        policies = DEMO / "policies"
        policies.mkdir(exist_ok=True)
        for path in POLICY_DIR.glob("*.md"):
            copyfile(path, policies / path.name)
        for path in stage.iterdir():
            path.replace(DEMO / path.name)

    size = sum(path.stat().st_size for path in DEMO.rglob("*") if path.is_file())
    print(f"Snapshot | {len(rows):,} full test rows | {rows['enriched'].sum():,} enriched rows | "
          f"{len(timeline):,} timeline rows | {len(flagged):,} explanations | {size:,} bytes", flush=True)


if __name__ == "__main__":
    main()
