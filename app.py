"""Warm-history fraud review dashboard for the local PostgreSQL project."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from psycopg2 import OperationalError
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from app.dashboard_data import FEATURE_COLUMNS, MODELS, postgres_frame, thresholds

DATASETS = {"Enriched test": "features_test", "Full-history test": "features_test_full"}
STEP_TITLES = ("Overview", "Model comparison", "Flagged transaction explorer", "Explanation quality")


@st.cache_data(show_spinner=False)
def dataset_summary():
    return postgres_frame("""
        SELECT 'Training' AS dataset, COUNT(*) AS rows, AVG(is_fraud) AS fraud_rate,
               COUNT(DISTINCT cc_num) AS customers FROM public.features_train
        UNION ALL
        SELECT 'Enriched test', COUNT(*), AVG(is_fraud), COUNT(DISTINCT cc_num) FROM public.features_test
        UNION ALL
        SELECT 'Full-history test', COUNT(*), AVG(is_fraud), COUNT(DISTINCT cc_num) FROM public.features_test_full
    """)


@st.cache_data(show_spinner=False)
def saved_scores():
    return postgres_frame("""
        WITH test_rows AS (
            SELECT transaction_id, is_fraud, 'features_test' AS evaluation_set FROM public.features_test
            UNION ALL
            SELECT transaction_id, is_fraud, 'features_test_full' FROM public.features_test_full
        )
        SELECT evaluation_set, model_name, anomaly_score, flagged, is_fraud
        FROM test_rows JOIN public.anomaly_scores USING (transaction_id, evaluation_set)
        WHERE model_name IN ('isolation_forest', 'autoencoder')
    """)


@st.cache_data(show_spinner=False)
def frozen_thresholds():
    return thresholds("postgres")


@st.cache_data(show_spinner=False)
def flagged_rows(dataset):
    table = DATASETS[dataset]
    features = ", ".join(f"f.{name}" for name in FEATURE_COLUMNS)
    return postgres_frame(f"""
        SELECT f.transaction_id, f.trans_date_trans_time AS time, f.category, f.amt,
               f.is_fraud, {features}, s.model_name, s.anomaly_score, s.flagged
        FROM public.{table} AS f JOIN public.anomaly_scores AS s USING (transaction_id)
        WHERE s.evaluation_set = '{table}' AND s.model_name = 'isolation_forest' AND s.flagged = 1
        ORDER BY s.anomaly_score DESC, f.transaction_id
    """)


@st.cache_resource(show_spinner=False)
def policy_explainer():
    from torch import set_num_threads
    from src.rag import load_explainer

    set_num_threads(2)
    return load_explainer()


def overview():
    st.header("Overview")
    summary = dataset_summary().set_index("dataset").loc[["Training", *DATASETS]].reset_index()
    summary = summary.rename(columns={"dataset": "Dataset", "rows": "Rows",
        "fraud_rate": "Fraud rate", "customers": "Customers"})
    summary["Fraud rate"] = summary["Fraud rate"].map(lambda value: f"{value:.2%}")
    summary["Engineered features"] = len(FEATURE_COLUMNS)
    st.dataframe(summary, hide_index=True, width="stretch")
    st.write("PostgreSQL builds time-ordered features from each customer's transaction history. "
             "Isolation Forest and a PyTorch autoencoder assign anomaly scores. For flagged transactions, "
             "the RAG layer retrieves illustrative rules and checks their conditions against the recorded features.")


def model_comparison():
    st.header("Model comparison")
    scores = saved_scores()
    frozen = frozen_thresholds()
    comparison = []
    groups = {}
    for dataset, table in DATASETS.items():
        for model, name in MODELS.items():
            group = scores.loc[scores["evaluation_set"].eq(table) & scores["model_name"].eq(model)]
            truth, flags, ranking = group["is_fraud"], group["flagged"], group["anomaly_score"]
            comparison.append({"Dataset": dataset, "Model": name, "Precision": precision_score(truth, flags),
                               "Recall": recall_score(truth, flags), "F1": f1_score(truth, flags),
                               "ROC-AUC": roc_auc_score(truth, ranking), "Frozen threshold": frozen[model]})
            if dataset == "Enriched test":
                groups[name] = (truth, ranking)
    st.dataframe(pd.DataFrame(comparison), hide_index=True, width="stretch", column_config={
        name: st.column_config.NumberColumn(format="%.3f") for name in ("Precision", "Recall", "F1", "ROC-AUC")
    })
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, (truth, ranking) in groups.items():
        fpr, tpr, _ = roc_curve(truth, ranking)
        precision, recall, _ = precision_recall_curve(truth, ranking)
        roc_ax.plot(fpr, tpr, label=f"{name} ({roc_auc_score(truth, ranking):.3f})")
        pr_ax.step(recall[::-1], precision[::-1], where="pre",
                   label=f"{name} (AP {average_precision_score(truth, ranking):.3f})")
    roc_ax.plot([0, 1], [0, 1], color="gray", linestyle=":")
    pr_ax.axhline(groups["Isolation Forest"][0].mean(), color="gray", linestyle=":")
    roc_ax.set(title="ROC · warm enriched test", xlabel="False-positive rate", ylabel="Recall")
    pr_ax.set(title="Precision–recall · warm enriched test", xlabel="Recall", ylabel="Precision")
    for axis in (roc_ax, pr_ax):
        axis.set(xlim=(0, 1), ylim=(0, 1.03))
        axis.legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)
    forest, autoencoder = comparison[:2]
    st.write(f"The autoencoder underperformed the Isolation Forest baseline on the enriched test. "
             f"Its F1 was {autoencoder['F1']:.2f} versus {forest['F1']:.2f} for Isolation Forest, and recall was "
             f"{autoencoder['Recall']:.1%} versus {forest['Recall']:.1%}. The enriched set has a higher fraud rate "
             "than the full histories, which affects precision and average precision.")


def show_rules(transaction):
    from src.rag import transaction_query

    with st.spinner("Checking policy rules…"):
        explainer = policy_explainer()
        hits = explainer.index.retrieve_with_similarity(transaction_query(transaction))
        explanation = explainer.explain(transaction, tuple(rule for rule, _ in hits))
    st.markdown(explanation.header)
    rules = pd.DataFrame([{"Rule": rule.rule_id, "Policy": rule.title, "Cosine similarity": similarity,
                          "Status": "Satisfied" if check.satisfied else "Retrieved but not satisfied"}
                         for (rule, similarity), check in zip(hits, explanation.checks, strict=True)])
    st.dataframe(rules, hide_index=True, width="stretch", column_config={
        "Cosine similarity": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Similarity ranks policy candidates. The status comes from checking the rule’s conditions.")
    st.markdown("\n".join(explanation.reasons) or "No retrieved rule matched all its conditions.")
    if explanation.unmet:
        st.markdown("\n".join(explanation.unmet))


def transaction_explorer():
    st.header("Flagged transaction explorer")
    dataset = st.selectbox("Test dataset", tuple(DATASETS))
    rows = flagged_rows(dataset)
    if rows.empty:
        st.info("There are no Isolation Forest flags in this dataset.")
        return
    amounts = rows["amt"].astype(float)
    col1, col2 = st.columns(2)
    low, high = float(amounts.min()), float(amounts.max())
    amount_range = col1.slider("Amount range", low, high, (low, high)) if low < high else (low, high)
    hours = col2.slider("Hour of day", 0, 23, (0, 23))
    categories = col1.multiselect("Category", sorted(rows["category"].dropna().unique()), placeholder="All categories")
    label = col2.selectbox("True label", ("All labels", "Fraud", "Normal"))
    match = amounts.between(*amount_range) & rows["hour_of_day"].between(*hours)
    if categories:
        match &= rows["category"].isin(categories)
    if label != "All labels":
        match &= rows["is_fraud"].eq(int(label == "Fraud"))
    filtered = rows.loc[match].reset_index(drop=True)
    if filtered.empty:
        st.info("No flagged transactions match these filters.")
        return

    display = filtered[["transaction_id", "time", "category", "amt", "hour_of_day", "is_fraud", "anomaly_score"]].copy()
    display["amt"] = display["amt"].astype(float)
    display["is_fraud"] = display["is_fraud"].map({0: "Normal", 1: "Fraud"})
    st.caption(f"{len(filtered):,} Isolation Forest flags · highest anomaly score first")
    event = st.dataframe(display, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row", key=f"flags_{dataset}")
    if event.selection.rows and event.selection.rows[0] < len(filtered):
        selected = filtered.iloc[event.selection.rows[0]]
    else:
        tx_id = st.selectbox("Transaction to inspect", filtered["transaction_id"].tolist(), index=None,
                             placeholder="Choose a transaction or select a row above")
        if tx_id is None:
            return
        selected = filtered.loc[filtered["transaction_id"].eq(tx_id)].iloc[0]
    st.subheader("Transaction features")
    features = ("amt", "category", "hour_of_day", "txn_count_prior", "amt_zscore", "amt_ratio_to_avg",
                "txn_count_last_1h", "txn_count_last_24h", "seconds_since_prev_txn", "distance_km")
    st.dataframe(pd.DataFrame({"Feature": features, "Value": [str(selected[name]) for name in features]}),
                 hide_index=True, width="stretch")
    st.subheader("Policy explanation")
    try:
        show_rules(selected.to_dict())
    except (FileNotFoundError, RuntimeError, ValueError, OSError):
        st.error("The saved policy index or its local MiniLM cache could not be loaded. Check models/rag_index.")


def explanation_quality():
    st.header("Explanation quality")
    st.write("In the Stage 4 top-three evaluation, 80 of 114 correctly flagged fraud transactions (70.2%) "
             "had at least one satisfied rule. Of the 342 retrieved rules for those transactions, "
             "141 had unmet conditions (41.2% retrieval noise).")
    st.write("The explorer uses the later six-candidate retrieval. It displays each candidate's status and "
             "includes up to three satisfied rules in the written explanation.")
    st.write("The rules are self-written illustrations for this project. A satisfied rule describes a pattern "
             "in the transaction that an analyst can review. It does not establish fraud or explain the model’s decision.")


def main():
    st.set_page_config(page_title="Financial Transaction Anomaly Detection", layout="wide")
    st.title("Financial Transaction Anomaly Detection")
    section = st.sidebar.radio("Section", STEP_TITLES)
    render = dict(zip(STEP_TITLES, (overview, model_comparison, transaction_explorer, explanation_quality)))
    try:
        render[section]()
    except (OperationalError, SystemExit):
        st.error("Cannot connect to PostgreSQL database fraud_db. Start PostgreSQL and check the DB settings in .env.")


if __name__ == "__main__":
    main()
