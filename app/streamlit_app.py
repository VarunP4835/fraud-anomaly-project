"""Interactive review of simulated transaction anomaly flags."""

import os
from pathlib import Path
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.dashboard_data import (
    DEMO, FEATURE_COLUMNS, MODELS, ROOT, explanation_payload, snapshot_explanations,
    thresholds, timelines, transactions,
)

COLOR = "#16786f"
FLAG_COLOR = "#bf522d"


@st.cache_data(show_spinner=False)
def transaction_data(backend):
    return transactions(backend)


@st.cache_data(show_spinner=False)
def timeline_data(backend):
    return timelines(backend)


@st.cache_data(show_spinner=False)
def demo_explanations():
    return snapshot_explanations()


@st.cache_data(show_spinner=False)
def postgres_explanation(transaction_id, model):
    from src.rag import explain_transaction

    return explanation_payload(explain_transaction(transaction_id, model))


def filters(frame, saved_thresholds):
    model_keys = {label: key for key, label in MODELS.items()}
    model = model_keys[st.sidebar.selectbox("Model", tuple(model_keys), key="review_model")]
    dataset = st.sidebar.selectbox("Dataset", ("Enriched test set", "Full-history test set"),
                                   key="review_dataset")
    rows = frame.loc[frame["enriched"]] if dataset == "Enriched test set" else frame
    threshold = saved_thresholds[model]
    st.sidebar.caption(f"Frozen validation threshold {threshold:.12g}")
    if st.sidebar.checkbox("Explore a different threshold", value=False):
        low = float(min(rows[model].min(), threshold))
        high = float(max(rows[model].max(), threshold))
        threshold = st.sidebar.slider("Exploratory threshold", low, high, float(threshold),
                                      step=(high - low) / 2000, format="%.8f", key=f"threshold_{model}")
    categories = st.sidebar.multiselect("Category", sorted(rows["category"].dropna().unique()),
                                        placeholder="All categories")
    dates = st.sidebar.date_input("Date range", value=(rows["time"].min().date(), rows["time"].max().date()),
                                  min_value=rows["time"].min().date(), max_value=rows["time"].max().date())
    hours = st.sidebar.slider("Hour of day", 0, 23, (0, 23))
    labels = st.sidebar.toggle("Reveal true labels", value=False)
    mask = rows["hour_of_day"].between(*hours)
    if categories:
        mask &= rows["category"].isin(categories)
    if len(dates) == 2:
        mask &= rows["time"].ge(pd.Timestamp(dates[0])) & rows["time"].lt(pd.Timestamp(dates[1]) + pd.Timedelta(days=1))
    current = rows.loc[mask].assign(score=rows.loc[mask, model])
    current["flagged"] = current["score"].ge(threshold)
    return model, threshold, labels, rows, current


def kpis(rows, labels):
    count, flagged = len(rows), int(rows["flagged"].sum())
    columns = st.columns(5 if labels else 3)
    columns[0].metric("Transactions in view", f"{count:,}", border=True)
    columns[1].metric("Flagged transactions", f"{flagged:,}", border=True)
    columns[2].metric("Flag rate", f"{flagged / count:.2%}" if count else "—", border=True)
    if labels:
        positives = int(rows["is_fraud"].sum())
        tp = int(rows.loc[rows["flagged"], "is_fraud"].sum())
        columns[3].metric("Precision", f"{tp / flagged:.2%}" if flagged else "—", border=True)
        columns[4].metric("Recall", f"{tp / positives:.2%}" if positives else "—", border=True)


def overview(rows, labels):
    if rows.empty:
        st.info("No transactions match these filters.")
        return
    left, right = st.columns(2)
    categories = rows.groupby("category", as_index=False)["flagged"].sum()
    left.altair_chart(alt.Chart(categories, title="Flagged by category").mark_bar(color=COLOR).encode(
        x=alt.X("flagged:Q", title="Flagged transactions"), y=alt.Y("category:N", sort="-x", title=None),
        tooltip=["category:N", "flagged:Q"]), width="stretch")
    hours = rows.groupby("hour_of_day", as_index=False)["flagged"].sum()
    right.altair_chart(alt.Chart(hours, title="Flagged by hour").mark_bar(color=COLOR).encode(
        x=alt.X("hour_of_day:O", title="Hour of day"), y=alt.Y("flagged:Q", title="Flagged transactions"),
        tooltip=["hour_of_day:O", "flagged:Q"]), width="stretch")

    groups = [("All transactions", rows)]
    if labels:
        groups = [(name, rows.loc[rows["is_fraud"].eq(flag)]) for name, flag in (("Normal", 0), ("Fraud", 1))]
    edges = np.histogram_bin_edges(rows["score"], bins=35)
    histogram = pd.concat([pd.DataFrame({"start": edges[:-1], "end": edges[1:], "group": name,
                                         "count": np.histogram(subset["score"], bins=edges)[0]})
                           for name, subset in groups], ignore_index=True)
    histogram["share"] = histogram["count"] / histogram.groupby("group")["count"].transform("sum").replace(0, np.nan)
    color = (alt.Color("group:N", title="True label", scale=alt.Scale(domain=["Normal", "Fraud"],
             range=[COLOR, FLAG_COLOR])) if labels else alt.value(COLOR))
    st.altair_chart(alt.Chart(histogram, title="Anomaly score distribution").mark_bar(opacity=.6).encode(
        x=alt.X("start:Q", title="Anomaly score", scale=alt.Scale(zero=False)), x2="end:Q",
        y=alt.Y("share:Q", title="Share within group", stack=None, axis=alt.Axis(format="%")),
        color=color, tooltip=["group:N", "count:Q", alt.Tooltip("share:Q", format=".1%")]), width="stretch")


def show_explanation(backend, selected, model):
    transaction_id = selected["transaction_id"]
    if backend == "snapshot":
        explanation = demo_explanations().get(model, {}).get(transaction_id)
        if explanation is None:
            st.caption("The snapshot includes explanations for transactions flagged at the frozen threshold.")
            return
    else:
        if st.button("Load policy explanation", key=f"explain_{model}_{transaction_id}"):
            st.session_state["explain_selection"] = (model, transaction_id)
        if st.session_state.get("explain_selection") != (model, transaction_id):
            return
        try:
            with st.spinner("Checking retrieved rules…"):
                explanation = postgres_explanation(transaction_id, model)
        except (Exception, SystemExit):
            st.error("Unable to load the policy explanation. Check the local policy index and database connection.")
            return
    st.markdown(explanation["header"])
    if explanation["reasons"]:
        st.markdown("\n".join(explanation["reasons"]))
    else:
        st.write("The retrieved rules did not yield a satisfied trigger.")
    if explanation["unmet"]:
        with st.expander("Retrieved but not applicable"):
            st.markdown("\n".join(explanation["unmet"]))


def feature_comparison(selected, earlier_test):
    def display(value):
        if pd.isna(value):
            return "—"
        return f"{float(value):.6g}" if isinstance(value, (float, np.floating)) else str(value)

    rows = [("amount", selected["amount"], selected["amt_avg_prior"] if selected["has_history"] else np.nan)]
    categories = earlier_test["category"].mode()
    rows.append(("category", selected["category"], categories.iloc[0] if len(categories) else np.nan))
    for name in FEATURE_COLUMNS:
        series = earlier_test[name].dropna()
        typical = np.nan
        if len(series):
            typical = f"{series.mean():.1%} true" if pd.api.types.is_bool_dtype(series) else series.median()
        rows.append((name, selected[name], typical))
    return pd.DataFrame([(name, display(value), display(typical)) for name, value, typical in rows],
                        columns=["Feature", "Transaction", "Customer typical"])


def transaction_detail(backend, rows, dataset_rows, all_rows, model, threshold, labels):
    if rows.empty:
        st.info("Select a view with transactions to inspect details.")
        return
    ordered = rows.sort_values(["flagged", "score", "transaction_id"], ascending=[False, False, True])
    tx_id = st.selectbox("Transaction", ordered["transaction_id"].tolist())
    selected = ordered.loc[ordered["transaction_id"].eq(tx_id)].iloc[0]
    state = "Flagged" if selected["flagged"] else "Unflagged"
    st.write(f"{selected['time']:%Y-%m-%d %H:%M:%S} · Customer {selected['customer']:03d} · {state} in this view")
    if labels:
        st.write("True label · Fraud" if selected["is_fraud"] else "True label · Normal")
    earlier_test = all_rows.loc[all_rows["customer"].eq(selected["customer"]) & all_rows["time"].lt(selected["time"])]
    st.subheader("Transaction features")
    st.caption("Typical values use earlier test-history medians, category mode, and flag frequencies. Typical amount uses the full prior-history mean.")
    st.dataframe(feature_comparison(selected, earlier_test), hide_index=True, width="stretch")
    st.subheader("Policy explanation")
    show_explanation(backend, selected, model)

    try:
        history = timeline_data(backend)
    except (Exception, SystemExit):
        st.error("Unable to load this customer’s timeline. Check the selected data backend.")
        return
    history = history.loc[history["customer"].eq(selected["customer"])].sort_values("time")
    flagged = dataset_rows.loc[dataset_rows[model].ge(threshold), "transaction_id"]
    history = history.assign(status=np.select([history["transaction_id"].eq(tx_id), history["transaction_id"].isin(flagged)],
                                              ["Selected", "Flagged"], default="Other"))
    alt.data_transformers.disable_max_rows()
    st.altair_chart(alt.Chart(history, title="Customer amount timeline").mark_circle(opacity=.7).encode(
        x=alt.X("time:T", title="Transaction time"), y=alt.Y("amount:Q", title="Amount"),
        color=alt.Color("status:N", title=None, scale=alt.Scale(domain=["Other", "Flagged", "Selected"],
                                                               range=["#8a9dad", FLAG_COLOR, COLOR])),
        size=alt.Size("status:N", legend=None, scale=alt.Scale(domain=["Other", "Flagged", "Selected"], range=[12, 44, 95])),
        tooltip=["time:T", "amount:Q", "period:N", "status:N"]), width="stretch")


def model_results(backend):
    path = DEMO / "model_results.md" if backend == "snapshot" else ROOT / "reports" / "results.md"
    if not path.exists():
        path = ROOT / "reports" / "results.md"
    policy = path.read_text(encoding="utf-8")
    before, _, comparison = policy.partition("## Warm-up history comparison")
    st.subheader("Cold vs warm test history")
    st.markdown(comparison.strip())
    summary = next((line for line in before.splitlines() if line.startswith("The 2,048-row")), "")
    st.markdown(summary)
    st.caption("Warm-up was chosen after diagnosing test behavior. Both models and validation thresholds were already frozen.")


def main():
    st.set_page_config(page_title="Transaction Anomaly Review", layout="wide")
    st.title("Transaction Anomaly Review")
    st.caption("Explore saved anomaly scores and review policy cues for simulated transactions.")
    backend = os.environ.get("DATA_BACKEND", "postgres").strip().lower()
    if backend not in {"postgres", "snapshot"}:
        st.error("Set DATA_BACKEND to postgres or snapshot.")
        return
    try:
        with st.spinner("Loading transactions…"):
            frame = transaction_data(backend)
            saved_thresholds = thresholds(backend)
    except (Exception, SystemExit):
        st.error("Unable to load the selected data backend. Check the database configuration or demo snapshot.")
        return
    st.sidebar.header("Review filters")
    st.sidebar.caption("Local PostgreSQL" if backend == "postgres" else "Portable snapshot")
    model, threshold, labels, dataset_rows, rows = filters(frame, saved_thresholds)
    kpis(rows, labels)
    tabs = st.tabs(["Overview", "Flagged transactions", "Transaction detail", "Model results", "About"])
    with tabs[0]:
        overview(rows, labels)
    with tabs[1]:
        columns = ["transaction_id", "time", "category", "amount", "score", "flagged"]
        if labels:
            columns.append("is_fraud")
        ranked = rows.loc[rows["flagged"], columns].sort_values(["score", "transaction_id"], ascending=[False, True])
        st.dataframe(ranked, hide_index=True, width="stretch")
    with tabs[2]:
        transaction_detail(backend, rows, dataset_rows, frame, model, threshold, labels)
    with tabs[3]:
        model_results(backend)
    with tabs[4]:
        st.subheader("About this project")
        st.write("Rank simulated payments for analyst review using transaction history, then show which retrieved policy rules apply.")
        st.markdown("""- The test cohort has 256 fraud cases across 100 simulated customers, so small metric differences carry limited weight.
- The 12.5% enriched sample changes precision relative to the full history at about 0.46% fraud.
- The autoencoder's recall is low at its frozen threshold. Three customers lacked warm-up history.
- Policy rules are illustrative. A match describes a transaction and gives a review cue. Model attributions require a separate analysis.
- Exploratory thresholds only affect this view. Snapshot explanations cover the original frozen flags.""")


if __name__ == "__main__":
    main()
