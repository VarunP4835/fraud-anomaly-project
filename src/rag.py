"""Retrieve project policy rules and explain saved anomaly flags with verified facts."""

import argparse
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
import json
import operator
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from psycopg2 import sql
from psycopg2.extras import RealDictCursor

if __package__:
    from .load_to_postgres import ROOT, connect
else:
    from load_to_postgres import ROOT, connect

POLICY_DIR = ROOT / "rag" / "policies"
INDEX_DIR = ROOT / "models" / "rag_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIMENSION = 384
TOP_K = 6
MAX_REASONS = 3
MODEL_NAMES = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder"}
FEATURES = {
    "amt": ("payment amount", float),
    "amt_zscore": ("amount z-score versus customer history", float),
    "amt_ratio_to_avg": ("amount multiple of the customer's prior average", float),
    "txn_count_prior": ("prior transaction count", int),
    "txn_count_last_1h": ("prior transaction count in one hour", int),
    "txn_count_last_24h": ("prior transaction count in 24 hours", int),
    "seconds_since_prev_txn": ("seconds since previous transaction", float),
    "distance_km": ("customer-to-merchant distance in kilometers", float),
    "is_night": ("night-time payment", bool),
    "is_new_category": ("first-seen category", bool),
    "is_new_merchant": ("first-seen merchant", bool),
    "category_share_prior": ("share of prior transactions in the category", float),
    "has_history": ("customer has earlier transactions", bool),
    "category": ("transaction category", str),
}
OPERATORS = {"==": operator.eq, ">=": operator.ge, "<=": operator.le, "in": lambda a, b: a in b}
COMPARISONS = {"==": "equals", ">=": "at least", "<=": "at most", "in": "one of"}
RULE_MARKDOWN = re.compile(
    r"# (R-\d{2}) \| ([^\n]+)\n+## Pattern\n+(.+?)\n+## Trigger\n+(.+?)\n+## Analyst action\n+(.+)",
    re.DOTALL,
)
SCORE_PROJECTION = sql.SQL("f.transaction_id, s.model_name, s.anomaly_score, s.flagged, {}").format(
    sql.SQL(", ").join(sql.Identifier("f", name) for name in FEATURES)
)


def display_value(value):
    if value is None:
        return "unavailable"
    if isinstance(value, Decimal):
        return format(value, "f")
    return json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value


@dataclass(frozen=True)
class Condition:
    feature: str
    op: str
    value: object

    def matches(self, transaction) -> bool:
        actual = transaction[self.feature]
        return actual is not None and OPERATORS[self.op](actual, self.value)

    def evidence(self, transaction) -> str:
        return (f"`{self.feature}={display_value(transaction[self.feature])}` "
                f"(requires `{self.op} {display_value(self.value)}`)")

    @classmethod
    def parse(cls, line: str):
        match = re.fullmatch(r"- `([a-z0-9_]+) (==|>=|<=|in) (.+)`", line.strip())
        if match is None:
            raise ValueError(f"Invalid trigger comparison: {line}")
        feature, op, literal = match.groups()
        value = json.loads(literal)
        expected = FEATURES[feature][1]
        valid = (
            expected is str and op == "in" and isinstance(value, list) and bool(value)
            and all(type(item) is str for item in value)
            or expected in (str, bool) and op == "==" and type(value) is expected
            or expected in (int, float) and op != "in" and type(value) in (int, float)
        )
        if not valid:
            raise ValueError(f"Invalid value or operator for {feature}: {line}")
        return cls(feature, op, value)


@dataclass(frozen=True)
class PolicyRule:
    rule_id: str
    title: str
    pattern: str
    conditions: tuple[Condition, ...]
    action: str
    digest: str

    @classmethod
    def read(cls, path: Path):
        source = path.read_bytes()
        match = RULE_MARKDOWN.fullmatch(source.decode("utf-8").replace("\r\n", "\n").strip())
        if match is None or match[1] != path.stem:
            raise ValueError(f"Invalid policy format or mismatched rule ID in {path}")
        rule_id, title, pattern, trigger, action = match.groups()
        conditions = tuple(Condition.parse(line) for line in trigger.splitlines() if line.strip())
        if not conditions:
            raise ValueError(f"No trigger conditions in {path}")
        return cls(rule_id, title, pattern, conditions, action, sha256(source).hexdigest())

    def document(self) -> Document:
        trigger = ". ".join(f"{FEATURES[c.feature][0]} {COMPARISONS[c.op]} {display_value(c.value)}"
                            for c in self.conditions)
        return Document(page_content=f"{self.title}. {self.pattern} Trigger: {trigger}.",
                        metadata={"rule_id": self.rule_id})


def read_policies():
    rules = [PolicyRule.read(path) for path in sorted(POLICY_DIR.glob("R-*.md"))]
    if len(rules) < TOP_K:
        raise ValueError(f"At least {TOP_K} policies are required in {POLICY_DIR}")
    return {rule.rule_id: rule for rule in rules}


def make_embeddings(*, offline: bool):
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        cache_folder=str(INDEX_DIR / "embedding_cache"),
        model_kwargs={"device": "cpu", "revision": EMBEDDING_REVISION, "trust_remote_code": False,
                      "local_files_only": offline, "model_kwargs": {"use_safetensors": True}},
        encode_kwargs={"normalize_embeddings": True},
    )


def policy_manifest(rules):
    return {
        "version": 1,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_revision": EMBEDDING_REVISION,
        "vector_ids": list(rules),
        "policy_sha256": {rule_id: rule.digest for rule_id, rule in rules.items()},
    }


def build_index() -> None:
    rules = read_policies()
    store = FAISS.from_documents([rule.document() for rule in rules.values()], make_embeddings(offline=False),
                                 ids=list(rules))
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=INDEX_DIR) as temporary:
        stage = Path(temporary)
        index_path = stage / "index.faiss"
        faiss.write_index(store.index, str(index_path))
        manifest = policy_manifest(rules)
        if list(store.index_to_docstore_id.values()) != manifest["vector_ids"]:
            raise ValueError("FAISS vector order differs from the policy manifest")
        manifest["index_sha256"] = sha256(index_path.read_bytes()).hexdigest()
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        index_path.replace(INDEX_DIR / index_path.name)
        (stage / "manifest.json").replace(INDEX_DIR / "manifest.json")
    print(f"Indexed {len(rules)} policies in {INDEX_DIR}", flush=True)


class PolicyIndex:
    def __init__(self, store, rules):
        self.store = store
        self.rules = rules

    def retrieve(self, query: str) -> tuple[PolicyRule, ...]:
        documents = self.store.similarity_search(query, k=TOP_K)
        return tuple(self.rules[document.metadata["rule_id"]] for document in documents)

    def retrieve_with_similarity(self, query: str) -> tuple[tuple[PolicyRule, float], ...]:
        hits = self.store.similarity_search_with_score(query, k=TOP_K)
        # FAISS returns squared L2 distance. Both MiniLM vectors are normalized.
        return tuple((self.rules[document.metadata["rule_id"]], 1.0 - float(distance) / 2.0)
                     for document, distance in hits)

    def retrieve_many(self, queries):
        for vector in self.store.embeddings.embed_documents(queries):
            documents = self.store.similarity_search_by_vector(vector, k=TOP_K)
            yield tuple(self.rules[document.metadata["rule_id"]] for document in documents)


def load_index() -> PolicyIndex:
    rules = read_policies()
    manifest = json.loads((INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))
    index_bytes = (INDEX_DIR / "index.faiss").read_bytes()
    digest = manifest.pop("index_sha256")
    if manifest != policy_manifest(rules) or digest != sha256(index_bytes).hexdigest():
        raise ValueError("Policy index is stale or damaged. Run src/rag.py build-index again.")
    # The docstore is reconstructed from checked Markdown and JSON, without loading a pickle.
    index = faiss.read_index(str(INDEX_DIR / "index.faiss"))
    if index.ntotal != len(rules) or index.d != EMBEDDING_DIMENSION:
        raise ValueError("Unexpected FAISS index shape. Rebuild the policy index.")
    store = FAISS(make_embeddings(offline=True), index,
                  InMemoryDocstore({key: rule.document() for key, rule in rules.items()}),
                  dict(enumerate(manifest["vector_ids"])))
    return PolicyIndex(store, rules)


def transaction_query(transaction) -> str:
    lines = []
    for feature, (label, kind) in FEATURES.items():
        value = transaction[feature]
        label = label[0].upper() + label[1:]
        readable = display_value(value)
        if kind is str and value is not None:
            readable = value.replace("_", " ") + f" ({value})"
        lines.append(f"{label}: {readable}.")
    return " ".join(lines)


@dataclass(frozen=True)
class RuleCheck:
    rule: PolicyRule
    unmet: tuple[Condition, ...]

    @property
    def satisfied(self) -> bool:
        return not self.unmet


@dataclass(frozen=True)
class Explanation:
    header: str
    reasons: tuple[str, ...]
    unmet: tuple[str, ...]
    checks: tuple[RuleCheck, ...]

    @property
    def text(self) -> str:
        lines = [self.header, "", "**Satisfied retrieved rules**", "",
                 *(self.reasons or ("No retrieved rule matched all its conditions.",))]
        if self.unmet:
            lines.extend(["", "**Retrieved but not applicable**", "", *self.unmet])
        return "\n".join(lines)


class Explainer:
    def __init__(self, index: PolicyIndex, thresholds):
        self.index = index
        self.thresholds = thresholds

    def explain_many(self, transactions):
        candidates = self.index.retrieve_many([transaction_query(row) for row in transactions])
        return [self.explain(row, rules) for row, rules in zip(transactions, candidates, strict=True)]

    def explain(self, transaction, rules=None) -> Explanation:
        model = transaction["model_name"]
        threshold = self.thresholds[model]
        score = transaction["anomaly_score"]
        if bool(transaction["flagged"]) != (score >= threshold):
            raise ValueError("The saved flag disagrees with the frozen threshold")
        comparison = "exceeded" if score > threshold else "equaled" if score == threshold else "was below"
        status = "flagged" if transaction["flagged"] else "unflagged"
        if rules is None:
            rules = self.index.retrieve(transaction_query(transaction))
        checks = tuple(RuleCheck(rule, tuple(c for c in rule.conditions if not c.matches(transaction)))
                       for rule in rules)
        matched, unmet = [], []
        for check in checks:
            rule = check.rule
            citation = f"**{rule.rule_id} — {rule.title}.**"
            if check.satisfied:
                if len(matched) == MAX_REASONS:
                    continue
                preconditions = {"txn_count_prior", "has_history"}
                evidence = ", ".join(c.evidence(transaction) for c in rule.conditions
                                     if c.feature not in preconditions)
                context = ", ".join(c.evidence(transaction) for c in rule.conditions
                                    if c.feature in preconditions)
                note = f" **History precondition met.** {context}." if context else ""
                matched.append(f"- {citation} {evidence + '.' if evidence else ''}{note} {rule.action}")
            else:
                evidence = ", ".join(c.evidence(transaction) for c in check.unmet)
                unmet.append(f"- {citation} Unmet conditions were {evidence}.")

        header = (
            f"Transaction `{transaction['transaction_id']}`. {MODEL_NAMES[model]} score `{score!r}` "
            f"{comparison} the frozen threshold `{threshold!r}` ({status})."
        )
        return Explanation(header, tuple(matched), tuple(unmet), checks)


@lru_cache(maxsize=1)
def load_explainer() -> Explainer:
    thresholds = json.loads((ROOT / "models" / "config.json").read_text(encoding="utf-8"))["thresholds"]
    return Explainer(load_index(), thresholds)


def explain_transaction(transaction_id: str, model_name: str) -> Explanation:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown active model: {model_name}")
    with closing(connect()) as connection, connection.cursor(cursor_factory=RealDictCursor) as cursor:
        cursor.execute(sql.SQL("""SELECT {} FROM public.features_test_full AS f
            JOIN public.anomaly_scores AS s USING (transaction_id)
            WHERE s.evaluation_set = 'features_test_full' AND s.model_name = %s AND f.transaction_id = %s
        """).format(SCORE_PROJECTION), (model_name, transaction_id))
        transaction = cursor.fetchone()
    if transaction is None:
        raise LookupError(f"No active full-history score for {transaction_id} and {model_name}")
    return load_explainer().explain(transaction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build-index")
    explain = commands.add_parser("explain")
    explain.add_argument("transaction_id")
    explain.add_argument("model_name", choices=MODEL_NAMES)
    args = parser.parse_args()
    if args.command == "build-index":
        build_index()
    else:
        print(explain_transaction(args.transaction_id, args.model_name).text)


if __name__ == "__main__":
    main()
