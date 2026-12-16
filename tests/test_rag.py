import re
import unittest

import torch

from src.evaluate_rag import load_flagged_rows
from src.rag import MAX_REASONS, TOP_K, explain_transaction, load_explainer, transaction_query


class RagGroundingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.explainer = load_explainer()
        cls.transaction = load_flagged_rows()[0]

    def test_index_loads_and_retrieves_six_distinct_rules(self):
        index = self.explainer.index
        self.assertEqual(index.store.index.ntotal, len(index.rules))
        rules = index.retrieve(transaction_query(self.transaction))
        self.assertEqual(len(rules), TOP_K)
        self.assertEqual(len({rule.rule_id for rule in rules}), TOP_K)

    def test_database_explanation_cites_only_retrieved_rules(self):
        transaction = self.transaction
        explanation = explain_transaction(transaction["transaction_id"], transaction["model_name"])
        retrieved = {rule.rule_id for rule in self.explainer.index.retrieve(transaction_query(transaction))}
        citations = set(re.findall(r"\bR-\d{2}\b", explanation.text))
        self.assertTrue(citations <= retrieved)
        reasons = "\n".join(explanation.reasons)
        expected = [check for check in explanation.checks if check.satisfied][:MAX_REASONS]
        self.assertEqual(set(re.findall(r"\bR-\d{2}\b", reasons)),
                         {check.rule.rule_id for check in expected})
        self.assertIn(f"score `{transaction['anomaly_score']!r}`", explanation.text)
        for check in explanation.checks:
            if check.satisfied and check not in expected:
                continue
            conditions = check.rule.conditions if check.satisfied else check.unmet
            for condition in conditions:
                self.assertIn(condition.evidence(transaction), explanation.text)


if __name__ == "__main__":
    unittest.main()
