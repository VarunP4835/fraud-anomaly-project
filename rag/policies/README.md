# Illustrative fraud review rules

These rules are fictional internal review guidance written for this portfolio project and its simulated transactions.

Each rule's trigger is a conjunction of comparisons against the transaction's real feature values. The recommended action is an analyst review step. A rule match describes a pattern present in the transaction. Fraud labels and model decisions have separate meanings.

The training EDA found a fraud rate of 1.80% in `shopping_net`, a peak hourly rate of 3.20% at 22:00, and a rate of 24.94% in the 1,000+ amount band. Median amount z-scores were 2.56 for fraud and -0.19 for normal rows with defined z-scores. A prior transaction in the last hour occurred for 44.5% of fraud rows and 16.3% of normal rows. These findings inform the online, night-time, amount, and velocity rules. [Training EDA](../../notebooks/01_eda.ipynb)

The exact review cutoffs are illustrative. The night flag uses the existing 22:00 to 05:59 feature definition. The 140 km distance cutoff represents an extreme relative to the roughly 78 km median in both classes, and the location rules recommend checking channel and travel context. Minimum history requirements reflect the cold-start diagnostic. [Shift diagnostic](../../reports/diagnostics.md)
