-- Keep only original test transactions after calculating over the chosen history.
CREATE TABLE public.features_test_full AS
SELECT calculated.*
FROM pg_temp.calculated_features AS calculated
JOIN public.transactions_test_history AS test_history USING (transaction_id);
ALTER TABLE public.features_test_full ADD PRIMARY KEY (transaction_id);

CREATE TABLE public.features_test AS
SELECT full_history.*
FROM public.features_test_full AS full_history
JOIN public.transactions_test AS evaluation USING (transaction_id);
ALTER TABLE public.features_test ADD PRIMARY KEY (transaction_id);
