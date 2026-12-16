DROP TABLE IF EXISTS public.transactions_test, public.transactions_test_history,
    public.transactions_train;

CREATE TABLE public.transactions_train (
    transaction_id TEXT PRIMARY KEY,
    trans_date_trans_time TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    cc_num TEXT NOT NULL,
    merchant TEXT,
    category TEXT,
    amt NUMERIC(12, 2) NOT NULL,
    gender CHAR(1),
    city TEXT,
    state CHAR(2),
    zip TEXT,
    lat DOUBLE PRECISION,
    long DOUBLE PRECISION,
    city_pop INTEGER,
    job TEXT,
    unix_time BIGINT,
    merch_lat DOUBLE PRECISION,
    merch_long DOUBLE PRECISION,
    is_fraud SMALLINT NOT NULL CHECK (is_fraud IN (0, 1))
);

CREATE TABLE public.transactions_test_history (
    LIKE public.transactions_train INCLUDING ALL
);

CREATE TABLE public.transactions_test (
    LIKE public.transactions_train INCLUDING ALL,
    FOREIGN KEY (transaction_id) REFERENCES public.transactions_test_history (transaction_id)
);

CREATE INDEX transactions_train_cc_num_idx
    ON public.transactions_train (cc_num);
CREATE INDEX transactions_train_timestamp_idx
    ON public.transactions_train (trans_date_trans_time);
CREATE INDEX transactions_test_history_cc_num_idx
    ON public.transactions_test_history (cc_num);
CREATE INDEX transactions_test_history_timestamp_idx
    ON public.transactions_test_history (trans_date_trans_time);
CREATE INDEX transactions_test_cc_num_idx
    ON public.transactions_test (cc_num);
CREATE INDEX transactions_test_timestamp_idx
    ON public.transactions_test (trans_date_trans_time);
