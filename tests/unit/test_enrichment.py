"""Fix 9: a claimed error must be clearly more frequent in the window than just before it."""
import pandas as pd
import pytest

from app.investigator import enrichment as en
from app.investigator.enrichment import claim_enrichment, judge

S = pd.Timestamp("2026-10-01 14:05:00")
E = pd.Timestamp("2026-10-01 14:17:00")      # a 12 minute window


# ---- judge: the decision from counts ------------------------------------------------------------

def test_a_steady_background_error_is_not_enriched():
    # RCAEval Sock Shop queue-master ProcessingException: the same rate before and inside the window
    d = judge(n_window=700, n_before=700, window_min=12, before_min=12)
    assert d["enriched"] is False and d["excess"] == 0.0


def test_a_new_burst_is_enriched():
    assert judge(n_window=40, n_before=0, window_min=12, before_min=12)["enriched"] is True


def test_a_one_off_startup_warning_is_not_enriched():
    # RCAEval Train Ticket: one Mongo "Deprecated operation requested" line per container, none before
    assert judge(n_window=1, n_before=0, window_min=12, before_min=12)["enriched"] is False


def test_a_rise_that_is_too_small_in_relative_terms_is_not_enriched():
    # 30 against an expected 20: 10 lines above it, but only 1.5 times as often
    assert judge(n_window=30, n_before=20, window_min=12, before_min=12)["enriched"] is False


def test_a_rise_that_is_too_small_in_absolute_terms_is_not_enriched():
    # both are 3 to 4 times the earlier rate; only the one with at least 5 lines above the prediction counts
    assert judge(n_window=8, n_before=2, window_min=12, before_min=12)["enriched"] is True     # 6 above
    assert judge(n_window=6, n_before=2, window_min=12, before_min=12)["enriched"] is False    # 4 above


def test_doubling_with_enough_lines_is_enriched():
    assert judge(n_window=40, n_before=20, window_min=12, before_min=12)["enriched"] is True


def test_a_shorter_baseline_is_scaled_to_the_window_length():
    # 30 lines in 6 minutes before = 5 a minute = 60 expected in a 12 minute window; 70 inside is not enriched
    d = judge(n_window=70, n_before=30, window_min=12, before_min=6)
    assert d["expected_in_window"] == 60.0 and d["enriched"] is False
    assert judge(n_window=130, n_before=30, window_min=12, before_min=6)["enriched"] is True


def test_nothing_is_judged_without_a_usable_baseline():
    assert judge(n_window=100, n_before=0, window_min=12, before_min=4.9) is None
    assert judge(n_window=100, n_before=0, window_min=12, before_min=0) is None
    assert judge(n_window=100, n_before=0, window_min=0, before_min=12) is None


def test_the_decision_is_reported_with_its_numbers():
    d = judge(n_window=40, n_before=10, window_min=12, before_min=12)
    assert d == {"in_window": 40, "before_window": 10, "expected_in_window": 10.0, "excess": 30.0,
                 "baseline_minutes": 12.0, "enriched": True}


# ---- claim_enrichment: the queries ----------------------------------------------------------------

@pytest.fixture
def fake_db(monkeypatch):
    calls = []

    def install(first_ts, n_window=0, n_before=0):
        def fake_query(sql, **params):
            calls.append((sql, params))
            if "MIN(ts)" in sql:
                return pd.DataFrame({"first_ts": [first_ts]})
            return pd.DataFrame({"n_window": [n_window], "n_before": [n_before]})
        monkeypatch.setattr(en, "query_df", fake_query)
        return calls

    return install


def test_claim_enrichment_counts_the_claim_in_the_window_and_the_stretch_before(fake_db):
    calls = fake_db(first_ts=S - pd.Timedelta(minutes=30), n_window=50, n_before=5)
    d = claim_enrichment("db-service", "DB_CONNECTION_FAILED", S, E)
    assert d["enriched"] is True and d["in_window"] == 50 and d["baseline_minutes"] == 12.0
    sql, params = calls[-1]
    assert params["svc"] == "db-service" and params["et"] == "DB_CONNECTION_FAILED"
    assert params["b"] == (S - pd.Timedelta(minutes=12)).to_pydatetime()   # the stretch before is as long as the window


def test_claim_enrichment_uses_only_the_baseline_the_table_covers(fake_db):
    fake_db(first_ts=S - pd.Timedelta(minutes=6), n_window=50, n_before=30)
    d = claim_enrichment("db-service", "X", S, E)
    assert d["baseline_minutes"] == 6.0 and d["expected_in_window"] == 60.0


def test_claim_enrichment_is_none_when_the_log_starts_in_the_window(fake_db):
    fake_db(first_ts=S + pd.Timedelta(minutes=1), n_window=50)
    assert claim_enrichment("db-service", "X", S, E) is None
    fake_db(first_ts=S - pd.Timedelta(minutes=2), n_window=50)              # 2 minutes of baseline is too little
    assert claim_enrichment("db-service", "X", S, E) is None


def test_claim_enrichment_is_none_when_there_are_no_logs(fake_db):
    fake_db(first_ts=None)
    assert claim_enrichment("db-service", "X", S, E) is None


def test_a_missing_error_type_is_looked_up_as_the_timeline_names_it(fake_db):
    calls = fake_db(first_ts=S - pd.Timedelta(minutes=30), n_window=50, n_before=0)
    claim_enrichment("db-service", None, S, E)
    assert calls[-1][1]["et"] == "-"
