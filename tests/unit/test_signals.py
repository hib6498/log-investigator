"""Unit tests for app.investigator.signals: no database (query_df is faked), no LLM."""
import json
from datetime import timedelta

import pandas as pd

from app.investigator import signals
from app.investigator.signals import rank_signals


def frame(rows):
    """rows: {service: (lines_before, lines_after, bad_before, bad_after)}"""
    return pd.DataFrame([
        {"service": s, "n_before": nb, "n_after": na, "bad_before": bb, "bad_after": ba}
        for s, (nb, na, bb, ba) in rows.items()
    ])


FLAT = {s: (1000, 1000, 0, 0) for s in ("a", "b", "c")}


def rank(rows, before=10, after=10, **kw):
    return rank_signals(frame(rows), before, after, **kw)


def test_flat_logs_give_no_signals():
    assert rank(FLAT) == []


def test_a_system_wide_drop_is_not_a_signal():
    assert rank({s: (1000, 700, 0, 0) for s in ("a", "b", "c", "t")}) == []


def test_a_drop_only_one_service_shows():
    out = rank({**FLAT, "t": (1000, 500, 0, 0)})
    assert [(x["service"], x["signal"], x["strength"]) for x in out] == [("t", "LOG_RATE_DROP", 50.0)]
    assert out[0]["rate_change_pct"] == -50.0 and out[0]["gap_vs_other_services_pts"] == -50.0


def test_falling_less_than_the_others_is_not_a_signal():
    rows = {"a": (1000, 700, 0, 0), "b": (1000, 700, 0, 0), "c": (1000, 700, 0, 0),
            "f": (1000, 900, 0, 0),            # -10% while the others fall 30%: the one still getting load
            "t": (1000, 300, 0, 0)}
    assert [x["service"] for x in rank(rows)] == ["t"]


def test_a_real_surge_is_a_signal():
    out = rank({**FLAT, "t": (1000, 2000, 0, 0)})
    assert [(x["service"], x["signal"]) for x in out] == [("t", "LOG_RATE_SURGE")]


def test_a_service_that_starts_logging_inside_the_window():
    out = rank({**FLAT, "t": (0, 500, 0, 0)})
    assert [(x["signal"], x["strength"], x["rate_change_pct"]) for x in out] == [("LOG_STARTED", 100.0, None)]


def test_a_start_needs_enough_lines():
    assert rank({**FLAT, "t": (0, 10, 0, 0)}) == []


def test_a_service_that_goes_silent():
    out = rank({**FLAT, "t": (1000, 0, 0, 0)})
    assert [(x["signal"], x["strength"]) for x in out] == [("LOG_SILENCE", 100.0)]


def test_strongest_first_then_by_name_and_limited():
    rows = {**FLAT, "x": (1000, 400, 0, 0), "y": (1000, 600, 0, 0), "m": (0, 500, 0, 0), "n": (1000, 0, 0, 0)}
    out = rank(rows)
    assert [x["service"] for x in out] == ["m", "n", "x", "y"]          # 100, 100 (by name), 60, 40
    assert len(rank(rows, top=2)) == 2


def test_a_tiny_service_neither_signals_nor_moves_the_median():
    out = rank({**FLAT, "redis": (10, 5000, 0, 0), "t": (1000, 500, 0, 0)})
    assert [x["service"] for x in out] == ["t"] and out[0]["gap_vs_other_services_pts"] == -50.0


def test_excess_error_lines_are_reported_against_the_before_rate():
    out = rank({**FLAT, "t": (1000, 500, 10, 30)})
    assert out[0]["excess_error_lines"] == 20.0


def test_unequal_minutes_are_compared_by_rate():
    # 12 minutes before, 3 inside: same rate, no signal
    rows = {s: (1200, 300, 0, 0) for s in ("a", "b", "c", "t")}
    assert rank(rows, before=12, after=3) == []


def test_no_minutes_or_no_rows_gives_nothing():
    assert rank(FLAT, before=0) == [] and rank(FLAT, after=0) == []
    assert rank_signals(pd.DataFrame(), 10, 10) == [] and rank_signals(None, 10, 10) == []


def test_result_is_json_safe():
    json.dumps(rank({**FLAT, "t": (1000, 500, 5, 9), "u": (0, 500, 0, 0)}))


# ---------------------------------------------------------------- the database wrapper

def counts_with_first(first_ts):
    df = frame({**FLAT, "t": (1000, 500, 0, 0)})
    df["first_ts"] = first_ts
    return df


def test_service_signals_compares_with_a_stretch_of_the_same_length(monkeypatch):
    seen = {}

    def fake(sql, **params):
        seen.update(params)
        return counts_with_first(params["s"] - timedelta(minutes=10))

    monkeypatch.setattr(signals, "query_df", fake)
    s = pd.Timestamp("2024-01-01 12:00:00")
    out = signals.service_signals(s, s + timedelta(minutes=10))

    assert seen["e"] - seen["s"] == timedelta(minutes=10)
    assert seen["s"] - seen["b"] == timedelta(minutes=10)
    assert [x["service"] for x in out] == ["t"]


def test_short_windows_use_at_least_five_minutes_before(monkeypatch):
    seen = {}

    def fake(sql, **params):
        seen.update(params)
        return counts_with_first(params["s"] - timedelta(minutes=5))

    monkeypatch.setattr(signals, "query_df", fake)
    s = pd.Timestamp("2024-01-01 12:00:00")
    signals.service_signals(s, s + timedelta(minutes=2))
    assert seen["s"] - seen["b"] == timedelta(minutes=5)


def test_logs_that_start_late_shorten_the_comparison_stretch(monkeypatch):
    def fake(sql, **params):                      # the table only begins 5 minutes before the window
        return counts_with_first(params["s"] - timedelta(minutes=5))

    monkeypatch.setattr(signals, "query_df", fake)
    s = pd.Timestamp("2024-01-01 12:00:00")
    # 1000 lines in 5 minutes before (200/min) against 500 in 10 minutes inside (50/min): a real drop
    out = signals.service_signals(s, s + timedelta(minutes=10))
    assert out[0]["rate_per_min_before"] == 200.0 and out[0]["rate_per_min_in_window"] == 50.0


def test_empty_table_gives_nothing(monkeypatch):
    monkeypatch.setattr(signals, "query_df", lambda sql, **p: pd.DataFrame())
    s = pd.Timestamp("2024-01-01 12:00:00")
    assert signals.service_signals(s, s + timedelta(minutes=10)) == []


# ---------------------------------------------------------------- request id sharing and when signals apply

def ids(rows):
    return pd.DataFrame(rows, columns=["request_id", "service"])


def test_id_sharing_is_the_share_of_ids_seen_in_several_services():
    assert signals.id_sharing(ids([("r1", "a"), ("r1", "b"), ("r2", "a"), ("r2", "b")])) == 1.0
    assert abs(signals.id_sharing(ids([("r1", "a"), ("r1", "b"), ("r2", "a"), ("r3", "a")])) - 1 / 3) < 1e-9


def test_placeholder_ids_share_nothing():
    assert signals.id_sharing(ids([(f"u{i}", "a") for i in range(100)])) == 0.0


def test_id_sharing_without_rows_assumes_usable_ids():
    assert signals.id_sharing(pd.DataFrame()) == 1.0 and signals.id_sharing(None) == 1.0


def test_request_id_sharing_samples_the_window(monkeypatch):
    seen = {}

    def fake(sql, **params):
        seen.update(params)
        return ids([(f"u{i}", "a") for i in range(10)])

    monkeypatch.setattr(signals, "query_df", fake)
    s = pd.Timestamp("2024-01-01 12:00:00")
    assert signals.request_id_sharing(s, s + timedelta(minutes=10)) == 0.0
    assert seen["n"] == signals.ID_SAMPLE and seen["e"] - seen["s"] == timedelta(minutes=10)


SIG = [{"service": "t", "signal": "LOG_RATE_DROP"}]


def test_signals_apply_only_with_signals_and_unusable_ids():
    assert signals.signals_apply({"signals": SIG, "id_sharing": 0.0}) is True
    assert signals.signals_apply({"signals": SIG, "id_sharing": 0.09}) is True
    assert signals.signals_apply({"signals": SIG, "id_sharing": 0.1}) is False
    assert signals.signals_apply({"signals": SIG, "id_sharing": 1.0}) is False
    assert signals.signals_apply({"signals": [], "id_sharing": 0.0}) is False


def test_signals_do_not_apply_without_the_sharing_measure():
    assert signals.signals_apply({"signals": SIG}) is False
    assert signals.signals_apply({"signals": SIG, "id_sharing": None}) is False
    assert signals.signals_apply({}) is False
