"""Unit tests for eval.rcaeval_signal: pure pandas, no database, no LLM, no dataset files."""
from decimal import Decimal

import pandas as pd

from eval.rcaeval_signal import ranking_section, signal_profile, signal_sections


def counts(rows):
    """rows: {service: (lines_before, lines_after, bad_before, bad_after)}"""
    out = []
    for service, (nb, na, bb, ba) in rows.items():
        out.append({"service": service, "is_after": 0, "n": nb, "bad": bb})
        out.append({"service": service, "is_after": 1, "n": na, "bad": ba})
    return pd.DataFrame(out)


OTHERS = {s: (1000, 1000, 0, 0) for s in ("a", "b", "c", "d")}


def profile(truth_row, others=None, before=10, after=10, **kw):
    rows = {"t": truth_row, **(OTHERS if others is None else others)}
    return signal_profile(counts(rows), "t", before, after, **kw)


def test_absent_when_the_true_service_is_not_loaded():
    assert signal_profile(counts(OTHERS), "t", 10, 10)["truth_signal"] == "absent"
    assert signal_profile(pd.DataFrame(), "t", 10, 10)["truth_signal"] == "absent"
    assert signal_profile(None, "t", 10, 10)["truth_signal"] == "absent"


def test_flat_logs_have_no_signal():
    r = profile((1000, 1000, 0, 0))
    assert r["truth_signal"] == "none"
    assert r["truth_rate_gap"] == 0.0


def test_a_rate_drop_that_only_the_true_service_shows_is_a_signal():
    r = profile((1000, 500, 0, 0))
    assert r["truth_signal"] == "answerable"
    assert r["truth_signal_why"] == "rate"
    assert r["truth_rate_change"] == -50.0 and r["truth_rate_gap"] == -50.0


def test_a_system_wide_drop_is_not_a_signal():
    everyone = {s: (1000, 700, 0, 0) for s in ("a", "b", "c", "d")}
    r = profile((1000, 700, 0, 0), others=everyone)
    assert r["truth_signal"] == "none"
    assert r["truth_rate_change"] == -30.0 and r["truth_rate_gap"] == 0.0


def test_a_service_that_starts_logging_after_the_injection_is_a_signal():
    r = profile((0, 500, 0, 0))
    assert (r["truth_signal"], r["truth_signal_why"]) == ("answerable", "new")
    assert r["truth_rate_change"] is None


def test_too_few_lines_after_a_silent_start_is_not_a_signal():
    assert profile((0, 10, 0, 0))["truth_signal"] == "none"


def test_excess_errors_are_a_signal():
    r = profile((1000, 1000, 0, 20))
    assert (r["truth_signal"], r["truth_signal_why"]) == ("answerable", "errors")
    assert r["truth_bad_excess"] == 20.0


def test_errors_at_the_before_rate_are_not_excess():
    r = profile((1000, 1000, 10, 10))
    assert r["truth_signal"] == "none" and r["truth_bad_excess"] == 0.0


def test_unequal_before_and_after_durations_are_compared_by_rate():
    # 12 minutes before, 3 after (the checkoutservice_cpu_2 shape): same rate, so no change
    flat = {s: (1200, 300, 0, 0) for s in ("a", "b", "c", "d")}
    r = profile((1200, 300, 0, 0), others=flat, before=12, after=3)
    assert r["truth_signal"] == "none" and r["truth_rate_change"] == 0.0


def test_rate_and_errors_are_both_reported():
    r = profile((1000, 400, 0, 30))
    assert r["truth_signal_why"] == "errors+rate"


def test_a_tiny_service_does_not_move_the_median_of_the_others():
    others = {**OTHERS, "redis": (10, 5000, 0, 0)}     # too few lines before to have a usable rate
    assert profile((1000, 1000, 0, 0), others=others)["truth_rate_gap"] == 0.0


def test_database_types_are_accepted():
    df = counts({"t": (1000, 500, 0, 0), **OTHERS})
    df["is_after"] = df["is_after"].astype(bool)
    df["bad"] = df["bad"].map(Decimal)
    df["n"] = df["n"].map(Decimal)
    assert signal_profile(df, "t", 10, 10)["truth_signal"] == "answerable"


def test_no_time_on_either_side_gives_none():
    assert profile((1000, 500, 0, 0), after=0)["truth_signal"] == "none"


# ---------------------------------------------------------------- summary sections

def results():
    return pd.DataFrame({
        "case": ["a", "a", "b", "b", "c", "c"],
        "system": ["baseline", "agent"] * 3,
        "truth_signal": ["answerable", "answerable", "none", "none", "absent", "absent"],
        "status": ["ok", "ok", "no_anomaly_found", "no_anomaly_found", "ok", "ok"],
        "correct": [True, False, False, False, False, False],
        "verified": [True, True, False, False, True, True],
    })


def test_sections_report_the_ceiling_and_the_answered_split():
    text = "\n".join(signal_sections(results(), ["baseline", "agent"]))
    assert "## What the logs allow" in text and "## Answered vs abstained" in text
    assert "| answerable | 1 | 33.3 |" in text
    assert "at most 33.3 %" in text
    # baseline: 3 runs, 2 answered, 1 abstained, 1 correct of 3; of the 2 answered 1 correct, 1 verified and wrong
    assert "| baseline | 3 | 66.7 | 33.3 | 33.3 | 50.0 | 50.0 |" in text
    assert "| agent | 3 | 66.7 | 33.3 | 0.0 | 0.0 | 100.0 |" in text


def test_answerable_subset_table():
    text = "\n".join(signal_sections(results(), ["baseline", "agent"]))
    assert "| baseline | 1 | 1 | 100.0 | 100.0 | 0.0 |" in text
    assert "| agent | 1 | 1 | 100.0 | 0.0 | 100.0 |" in text


def test_no_sections_for_results_without_signal_columns():
    old = results().drop(columns=["truth_signal"])
    assert signal_sections(old, ["baseline", "agent"]) == []


# ---------------------------------------------------------------- service signal ranking section

def ranked():
    return pd.DataFrame({
        "case": ["a", "a", "b", "b", "c", "c", "d", "d"],
        "system": ["baseline", "agent"] * 4,
        "truth_signal": ["answerable"] * 2 + ["none"] * 2 + ["absent"] * 2 + ["answerable"] * 2,
        "status": ["ok", "ok", "no_anomaly_found", "no_anomaly_found", "ok", "ok", "ok", "ok"],
        "oracle_rank": [1, 1, None, None, None, None, 2, 2],
        "oracle_n": [1, 1, 0, 0, 1, 1, 3, 3],
        "signals_rank": [1, 1, None, None, None, None, 3, 3],
    })


def test_ranking_section_counts_ranks_and_false_candidates():
    text = "\n".join(ranking_section(ranked(), ["baseline", "agent"]))
    assert "| answerable | 2 | 1 | 1 | 0 | 0 |" in text      # one ranked 1st, one 2nd
    assert "| none | 1 | 0 | 0 | 0 | 1 |" in text            # no false candidate
    assert "| absent | 1 | 0 | 0 | 1 | 0 |" in text           # a false candidate
    assert "| baseline | 3 | 1 | 1 | 1 |" in text             # runs with a window: 1st, not 1st, not among


def test_ranking_section_is_empty_without_rank_columns():
    assert ranking_section(results(), ["baseline", "agent"]) == []
