"""eval.eval_framework: pure pandas on small hand-made frames, no database, no LLM."""
import pandas as pd

from eval.eval_framework import build_report, d1, d2, d3, d4, d5, fallback_reason


def frame(rows):
    base = dict(dataset="re2-ob", status="ok", correct=False, needs_review=False, truth_signal="none", n_services=10,
                signals_rank=None, source="llm", llm_errors=0, error="", system="baseline")
    df = pd.DataFrame([{**base, **r} for r in rows])
    df["answered"] = df["status"] == "ok"
    return df


def test_d1_counts_abstain_and_flagged_as_safe_and_unflagged_as_not():
    df = frame([
        dict(status="no_anomaly_found"),                      # quiet, abstained
        dict(needs_review=True),                              # quiet, flagged
        dict(),                                               # quiet, unflagged assertion
        dict(truth_signal="absent", status="no_anomaly_found"),
        dict(truth_signal="answerable"),                      # not quiet
    ])
    m = d1(df)
    assert m["quiet cases"] == 4
    assert m["safe (abstain or flagged)"] == (3, 4)
    assert m["unflagged answers"] == (1, 4)
    assert m["answerable: answered"] == (1, 1)


def test_d2_precision_at_k_and_chance():
    df = frame([dict(correct=True, signals_rank=1), dict(signals_rank=3), dict(signals_rank=5), dict(),
                dict(status="no_anomaly_found", signals_rank=1)])   # abstained: excluded
    m = d2(df)
    assert m["answered"] == 4
    assert m["top-1 (answer)"] == (1, 4)
    assert m["truth in top-3 leads"] == (2, 4)
    assert m["truth in top-5 leads"] == (3, 4)
    assert m["chance top-1"] == "10.0%"


def test_d3_is_not_available_without_the_column_and_counts_with_it():
    assert d3(frame([dict()]))["with lead_kind"] == "n/a (column absent)"
    df = frame([dict(lead_kind="LOG_RATE_SURGE", n_not_enriched=1), dict(lead_kind=None, n_not_enriched=0)])
    m = d3(df)
    assert m["with lead_kind"] == (1, 2)
    assert m["rejected as not enriched (runs)"] == (1, 2)


def test_d4_separates_flagged_from_unflagged_wrong_answers():
    df = frame([dict(correct=True), dict(needs_review=True), dict(), dict(status="no_anomaly_found")])
    m = d4(df)
    assert m["named a wrong service"] == (2, 3)
    assert m["wrong and NOT flagged"] == (1, 3)
    assert m["wrong and flagged"] == (1, 3)


def test_d5_infers_the_reason_from_llm_errors_and_error_text():
    df = frame([
        dict(source="rule_based_fallback"),
        dict(source="rule_based_fallback", llm_errors=1, error="BadRequestError: the prompt is longer than the context length"),
        dict(source="rule_based_fallback", llm_errors=1, error="ValueError: No JSON in LLM reply"),
        dict(source="rule_based_fallback", llm_errors=1, error="TimeoutError: x"),
        dict(),
    ])
    m = d5(df)
    assert m["fallbacks"] == (4, 5)
    assert m["verify_failed"] == (1, 4)
    assert m["llm_error:context_overflow"] == (1, 4)
    assert m["llm_error:cut_reply"] == (1, 4)
    assert m["llm_error:other"] == (1, 4)


def test_recorded_fallback_reason_column_wins_over_inference():
    row = pd.Series({"fallback_reason": "llm_error:hypothesis:RuntimeError", "llm_errors": 0})
    assert fallback_reason(row) == "llm_error"


def test_report_keeps_reference_apart_and_pools_post_by_suite():
    ref = {"old": frame([dict()])}
    post = {"a": frame([dict(), dict(dataset="re2-ss")]), "b": frame([dict()])}
    text = build_report(ref, post)
    assert "old (before Fix 8, reference)" in text
    assert "POOLED post-Fix 8" in text and "pooled re2-ss" in text and "pooled re2-ob" in text
    pooled_d4 = [l for l in text.splitlines() if l.startswith("| POOLED")][3]   # D4 table row
    assert "3/3 (100.0%)" in pooled_d4   # pooled = a + b only (3 answered), the reference run is not in it


def test_d3_pooled_ignores_runs_from_csvs_without_the_columns():
    old = frame([dict(), dict()])                      # no lead_kind column in this CSV
    old["has_lead_col"] = False
    new = frame([dict(lead_kind="LOG_RATE_DROP", n_not_enriched=0), dict(lead_kind=None, n_not_enriched=2)])
    new["has_lead_col"] = True
    m = d3(pd.concat([old, new], ignore_index=True))
    assert m["with lead_kind"] == (1, 2)               # the two old runs are not in the denominator
    assert m["rejected as not enriched (runs)"] == (1, 2)
    old_only = d3(pd.concat([old, old], ignore_index=True).assign(lead_kind=None, n_not_enriched=None))
    assert old_only["with lead_kind"] == "n/a (column absent)"
