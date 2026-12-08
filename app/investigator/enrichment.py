"""Is a claimed error clearly more frequent in the window than just before it?

Why this exists: the verifier asked whether the claimed error occurs in the window, appeared first and covers the
failing requests, but never whether it is NEW. Two things pass those checks without being incidents:

  * a steady background error (RCAEval Sock Shop: queue-master "ProcessingException", about 58 lines a minute from
    the first line of the log, twelve minutes before the injection);
  * a one-off startup warning (Train Ticket: one Mongo "Deprecated operation requested" per container).

The claimed (service, error_type) is counted inside the window and in the stretch of the same length just before it,
like compare_windows. It is enriched when it occurs at least MIN_RATIO times as often as the earlier rate predicts
AND at least MIN_EXCESS lines above that prediction. When there is no usable stretch before the window (the log
starts there), nothing can be said and the result is None: the claim is not rejected for lack of a baseline.

MIN_RATIO and MIN_EXCESS were set before looking at any held-out result (MIN_EXCESS equals the eval harness's
"excess error lines" label). Change them only against a new split. Counts and times only: no service names, no
error text.
"""
from datetime import timedelta

import pandas as pd

from ..db import query_df

MIN_RATIO = 2.0           # window rate / earlier rate
MIN_EXCESS = 5.0          # lines above what the earlier rate predicts for the window's length
MIN_BASELINE_MIN = 5.0    # the stretch before the window is at least this long, or nothing is judged

CLAIM_SQL = """
    SELECT CAST(SUM(ts >= :s) AS SIGNED) AS n_window,
           CAST(SUM(ts < :s) AS SIGNED) AS n_before
    FROM logs
    WHERE service = :svc AND COALESCE(error_type, '-') = :et
      AND level IN ('ERROR', 'WARN') AND ts >= :b AND ts < :e
"""
FIRST_SQL = "SELECT MIN(ts) AS first_ts FROM logs WHERE ts >= :b AND ts < :e"


def judge(n_window, n_before, window_min, before_min, min_ratio=MIN_RATIO, min_excess=MIN_EXCESS):
    """The decision from counts. before_min is the length of the stretch before the window that the table
    actually covers. None when that stretch is too short to say anything."""
    if window_min <= 0 or before_min < MIN_BASELINE_MIN:
        return None
    expected = n_before * window_min / before_min
    excess = n_window - expected
    return {
        "in_window": int(n_window),
        "before_window": int(n_before),
        "expected_in_window": round(float(expected), 1),
        "excess": round(float(excess), 1),
        "baseline_minutes": round(float(before_min), 1),
        "enriched": bool(excess >= min_excess and n_window >= min_ratio * expected),
    }


def claim_enrichment(svc, error_type, start, end):
    """judge() for the claimed (service, error_type) in the window [start, end). None when it cannot be judged."""
    s, e = pd.Timestamp(start).to_pydatetime(), pd.Timestamp(end).to_pydatetime()
    window_min = (e - s).total_seconds() / 60
    b = s - timedelta(minutes=max(window_min, MIN_BASELINE_MIN))
    first = query_df(FIRST_SQL, b=b, e=e)
    if first.empty or pd.isna(first.iloc[0]["first_ts"]):
        return None
    before_min = (s - max(pd.Timestamp(first.iloc[0]["first_ts"]).to_pydatetime(), b)).total_seconds() / 60
    if before_min < MIN_BASELINE_MIN:
        return None
    counts = query_df(CLAIM_SQL, s=s, b=b, e=e, svc=svc, et=error_type or "-")
    if counts.empty:
        return None
    row = counts.iloc[0]
    n_window = 0 if pd.isna(row["n_window"]) else int(row["n_window"])
    n_before = 0 if pd.isna(row["n_before"]) else int(row["n_before"])
    return judge(n_window, n_before, window_min, before_min)


def make_is_new(start, end):
    """is_new(service, error_type) for rule_based_hypothesis: True / False, or None when it cannot be judged
    (no baseline, or the query failed: the fallback must not raise)."""
    def is_new(svc, error_type):
        try:
            found = claim_enrichment(svc, error_type, start, end)
        except Exception:
            return None
        return None if found is None else found["enriched"]
    return is_new
