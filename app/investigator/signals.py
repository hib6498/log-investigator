"""Per-service log-rate signals for the anomalous window: who went silent, started, slowed down or surged.

Why this exists: evidence built from ERROR/WARN lines ranks the services that LOG errors, which are usually
the callers that notice a failure (a frontend writing "request error"), not the service that failed. The
failed service often logs less (a stalled or restarting process), or logs nothing at all. A rate change
that only one service shows is a much better pointer to it.

Each service's log rate inside the window is compared with the window-sized stretch just before it, and the
change is compared with the median change of the OTHER services. A drop that every service shares (less
traffic overall) is therefore not a signal. Kinds:

  LOG_SILENCE     it logged before the window and nothing inside it
  LOG_STARTED     it logged nothing before the window (>= MIN_LINES lines inside it): started or restarted
  LOG_RATE_DROP   its rate fell at least MIN_RATE_GAP points more than the other services' median change
  LOG_RATE_SURGE  its rate rose by at least MIN_RATE_GAP percent AND that much more than the others'

A service that merely fell LESS than the others is not a signal. Services with fewer than MIN_LINES lines
before the window have no usable rate. Counts and times only: no service names, no error text.
"""
from datetime import timedelta

import pandas as pd

from ..db import query_df

MIN_LINES = 30            # lines needed before the window for a usable rate
MIN_RATE_GAP = 20.0       # percentage points away from the median change of the other services
MIN_BASELINE_MIN = 5.0    # the stretch before the window is at least this long
TOP = 5

SIGNAL_KINDS = ("LOG_SILENCE", "LOG_STARTED", "LOG_RATE_DROP", "LOG_RATE_SURGE")
IDS_SHARED_MIN = 0.1      # below this share of request ids spanning several services, ids cannot link failures
ID_SAMPLE = 50000         # lines sampled to measure that share

SIGNAL_NOTE = (
    'The requests in this log cannot be followed across services (no shared request ids), so error lines alone '
    'do not show which failure came first. The evidence therefore also lists "signals": per-service changes in '
    'log rate compared with the stretch just before the window, strongest first (kinds LOG_SILENCE, LOG_STARTED, '
    'LOG_RATE_DROP, LOG_RATE_SURGE). A service that went silent, restarted or slowed far more than the others is '
    'usually the one that failed; services that only log errors about failed calls are usually symptoms. When a '
    'signal is the best explanation, use its kind as root_cause_error_type, exactly as written in "signals".'
)

ID_SQL = """
    SELECT request_id, service FROM logs WHERE ts >= :s AND ts < :e LIMIT :n
"""

COUNTS_SQL = """
    SELECT service,
           CAST(SUM(ts < :s) AS SIGNED) AS n_before,
           CAST(SUM(ts >= :s) AS SIGNED) AS n_after,
           CAST(SUM(ts < :s AND level IN ('ERROR', 'WARN')) AS SIGNED) AS bad_before,
           CAST(SUM(ts >= :s AND level IN ('ERROR', 'WARN')) AS SIGNED) AS bad_after,
           MIN(ts) AS first_ts
    FROM logs
    WHERE ts >= :b AND ts < :e
    GROUP BY service
"""


def rank_signals(df, before_min, after_min, min_lines=MIN_LINES, min_gap=MIN_RATE_GAP, top=TOP):
    """Signals from per-service counts (columns: service, n_before, n_after, bad_before, bad_after),
    strongest first. before_min / after_min are the minutes covered before and inside the window."""
    if df is None or df.empty or before_min <= 0 or after_min <= 0:
        return []
    d = df.copy()
    for col in ("n_before", "n_after", "bad_before", "bad_after"):
        d[col] = d[col].astype(float)
    d["rate_before"] = d["n_before"] / before_min
    d["rate_after"] = d["n_after"] / after_min
    usable = d["n_before"] >= min_lines
    d["change"] = float("nan")
    d.loc[usable, "change"] = d.loc[usable, "rate_after"] / d.loc[usable, "rate_before"] * 100 - 100

    out = []
    for i, r in d.iterrows():
        kind, strength, gap = None, 0.0, None
        if r["n_before"] == 0 and r["n_after"] >= min_lines:
            kind, strength = "LOG_STARTED", 100.0
        elif usable[i]:
            others = d.loc[usable & (d.index != i), "change"]
            gap = float(r["change"] - (others.median() if len(others) else 0.0))
            if r["n_after"] == 0:
                kind, strength = "LOG_SILENCE", 100.0
            elif gap <= -min_gap:
                kind, strength = "LOG_RATE_DROP", min(-gap, 100.0)
            elif gap >= min_gap and r["change"] >= min_gap:
                kind, strength = "LOG_RATE_SURGE", min(gap, 100.0)
        if kind:
            out.append({
                "service": str(r["service"]),
                "signal": kind,
                "strength": round(strength, 1),
                "rate_per_min_before": round(float(r["rate_before"]), 1),
                "rate_per_min_in_window": round(float(r["rate_after"]), 1),
                "rate_change_pct": None if pd.isna(r["change"]) else round(float(r["change"]), 1),
                "gap_vs_other_services_pts": None if gap is None else round(gap, 1),
                "excess_error_lines": round(float(r["bad_after"] - r["bad_before"] * after_min / before_min), 1),
            })
    out.sort(key=lambda x: (-x["strength"], x["service"]))
    return out[:top]


def service_signals(start, end, top=TOP):
    """Signals for the window [start, end), compared with the stretch of the same length just before it
    (at least MIN_BASELINE_MIN minutes, or as much as the table holds). [] when there is nothing to compare."""
    s, e = pd.Timestamp(start).to_pydatetime(), pd.Timestamp(end).to_pydatetime()
    window_min = (e - s).total_seconds() / 60
    b = s - timedelta(minutes=max(window_min, MIN_BASELINE_MIN))
    df = query_df(COUNTS_SQL, s=s, b=b, e=e)
    if df.empty:
        return []
    first = pd.to_datetime(df["first_ts"]).min().to_pydatetime()   # logs may start later than b
    return rank_signals(df, (s - first).total_seconds() / 60, window_min, top=top)


def id_sharing(df):
    """Share of request ids (columns: request_id, service) that occur under more than one service.
    1.0 (ids assumed usable) when there are no rows."""
    if df is None or df.empty:
        return 1.0
    return float((df.groupby("request_id")["service"].nunique() > 1).mean())


def request_id_sharing(start, end):
    """id_sharing() over a sample of the lines of [start, end). Near 0 means request ids are placeholders or
    belong to one service only, so "the same request" carries no information (RCAEval RE2 logs: 0)."""
    s, e = pd.Timestamp(start).to_pydatetime(), pd.Timestamp(end).to_pydatetime()
    return id_sharing(query_df(ID_SQL, s=s, e=e, n=ID_SAMPLE))


def signals_apply(evidence):
    """Signals are shown to the model and used as fallback only for logs whose request ids cannot link
    failures. Where they can, the request-based checks stay in charge and nothing here changes."""
    sharing = evidence.get("id_sharing")
    return bool(evidence.get("signals")) and (1.0 if sharing is None else float(sharing)) < IDS_SHARED_MIN
