import pandas as pd

from ..db import query_df
from .signals import IDS_SHARED_MIN, SIGNAL_KINDS, request_id_sharing, service_signals
from .timeline import build_timeline


def _verify_signal(svc, kind, s, e):
    """A claim that a service's log rate is the cause (error_type is one of SIGNAL_KINDS): the signal must exist
    in the window and be the strongest one. There is no error line to find, so the error checks do not apply."""
    signals = service_signals(s, e)
    claimed = [x for x in signals if x["service"] == svc and x["signal"] == kind]
    strongest_other = max((x["strength"] for x in signals if x not in claimed), default=0.0)
    exists = bool(claimed)
    strongest = exists and claimed[0]["strength"] >= strongest_other
    return {
        "claim": "log_signal",
        "signal_exists_in_window": exists,
        "signal_strength": claimed[0]["strength"] if exists else 0.0,
        "strongest_other_signal": strongest_other,
        "strongest_signal": bool(strongest),
        "verified": bool(strongest),
    }


def _stronger_signal_elsewhere(svc, s, e):
    """The strongest per-service signal on ANOTHER service, when it beats the claimed service's own (0 if none)."""
    signals = service_signals(s, e)
    own = max((x["strength"] for x in signals if x["service"] == svc), default=0.0)
    rival = max((x for x in signals if x["service"] != svc), key=lambda x: x["strength"], default=None)
    if rival is not None and rival["strength"] > own:
        return {"service": rival["service"], "signal": rival["signal"], "strength": rival["strength"]}
    return None


def verify(hypothesis, start, end):
    """Check the claim against the logs themselves."""
    svc = hypothesis.get("root_cause_service")
    et = hypothesis.get("root_cause_error_type")
    s = pd.Timestamp(start).to_pydatetime()
    e = pd.Timestamp(end).to_pydatetime()

    if et in SIGNAL_KINDS:
        return _verify_signal(svc, et, s, e)

    tl = build_timeline(s, e)
    if tl.empty:
        return {"verified": False, "reason": "no errors in window"}
    # ignore low-volume background noise
    tl = tl[tl["occurrences"] >= 0.1 * tl["occurrences"].max()]

    claimed = tl[(tl["service"] == svc) & (tl["error_type"] == et)]

    # Check 1: the claimed error really occurs in the window
    check_exists = not claimed.empty

    lines = query_df("""
        SELECT request_id, service, error_type
        FROM logs
        WHERE level IN ('ERROR', 'WARN') AND ts >= :s AND ts < :e
    """, s=s, e=e)
    sig = tl[["service", "error_type"]].drop_duplicates()
    lines = lines.merge(sig, on=["service", "error_type"])
    total = lines["request_id"].nunique()
    is_claimed = (lines["service"] == svc) & (lines["error_type"] == et)
    hit_ids = set(lines.loc[is_claimed, "request_id"])

    # Check 3: it is present in most failing requests
    coverage = len(hit_ids) / total if total else 0.0
    check_coverage = coverage >= 0.5

    # Check 2: among the error groups that occur in the SAME requests as the claim, it appeared first
    # (within 1 second). An unrelated burst elsewhere in the window can no longer block the real cause.
    related = lines[lines["request_id"].isin(hit_ids)][["service", "error_type"]].drop_duplicates()
    tl_related = tl.merge(related, on=["service", "error_type"])
    check_first = bool(
        check_exists
        and not tl_related.empty
        and claimed["first_seen"].min() <= tl_related["first_seen"].min() + pd.Timedelta(seconds=1)
    )

    result = {
        "error_exists_in_window": bool(check_exists),
        "appeared_first": check_first,
        "coverage_of_failing_requests": round(float(coverage), 3),
        "coverage_ok": bool(check_coverage),
        "verified": bool(check_exists and check_first and check_coverage),
    }

    # Checks 2 and 3 rest on "the same request". When request ids cannot link lines across services (placeholders,
    # or one service per id), a claim is only compared with itself and the largest error group always passes,
    # even when it is just the caller that logs the failure. Then a service whose log rate moved clearly more than
    # the claimed service's own is a stronger lead, and the claim is rejected in its favour.
    sharing = request_id_sharing(s, e)
    result["request_id_sharing"] = round(float(sharing), 3)
    if sharing < IDS_SHARED_MIN:
        rival = _stronger_signal_elsewhere(svc, s, e)
        result["stronger_signal_elsewhere"] = rival
        result["verified"] = bool(result["verified"] and rival is None)
    return result
