import pandas as pd
import pytest

from app.investigator import verify as verify_mod


@pytest.fixture
def patch_db(monkeypatch):
    """Replace the timeline and the per-line query used by verify()."""
    def _patch(timeline_rows, lines, sharing=1.0, signals=(), enrichment=None):
        tl = pd.DataFrame(timeline_rows)
        monkeypatch.setattr(verify_mod, "build_timeline", lambda s, e: tl)
        # request ids link lines across services and there are no per-service signals, unless a test says otherwise
        monkeypatch.setattr(verify_mod, "request_id_sharing", lambda s, e: sharing)
        monkeypatch.setattr(verify_mod, "service_signals", lambda s, e: list(signals))
        # None = no baseline to compare with, so enrichment does not decide anything unless a test says otherwise
        monkeypatch.setattr(verify_mod, "claim_enrichment", lambda svc, et, s, e: enrichment)
        monkeypatch.setattr(
            verify_mod, "query_df",
            lambda sql, **p: pd.DataFrame(lines, columns=["request_id", "service", "error_type"]),
        )
    return _patch


def outage_lines(n=100):
    """Every failing request carries all three outage errors."""
    lines = []
    for i in range(n):
        rid = f"r{i}"
        lines += [
            (rid, "db-service", "DB_CONNECTION_FAILED"),
            (rid, "order-service", "DEPENDENCY_FAILURE"),
            (rid, "api-gateway", "TIMEOUT"),
        ]
    return lines


def hyp(service, error_type):
    return {"root_cause_service": service, "root_cause_error_type": error_type}


def test_correct_root_cause_is_verified(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines())
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["verified"] is True
    assert v["error_exists_in_window"] is True
    assert v["appeared_first"] is True
    assert v["coverage_ok"] is True
    assert v["coverage_of_failing_requests"] == 1.0


def test_downstream_symptom_is_rejected_because_it_did_not_appear_first(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines())
    v = verify_mod.verify(hyp("order-service", "DEPENDENCY_FAILURE"), ts("14:05:00"), ts("14:17:00"))
    assert v["error_exists_in_window"] is True
    assert v["appeared_first"] is False
    assert v["verified"] is False


def test_invented_error_is_rejected(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines())
    v = verify_mod.verify(hyp("cache-service", "CACHE_MISS"), ts("14:05:00"), ts("14:17:00"))
    assert v["error_exists_in_window"] is False
    assert v["appeared_first"] is False
    assert v["coverage_of_failing_requests"] == 0.0
    assert v["verified"] is False


def test_low_coverage_is_rejected_even_if_it_appeared_first(patch_db, timeline_rows, ts):
    # db-service errors appear in only 30 of 100 failing requests
    lines = []
    for i in range(100):
        rid = f"r{i}"
        lines.append((rid, "api-gateway", "TIMEOUT"))
        if i < 30:
            lines.append((rid, "db-service", "DB_CONNECTION_FAILED"))
    patch_db(timeline_rows, lines)
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["appeared_first"] is True
    assert v["coverage_of_failing_requests"] == 0.3
    assert v["coverage_ok"] is False
    assert v["verified"] is False


def test_background_noise_does_not_hide_the_real_root_cause(patch_db, timeline_rows, ts):
    # auth-service BAD_PASSWORD (2 lines) has the earliest timestamp in the fixture,
    # but is under 10% of the biggest group, so it is ignored
    patch_db(timeline_rows, outage_lines())
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["verified"] is True


def test_noise_cannot_be_verified_as_root_cause(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines())
    v = verify_mod.verify(hyp("auth-service", "BAD_PASSWORD"), ts("14:05:00"), ts("14:17:00"))
    assert v["error_exists_in_window"] is False
    assert v["verified"] is False


def test_empty_window_is_not_verified(patch_db, ts):
    patch_db(
        [], [],
    )
    # build_timeline returns an empty frame with no columns
    v = verify_mod.verify(hyp("db-service", "X"), ts("14:05:00"), ts("14:17:00"))
    assert v == {"verified": False, "reason": "no errors in window"}


def test_missing_keys_in_hypothesis_do_not_crash(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines())
    v = verify_mod.verify({}, ts("14:05:00"), ts("14:17:00"))
    assert v["verified"] is False

def test_unrelated_earlier_burst_does_not_block_the_real_root_cause(patch_db, timeline_rows, ts):
    rows = [dict(r) for r in timeline_rows]
    rows[0] = {**rows[0], "first_seen": ts("13:58:00"), "occurrences": 60}   # decoy: significant and earlier
    lines = outage_lines(100) + [(f"d{i}", "auth-service", "BAD_PASSWORD") for i in range(60)]
    patch_db(rows, lines)

    real = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("13:58:00"), ts("14:17:00"))
    decoy = verify_mod.verify(hyp("auth-service", "BAD_PASSWORD"), ts("13:58:00"), ts("14:17:00"))

    assert real["appeared_first"] is True and real["verified"] is True    # coverage 100/160
    assert decoy["verified"] is False                                     # coverage 60/160

# ---------------------------------------------------------------- per-service signals (logs without usable request ids)

def sig(service, kind, strength):
    return {"service": service, "signal": kind, "strength": strength}


def test_signal_claim_that_is_the_strongest_is_a_lead_not_a_verified_cause(patch_db, ts):
    patch_db([], [], signals=[sig("rec", "LOG_RATE_DROP", 35.0), sig("web", "LOG_RATE_SURGE", 22.0)])
    v = verify_mod.verify(hyp("rec", "LOG_RATE_DROP"), ts("14:05:00"), ts("14:17:00"))
    assert v["signal_exists_in_window"] is True and v["strongest_signal"] is True
    assert v["verified"] is False and v["unverifiable"] is True and v["reason"]
    assert v["strongest_other_signal"] == 22.0


def test_signal_claim_is_rejected_when_another_service_has_a_stronger_one(patch_db, ts):
    patch_db([], [], signals=[sig("db", "LOG_SILENCE", 100.0), sig("rec", "LOG_RATE_DROP", 35.0)])
    v = verify_mod.verify(hyp("rec", "LOG_RATE_DROP"), ts("14:05:00"), ts("14:17:00"))
    assert v["signal_exists_in_window"] is True and v["strongest_signal"] is False and v["verified"] is False
    assert v["unverifiable"] is False       # rejected: the model gets feedback and may try again


def test_invented_signal_claim_is_rejected(patch_db, ts):
    patch_db([], [], signals=[sig("rec", "LOG_RATE_DROP", 35.0)])
    v = verify_mod.verify(hyp("rec", "LOG_SILENCE"), ts("14:05:00"), ts("14:17:00"))     # right service, wrong kind
    assert v["signal_exists_in_window"] is False and v["verified"] is False and v["unverifiable"] is False
    v = verify_mod.verify(hyp("other", "LOG_RATE_DROP"), ts("14:05:00"), ts("14:17:00"))  # wrong service
    assert v["verified"] is False and v["unverifiable"] is False


def test_signal_claim_without_any_signal_is_rejected(patch_db, ts):
    patch_db([], [], signals=[])
    v = verify_mod.verify(hyp("rec", "LOG_STARTED"), ts("14:05:00"), ts("14:17:00"))
    assert v["verified"] is False and v["unverifiable"] is False


def test_error_claim_is_rejected_when_ids_are_unusable_and_another_service_has_a_stronger_signal(
        patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), sharing=0.0, signals=[sig("rec", "LOG_RATE_DROP", 35.0)])
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["appeared_first"] is True and v["coverage_ok"] is True       # the request checks alone would pass
    assert v["stronger_signal_elsewhere"] == sig("rec", "LOG_RATE_DROP", 35.0)
    assert v["verified"] is False
    assert v["request_id_sharing"] == 0.0


def test_error_claim_that_survives_is_unverifiable_when_ids_cannot_link_lines(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), sharing=0.0,
             signals=[sig("db-service", "LOG_RATE_SURGE", 60.0), sig("rec", "LOG_RATE_DROP", 35.0)])
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["stronger_signal_elsewhere"] is None
    assert v["verified"] is False and v["unverifiable"] is True and v["reason"]


def test_error_claim_is_unverifiable_when_ids_are_unusable_and_there_are_no_signals(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), sharing=0.0, signals=[])
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["stronger_signal_elsewhere"] is None and v["verified"] is False and v["unverifiable"] is True


def test_error_claim_that_fails_its_own_checks_is_rejected_not_unverifiable(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), sharing=0.0, signals=[])
    v = verify_mod.verify(hyp("api-gateway", "TIMEOUT"), ts("14:05:00"), ts("14:17:00"))   # a symptom, not first
    assert v["verified"] is False and v["unverifiable"] is False


def test_signals_are_ignored_when_request_ids_link_lines(patch_db, timeline_rows, ts, monkeypatch):
    patch_db(timeline_rows, outage_lines(), sharing=1.0)
    def boom(s, e):
        raise AssertionError("service_signals must not be queried when request ids are usable")
    monkeypatch.setattr(verify_mod, "service_signals", boom)
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["verified"] is True and v["unverifiable"] is False and "stronger_signal_elsewhere" not in v


# ---------------------------------------------------------------- enrichment (is the claimed error new?)

def enrichment(enriched, in_window=60, before=0):
    return {"in_window": in_window, "before_window": before, "expected_in_window": float(before), "excess": 0.0,
            "baseline_minutes": 12.0, "enriched": enriched}


def test_error_that_is_not_enriched_is_rejected_even_if_it_passes_the_request_checks(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), enrichment=enrichment(False, in_window=60, before=60))
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["appeared_first"] is True and v["coverage_ok"] is True       # the request checks alone would pass
    assert v["enriched"] is False and v["verified"] is False and v["unverifiable"] is False
    assert v["reason"] == verify_mod.NOT_ENRICHED_REASON
    assert v["enrichment"]["before_window"] == 60                          # the numbers go back to the model


def test_enriched_error_is_verified(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), enrichment=enrichment(True))
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["enriched"] is True and v["verified"] is True


def test_no_baseline_does_not_reject_the_claim(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), enrichment=None)
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["enriched"] is None and v["verified"] is True and "enrichment" not in v


def test_not_enriched_is_rejected_not_flagged_when_ids_are_unusable(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), sharing=0.0, enrichment=enrichment(False))
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["verified"] is False and v["unverifiable"] is False           # the model gets feedback, a lead is not made


def test_enrichment_is_not_queried_for_a_claim_that_does_not_exist(patch_db, timeline_rows, ts, monkeypatch):
    patch_db(timeline_rows, outage_lines())

    def boom(*a):
        raise AssertionError("enrichment must not be queried when the claimed error is not in the window")

    monkeypatch.setattr(verify_mod, "claim_enrichment", boom)
    v = verify_mod.verify(hyp("db-service", "NO_SUCH_ERROR"), ts("14:05:00"), ts("14:17:00"))
    assert v["error_exists_in_window"] is False and v["enriched"] is None


def test_enrichment_does_not_apply_to_signal_claims(patch_db, ts, monkeypatch):
    patch_db([], [], signals=[sig("rec", "LOG_RATE_DROP", 35.0)])

    def boom(*a):
        raise AssertionError("signals are already compared with the stretch before the window")

    monkeypatch.setattr(verify_mod, "claim_enrichment", boom)
    assert verify_mod.verify(hyp("rec", "LOG_RATE_DROP"), ts("14:05:00"), ts("14:17:00"))["unverifiable"] is True
