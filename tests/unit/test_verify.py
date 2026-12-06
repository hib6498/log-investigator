import pandas as pd
import pytest

from app.investigator import verify as verify_mod


@pytest.fixture
def patch_db(monkeypatch):
    """Replace the timeline and the per-line query used by verify()."""
    def _patch(timeline_rows, lines, sharing=1.0, signals=()):
        tl = pd.DataFrame(timeline_rows)
        monkeypatch.setattr(verify_mod, "build_timeline", lambda s, e: tl)
        # request ids link lines across services and there are no per-service signals, unless a test says otherwise
        monkeypatch.setattr(verify_mod, "request_id_sharing", lambda s, e: sharing)
        monkeypatch.setattr(verify_mod, "service_signals", lambda s, e: list(signals))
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


def test_signal_claim_is_verified_when_it_is_the_strongest(patch_db, ts):
    patch_db([], [], signals=[sig("rec", "LOG_RATE_DROP", 35.0), sig("web", "LOG_RATE_SURGE", 22.0)])
    v = verify_mod.verify(hyp("rec", "LOG_RATE_DROP"), ts("14:05:00"), ts("14:17:00"))
    assert v["signal_exists_in_window"] is True and v["strongest_signal"] is True and v["verified"] is True
    assert v["strongest_other_signal"] == 22.0


def test_signal_claim_is_rejected_when_another_service_has_a_stronger_one(patch_db, ts):
    patch_db([], [], signals=[sig("db", "LOG_SILENCE", 100.0), sig("rec", "LOG_RATE_DROP", 35.0)])
    v = verify_mod.verify(hyp("rec", "LOG_RATE_DROP"), ts("14:05:00"), ts("14:17:00"))
    assert v["signal_exists_in_window"] is True and v["strongest_signal"] is False and v["verified"] is False


def test_invented_signal_claim_is_rejected(patch_db, ts):
    patch_db([], [], signals=[sig("rec", "LOG_RATE_DROP", 35.0)])
    v = verify_mod.verify(hyp("rec", "LOG_SILENCE"), ts("14:05:00"), ts("14:17:00"))     # right service, wrong kind
    assert v["signal_exists_in_window"] is False and v["verified"] is False
    v = verify_mod.verify(hyp("other", "LOG_RATE_DROP"), ts("14:05:00"), ts("14:17:00"))  # wrong service
    assert v["verified"] is False


def test_signal_claim_without_any_signal_is_rejected(patch_db, ts):
    patch_db([], [], signals=[])
    assert verify_mod.verify(hyp("rec", "LOG_STARTED"), ts("14:05:00"), ts("14:17:00"))["verified"] is False


def test_error_claim_is_rejected_when_ids_are_unusable_and_another_service_has_a_stronger_signal(
        patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), sharing=0.0, signals=[sig("rec", "LOG_RATE_DROP", 35.0)])
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["appeared_first"] is True and v["coverage_ok"] is True       # the request checks alone would pass
    assert v["stronger_signal_elsewhere"] == sig("rec", "LOG_RATE_DROP", 35.0)
    assert v["verified"] is False
    assert v["request_id_sharing"] == 0.0


def test_error_claim_survives_when_the_claimed_service_holds_the_strongest_signal(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), sharing=0.0,
             signals=[sig("db-service", "LOG_RATE_SURGE", 60.0), sig("rec", "LOG_RATE_DROP", 35.0)])
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["stronger_signal_elsewhere"] is None and v["verified"] is True


def test_error_claim_is_verified_when_ids_are_unusable_and_there_are_no_signals(patch_db, timeline_rows, ts):
    patch_db(timeline_rows, outage_lines(), sharing=0.0, signals=[])
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["stronger_signal_elsewhere"] is None and v["verified"] is True


def test_signals_are_ignored_when_request_ids_link_lines(patch_db, timeline_rows, ts, monkeypatch):
    patch_db(timeline_rows, outage_lines(), sharing=1.0)
    def boom(s, e):
        raise AssertionError("service_signals must not be queried when request ids are usable")
    monkeypatch.setattr(verify_mod, "service_signals", boom)
    v = verify_mod.verify(hyp("db-service", "DB_CONNECTION_FAILED"), ts("14:05:00"), ts("14:17:00"))
    assert v["verified"] is True and "stronger_signal_elsewhere" not in v
