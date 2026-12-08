"""Fix 9b: the rule-based fallback does not pick a steady background error or a one-off warning as the cause.

RCAEval Sock Shop re2ss_payment_disk_3: the model's claims were rejected as not enriched, then the fallback picked the
same queue-master ProcessingException (about 58 lines a minute from the first line of the log).
"""
from app.investigator import enrichment as en
from app.investigator import hypothesis as hyp_mod
from app.investigator import reasoning


def only_new(*new):
    """is_new that says True for the named (service, error_type) pairs and False for every other one."""
    calls = []

    def is_new(svc, et):
        calls.append((svc, et))
        return (svc, et) in new

    is_new.calls = calls
    return is_new


def test_a_group_that_is_not_new_is_skipped(evidence):
    out = hyp_mod.rule_based_hypothesis(evidence, is_new=only_new(("order-service", "DEPENDENCY_FAILURE")))
    assert out["root_cause_service"] == "order-service"
    assert out["propagation_path"] == ["order-service", "api-gateway"]       # the skipped group is not on the path
    assert "1 earlier error group(s) were skipped" in out["explanation"]
    assert out["source"] == "rule_based_fallback"


def test_nothing_is_skipped_when_the_first_group_is_new(evidence):
    out = hyp_mod.rule_based_hypothesis(evidence, is_new=only_new(("db-service", "DB_CONNECTION_FAILED")))
    assert out["root_cause_service"] == "db-service" and "skipped" not in out["explanation"]


def test_groups_are_asked_in_order_and_asking_stops_at_the_first_new_one(evidence):
    is_new = only_new(("order-service", "DEPENDENCY_FAILURE"))
    hyp_mod.rule_based_hypothesis(evidence, is_new=is_new)
    assert is_new.calls == [("db-service", "DB_CONNECTION_FAILED"), ("order-service", "DEPENDENCY_FAILURE")]


def test_when_no_group_is_new_the_first_one_is_kept(evidence):
    out = hyp_mod.rule_based_hypothesis(evidence, is_new=only_new())
    assert out["root_cause_service"] == "db-service" and "skipped" not in out["explanation"]
    assert out["propagation_path"] == ["db-service", "order-service", "api-gateway"]


def test_a_group_that_cannot_be_judged_is_not_skipped(evidence):
    out = hyp_mod.rule_based_hypothesis(evidence, is_new=lambda svc, et: None)
    assert out["root_cause_service"] == "db-service"


def test_without_is_new_nothing_changes(evidence):
    assert hyp_mod.rule_based_hypothesis(evidence)["root_cause_service"] == "db-service"


def test_the_signal_path_is_not_affected(evidence):
    evidence["id_sharing"] = 0.0
    evidence["signals"] = [{"service": "rec", "signal": "LOG_SILENCE", "strength": 100.0,
                            "rate_per_min_before": 5.0, "rate_per_min_in_window": 0.0, "rate_change_pct": -100.0,
                            "gap_vs_other_services_pts": -100.0, "excess_error_lines": 0.0}]
    out = hyp_mod.rule_based_hypothesis(evidence, is_new=only_new())
    assert out["root_cause_service"] == "rec" and out["root_cause_error_type"] == "LOG_SILENCE"


# ---- make_is_new ------------------------------------------------------------

def test_make_is_new_follows_the_enrichment_verdict(monkeypatch):
    seen = []

    def fake(svc, et, s, e):
        seen.append((svc, et, s, e))
        return {"enriched": svc == "db-service"}

    monkeypatch.setattr(en, "claim_enrichment", fake)
    is_new = en.make_is_new("S", "E")
    assert is_new("db-service", "X") is True and is_new("other", "X") is False
    assert seen[0] == ("db-service", "X", "S", "E")


def test_make_is_new_is_none_when_nothing_can_be_judged_or_the_query_fails(monkeypatch):
    monkeypatch.setattr(en, "claim_enrichment", lambda *a: None)
    assert en.make_is_new("S", "E")("a", "b") is None

    def boom(*a):
        raise RuntimeError("database gone")

    monkeypatch.setattr(en, "claim_enrichment", boom)
    assert en.make_is_new("S", "E")("a", "b") is None            # the fallback must not raise


# ---- wiring ------------------------------------------------------------------

def test_the_fallback_in_the_retry_loop_asks_about_the_investigated_window(monkeypatch, evidence):
    captured = {}

    def fake_rule_based(ev, is_new=None):
        captured["is_new"] = is_new
        return {"root_cause_service": "x", "root_cause_error_type": "Y", "explanation": "", "propagation_path": [],
                "confidence": 0.5, "source": "rule_based_fallback"}

    made = []
    monkeypatch.setattr(reasoning, "generate_hypothesis", lambda *a, **k: (_ for _ in ()).throw(ValueError("no JSON")))
    monkeypatch.setattr(reasoning, "rule_based_hypothesis", fake_rule_based)
    monkeypatch.setattr(reasoning, "make_is_new", lambda s, e: made.append((s, e)) or "IS_NEW")
    monkeypatch.setattr(reasoning, "verify", lambda h, s, e: {"verified": False, "unverifiable": False})
    reasoning.find_root_cause("x", evidence)
    assert captured["is_new"] == "IS_NEW"
    assert made == [(evidence["period"]["start"], evidence["period"]["end"])]
