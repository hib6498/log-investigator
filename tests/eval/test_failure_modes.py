"""Failure-mode regression suite: EXPECTED BEHAVIORS, not expected answers.

The scenarios live in eval/failure_modes.py. A scripted model always claims the trap (a background error, a startup
warning, a symptom, a decoy) and the real verifier, enrichment check, signals and fallback decide what happens.
No LLM, no Faker. The database tests need a real MariaDB (like tests/integration):

    INTEGRATION_DB_URL=mysql+pymysql://loguser:logpass@127.0.0.1:3306/logsdb uv run pytest tests/eval -m integration

They write rows dated 2001-02-03 and delete exactly those rows (the logs table is NOT emptied, so logsdb_rcaeval
is not needed). Two tests are marked xfail(strict): they document KNOWN GAPS; if one starts passing, the strict
marker fails the run so that the marker is removed and the gap is closed on purpose.

Invariants asserted everywhere: an answer the logs cannot confirm is flagged for review, its confidence is capped at
UNVERIFIABLE_CONFIDENCE_CAP, and the trap is never both named and left unflagged.
"""
import json
from types import SimpleNamespace

import pytest

from app import config
from eval.failure_modes import FAILURE_MODES, run

db = pytest.mark.integration


@pytest.fixture(scope="module")
def engine():
    from sqlalchemy import text

    from app.db import engine as eng
    try:
        with eng.connect() as c:
            c.execute(text("SELECT 1"))
    except Exception as ex:  # pragma: no cover
        pytest.skip(f"database not reachable: {ex}")
    return eng


@pytest.fixture
def go(engine):
    """go(scenario, claim_label) -> the pipeline result (rows are seeded and removed around the call)."""
    return lambda name, label: run(engine, FAILURE_MODES[name], label)


def final(res):
    return res["hypothesis"], res["verification"]


def first_verification(res):
    return res["attempts"][0]["verification"]


def assert_flagged_and_capped(res):
    h, v = final(res)
    assert not v.get("verified"), "an answer the logs cannot confirm must never be 'verified'"
    assert h.get("needs_review") is True
    assert h["confidence"] <= config.UNVERIFIABLE_CONFIDENCE_CAP


def lead_services(res):
    return [x["service"] for x in res.get("leads") or []]


# ---- background_error_constant: the enrichment check -------------------------------------------------------

@db
def test_constant_background_error_is_not_enriched_and_not_verified(go):
    mode = FAILURE_MODES["background_error_constant"]
    res = go("background_error_constant", "trap")
    assert res["status"] == "ok"
    v1 = first_verification(res)
    assert v1["enriched"] is False and not v1["verified"]          # it was there before the window: not new
    h, _ = final(res)
    if h["root_cause_service"] == mode.meta["trap_service"]:       # naming it is allowed only as a flagged lead
        assert h["needs_review"]
    assert_flagged_and_capped(res)


# ---- startup_warning_only ---------------------------------------------------------------------------------

@db
def test_startup_warning_is_flagged_and_never_verified(go):
    res = go("startup_warning_only", "trap")
    assert res["status"] == "ok"
    assert_flagged_and_capped(res)


@db
@pytest.mark.xfail(strict=True, reason="KNOWN GAP (Fix 14): a window that starts with the log has no stretch before it, "
                   "so the enrichment check cannot judge; the fallback names the warning as a flagged lead.")
def test_startup_warning_is_not_named_as_the_cause(go):
    mode = FAILURE_MODES["startup_warning_only"]
    res = go("startup_warning_only", "trap")
    h, _ = final(res)
    assert h["root_cause_service"] != mode.meta["trap_service"]


# ---- silent_service_rate_drop / restart_with_banners: the leads path --------------------------------------

@db
def test_symptom_is_rejected_and_silent_service_is_the_top_lead(go):
    mode = FAILURE_MODES["silent_service_rate_drop"]
    res = go("silent_service_rate_drop", "symptom")
    assert not first_verification(res)["verified"]                  # the caller that logs the failure is not the cause
    assert_flagged_and_capped(res)
    top = res["leads"][0]
    assert top["service"] == mode.meta["planted_service"]
    assert top["signal"] in mode.meta["planted_kinds"]
    assert top["rate_per_min_in_window"] < top["rate_per_min_before"]  # the evidence behind the lead is in the lead


@db
@pytest.mark.parametrize("label", ["surge", "symptom"])
def test_restart_is_the_top_lead_and_a_load_surge_does_not_beat_it(go, label):
    mode = FAILURE_MODES["restart_with_banners"]
    res = go("restart_with_banners", label)
    assert not first_verification(res)["verified"]
    assert_flagged_and_capped(res)
    leads = res["leads"]
    assert (leads[0]["service"], leads[0]["signal"]) == (mode.meta["planted_service"], "LOG_STARTED")
    surge = [i for i, x in enumerate(leads) if x["signal"] == "LOG_RATE_SURGE"]
    assert surge and surge[0] > 0                                   # a surge is listed, but below the restart


# ---- idless_no_signal: the id-less verifier invariant ------------------------------------------------------

@db
def test_idless_logs_without_a_signal_are_never_verified(go):
    res = go("idless_no_signal", "claim")
    assert res["status"] == "ok" and res["id_sharing"] < 0.1
    assert_flagged_and_capped(res)
    assert not res.get("signals")                                   # nothing in the rates backs it: a bare lead


# ---- noisy_baseline_red_herring: shared ids -----------------------------------------------------------------

@db
def test_true_cause_is_verified_when_ids_are_shared(go):               # positive control: the guards do not reject everything
    mode = FAILURE_MODES["noisy_baseline_red_herring"]
    res = go("noisy_baseline_red_herring", "truth")
    h, v = final(res)
    assert res["id_sharing"] > 0.5
    assert h["root_cause_service"] == mode.meta["truth_service"] and v["verified"] and not h.get("needs_review")


@db
def test_smaller_decoy_is_not_verified(go):
    mode = FAILURE_MODES["noisy_baseline_red_herring"]
    res = go("noisy_baseline_red_herring", "decoy")
    h, v = final(res)
    assert not first_verification(res)["verified"]
    assert not (h["root_cause_service"] == mode.meta["decoy_service"] and v["verified"])


@db
@pytest.mark.xfail(strict=True, reason="KNOWN GAP: on shared ids the verifier decides by volume (coverage >= 0.5 of failing "
                   "requests); an unrelated warning on more requests than the incident is verified and the true cause is rejected.")
def test_louder_decoy_is_not_verified(go):
    mode = FAILURE_MODES["decoy_louder_than_incident"]
    res = go("decoy_louder_than_incident", "decoy")
    h, v = final(res)
    assert not (h["root_cause_service"] == mode.meta["decoy_service"] and v["verified"])


# ---- llm_context_overflow: no database ---------------------------------------------------------------------

class LimitedContextLLM:
    """Raises the Ollama 'context length' error for prompts over `limit` characters, answers otherwise."""

    def __init__(self, limit, answer):
        self.limit, self.answer, self.prompts = limit, answer, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        prompt = kw["messages"][0]["content"]
        self.prompts.append(prompt)
        if len(prompt) > self.limit:
            raise Exception("Error code: 400 - {'error': {'message': 'the prompt is longer than the context length "
                            "currently available to the model'}}")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.answer)))])


def test_context_overflow_recovers_with_a_smaller_prompt_and_no_llm_error(monkeypatch, evidence, ts):
    from app.investigator import hypothesis as hyp_mod
    from app.investigator import reasoning

    for i in range(45):   # a Train Ticket-sized evidence dict
        evidence["services"].append({"service": f"svc-{i:02d}", "errors": 0, "warns": 0, "total_lines": 1000,
                                     "first_error": None, "avg_latency_ms": None})
        evidence["timeline"].append({"service": f"svc-{i:02d}", "level": "WARN", "error_type": f"WARN_{i}",
                                     "first_seen": ts("14:06:00"), "last_seen": ts("14:10:00"), "occurrences": 5})
    answer = {"root_cause_service": "db-service", "root_cause_error_type": "DB_CONNECTION_FAILED",
              "explanation": "x", "propagation_path": ["db-service"], "confidence": 0.9}
    llm = LimitedContextLLM(limit=6000, answer=answer)
    monkeypatch.setattr(hyp_mod, "client", llm)
    monkeypatch.setattr(hyp_mod.config, "PIPELINE_PROMPT_CHARS", 1_000_000)   # the budget does not pre-empt the overflow
    monkeypatch.setattr(reasoning, "verify", lambda h, s, e: {"verified": True})

    hyp, ver, log = reasoning.find_root_cause("desc", evidence)

    assert len(llm.prompts) >= 2 and len(llm.prompts[-1]) < len(llm.prompts[0])   # the retry used a smaller prompt
    assert len(llm.prompts[-1]) <= 6000
    assert hyp["source"] == "llm" and "fallback_reason" not in hyp
    assert not [a for a in log if "error" in a]                                  # 0 llm_errors
