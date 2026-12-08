"""Fix 8: when request ids cannot link lines, an answer is a lead for a human, not a verified root cause.

RCAEval RE2 (Online Boutique, Sock Shop, Train Ticket): "request ids 0 read from the lines". On the 54 held-out cases
20 of the 21 verified answers were wrong, and the model's confidence was 0.95 to 1.0 on all of them.
"""
import pandas as pd
import pytest

from app.investigator import pipeline, reasoning
from app.investigator import verify as verify_mod
from app.investigator.report import to_markdown
from eval.rcaeval_signal import review_section

LEAD = {"root_cause_service": "ts-a", "root_cause_error_type": "LOG_RATE_SURGE",
        "explanation": "x", "propagation_path": ["ts-a"], "confidence": 0.95}
UNVERIFIABLE = {"verified": False, "unverifiable": True, "reason": "cannot be confirmed"}
REJECTED = {"verified": False, "unverifiable": False}


# ---- mark_for_review -----------------------------------------------------

def test_unverifiable_answer_is_flagged_and_its_confidence_capped():
    out = verify_mod.mark_for_review(LEAD, UNVERIFIABLE)
    assert out["needs_review"] is True
    assert out["confidence"] == 0.3
    assert out["review_reason"] == "cannot be confirmed"
    assert LEAD["confidence"] == 0.95 and "needs_review" not in LEAD     # the input is not changed


def test_a_confidence_below_the_cap_is_kept():
    assert verify_mod.mark_for_review({**LEAD, "confidence": 0.1}, UNVERIFIABLE)["confidence"] == 0.1


def test_a_missing_or_odd_confidence_gets_the_cap():
    assert verify_mod.mark_for_review({**LEAD, "confidence": None}, UNVERIFIABLE)["confidence"] == 0.3
    assert verify_mod.mark_for_review({k: v for k, v in LEAD.items() if k != "confidence"},
                                      UNVERIFIABLE)["confidence"] == 0.3


@pytest.mark.parametrize("ver", [{"verified": True}, REJECTED, {"verified": False}])
def test_verified_or_rejected_answers_are_returned_untouched(ver):
    assert verify_mod.mark_for_review(LEAD, ver) is LEAD


def test_a_fallback_answer_that_failed_verification_is_flagged_too():
    fb = {**LEAD, "source": "rule_based_fallback", "confidence": 0.5}
    out = verify_mod.mark_for_review(fb, REJECTED, fallback=True)
    assert out["needs_review"] is True and out["confidence"] == 0.3
    assert out["review_reason"] == verify_mod.FALLBACK_REVIEW_REASON


def test_a_verified_fallback_answer_is_not_flagged():
    fb = {**LEAD, "source": "rule_based_fallback"}
    assert verify_mod.mark_for_review(fb, {"verified": True}, fallback=True) is fb


def test_a_rejected_answer_that_is_not_the_fallback_is_not_flagged():
    assert verify_mod.mark_for_review(LEAD, REJECTED) is LEAD


def test_the_cap_follows_the_setting(monkeypatch):
    monkeypatch.setattr(verify_mod.config, "UNVERIFIABLE_CONFIDENCE_CAP", 0.2)
    assert verify_mod.mark_for_review(LEAD, UNVERIFIABLE)["confidence"] == 0.2


# ---- the retry loop ------------------------------------------------------

@pytest.fixture
def stub(monkeypatch, evidence):
    calls = {"generate": 0}

    def install(verdicts, fallback_hyp=None):
        verdicts = list(verdicts)

        def fake_generate(description, ev, feedback=None):
            calls["generate"] += 1
            return dict(LEAD)

        monkeypatch.setattr(reasoning, "generate_hypothesis", fake_generate)
        monkeypatch.setattr(reasoning, "verify", lambda h, s, e: verdicts.pop(0))
        if fallback_hyp is not None:
            monkeypatch.setattr(reasoning, "rule_based_hypothesis", lambda ev, **kw: dict(fallback_hyp))
        return calls

    return install


def test_an_unverifiable_answer_is_accepted_at_once_without_a_second_model_call(stub, evidence):
    calls = stub([UNVERIFIABLE])
    hyp, ver, log = reasoning.find_root_cause("x", evidence)
    assert calls["generate"] == 1
    assert hyp["needs_review"] is True and hyp["confidence"] == 0.3 and hyp["source"] == "llm"
    assert ver["unverifiable"] is True
    assert len(log) == 1 and log[0]["hypothesis"]["needs_review"] is True


def test_a_rejected_answer_still_gets_a_second_attempt(stub, evidence):
    calls = stub([REJECTED, UNVERIFIABLE])
    hyp, ver, log = reasoning.find_root_cause("x", evidence)
    assert calls["generate"] == 2 and hyp["needs_review"] is True


def test_the_fallback_lead_is_flagged_too(stub, evidence):
    fb = {**LEAD, "source": "rule_based_fallback", "confidence": 0.5}
    stub([REJECTED, REJECTED, UNVERIFIABLE], fallback_hyp=fb)
    hyp, ver, log = reasoning.find_root_cause("x", evidence)
    assert hyp["source"] == "rule_based_fallback" and hyp["needs_review"] is True and hyp["confidence"] == 0.3
    assert log[-1]["attempt"] == "fallback" and log[-1]["hypothesis"]["needs_review"] is True


def test_a_fallback_that_fails_verification_is_flagged(stub, evidence):
    fb = {**LEAD, "source": "rule_based_fallback", "confidence": 0.5}
    stub([REJECTED, REJECTED, REJECTED], fallback_hyp=fb)
    hyp, ver, log = reasoning.find_root_cause("x", evidence)
    assert hyp["source"] == "rule_based_fallback" and hyp["needs_review"] is True
    assert ver["verified"] is False and ver["unverifiable"] is False


# ---- result and report ---------------------------------------------------

def test_the_result_carries_the_leads(monkeypatch, evidence):
    evidence["signals"] = [{"service": "ts-a", "signal": "LOG_RATE_SURGE", "strength": 40.0}]
    flagged = verify_mod.mark_for_review(LEAD, UNVERIFIABLE)
    monkeypatch.setattr(pipeline, "collect_evidence", lambda s, e: evidence)
    monkeypatch.setattr(pipeline, "find_root_cause", lambda d, ev: (flagged, UNVERIFIABLE, []))
    out = pipeline.investigate("x", pd.Timestamp("2026-10-01"), pd.Timestamp("2026-10-02"))
    assert out["hypothesis"]["needs_review"] is True
    assert out["leads"] == evidence["signals"]


def test_no_leads_for_a_verified_answer(monkeypatch, evidence):
    monkeypatch.setattr(pipeline, "collect_evidence", lambda s, e: evidence)
    monkeypatch.setattr(pipeline, "find_root_cause", lambda d, ev: (dict(LEAD), {"verified": True}, []))
    out = pipeline.investigate("x", pd.Timestamp("2026-10-01"), pd.Timestamp("2026-10-02"))
    assert "leads" not in out


def test_the_report_says_human_review_is_needed(evidence):
    result = {
        "status": "ok", "incident": "x", "requested_range": {"start": "a", "end": "b"}, **evidence,
        "hypothesis": {**LEAD, "needs_review": True, "source": "llm"},
        "verification": UNVERIFIABLE,
        "leads": [{"service": "ts-a", "signal": "LOG_RATE_SURGE", "strength": 40.0}],
        "attempts": [],
    }
    md = to_markdown(result)
    assert "Needs human review" in md and "Verified: True" not in md
    assert "Lead: ts-a LOG_RATE_SURGE" in md


# ---- eval summary --------------------------------------------------------

def test_review_section_separates_leads_from_confident_answers():
    df = pd.DataFrame({
        "system": ["baseline"] * 5,
        "status": ["ok", "ok", "ok", "ok", "no_anomaly_found"],
        "correct": [True, False, True, False, False],
        "verified": [False, False, True, False, False],
        "needs_review": [True, True, False, False, False],
    })
    text = "\n".join(review_section(df, ["baseline"]))
    # 4 answered; 2 flagged with 1 correct lead; 1 verified and correct; 1 unflagged wrong
    assert "| baseline | 4 | 2 | 1/2 | 1/1 | 1 |" in text


def test_review_section_is_empty_for_results_from_before_the_flag_existed():
    df = pd.DataFrame({"system": ["baseline"], "status": ["ok"], "correct": [False], "verified": [True]})
    assert review_section(df, ["baseline"]) == []


def test_review_section_reports_enrichment_rejections_and_lead_strength():
    df = pd.DataFrame({
        "system": ["baseline"] * 5,
        "status": ["ok", "ok", "ok", "ok", "no_anomaly_found"],
        "correct": [True, False, False, True, False],
        "verified": [False] * 5,
        "needs_review": [True, True, True, True, False],
        "n_not_enriched": [1, 2, 0, 0, 0],
        "lead_kind": ["LOG_RATE_SURGE", "LOG_RATE_SURGE", "LOG_STARTED", "LOG_STARTED", None],
        "lead_strength": [100.0, 20.0, 100.0, 100.0, None],
    })
    text = "\n".join(review_section(df, ["baseline"]))
    assert "3 attempts in 2 runs" in text
    assert "| LOG_RATE_SURGE | 2 | 1 | 100 | 20 |" in text
    assert "| LOG_STARTED | 2 | 1 | 100 | 100 |" in text
