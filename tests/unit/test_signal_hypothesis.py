"""Fix 3: per-service signals in the prompts and the rule-based fallback. No database, no LLM."""
import json
from types import SimpleNamespace

import pytest

from app.agent import prompts
from app.investigator import hypothesis as hyp_mod
from app.investigator.signals import SIGNAL_NOTE

SIGNALS = [
    {"service": "rec-service", "signal": "LOG_RATE_DROP", "strength": 35.0, "rate_per_min_before": 530.5,
     "rate_per_min_in_window": 176.2, "rate_change_pct": -66.8, "gap_vs_other_services_pts": -34.9,
     "excess_error_lines": 6.0},
]
GOOD = {"root_cause_service": "db-service", "root_cause_error_type": "DB_CONNECTION_FAILED",
        "explanation": "x", "propagation_path": ["db-service"], "confidence": 0.9}


class FakeLLM:
    def __init__(self):
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(GOOD)))])


@pytest.fixture
def unusable_ids(evidence):
    return {**evidence, "signals": SIGNALS, "id_sharing": 0.0}


@pytest.fixture
def usable_ids(evidence):
    return {**evidence, "signals": SIGNALS, "id_sharing": 1.0}


def prompt_of(monkeypatch, evidence):
    llm = FakeLLM()
    monkeypatch.setattr(hyp_mod, "client", llm)
    hyp_mod.generate_hypothesis("checkout is failing", evidence)
    return llm.requests[0]["messages"][0]["content"]


# ---------------------------------------------------------------- fixed pipeline prompt

def test_prompt_shows_signals_and_the_note_when_ids_are_unusable(monkeypatch, unusable_ids):
    p = prompt_of(monkeypatch, unusable_ids)
    assert "LOG_RATE_DROP" in p and "rec-service" in p
    assert SIGNAL_NOTE in p
    assert "id_sharing" not in p


def test_prompt_is_unchanged_when_ids_link_lines(monkeypatch, evidence, usable_ids):
    assert prompt_of(monkeypatch, usable_ids) == prompt_of(monkeypatch, evidence)
    assert "LOG_RATE_DROP" not in prompt_of(monkeypatch, usable_ids)


def test_prompt_is_unchanged_without_signals(monkeypatch, evidence):
    quiet = {**evidence, "signals": [], "id_sharing": 0.0}
    assert prompt_of(monkeypatch, quiet) == prompt_of(monkeypatch, evidence)


# ---------------------------------------------------------------- rule-based fallback

def test_fallback_uses_the_strongest_signal_when_ids_are_unusable(unusable_ids):
    out = hyp_mod.rule_based_hypothesis(unusable_ids)
    assert (out["root_cause_service"], out["root_cause_error_type"]) == ("rec-service", "LOG_RATE_DROP")
    assert out["source"] == "rule_based_fallback"
    assert out["propagation_path"][0] == "rec-service"
    assert len(out["propagation_path"]) == len(set(out["propagation_path"]))
    assert "530.5" in out["explanation"] and "-67%" in out["explanation"]


def test_fallback_still_uses_the_error_timeline_when_ids_link_lines(usable_ids):
    out = hyp_mod.rule_based_hypothesis(usable_ids)
    assert (out["root_cause_service"], out["root_cause_error_type"]) == ("db-service", "DB_CONNECTION_FAILED")


def test_signal_fallback_handles_a_signal_without_a_rate_change(unusable_ids):
    started = {**SIGNALS[0], "signal": "LOG_STARTED", "rate_change_pct": None}
    out = hyp_mod.rule_based_hypothesis({**unusable_ids, "signals": [started]})
    assert out["root_cause_error_type"] == "LOG_STARTED" and "%" not in out["explanation"]


# ---------------------------------------------------------------- agent prompts

def state_of(evidence):
    return {"description": "checkout is failing", "evidence": evidence, "attempts_log": [], "observations": []}


def test_compact_evidence_gets_signals_only_when_they_apply(evidence, unusable_ids, usable_ids):
    assert "signals" in prompts._compact_evidence(unusable_ids)
    assert list(prompts._compact_evidence(unusable_ids))[:2] == ["period", "signals"]
    assert "signals" not in prompts._compact_evidence(usable_ids)
    assert prompts._compact_evidence(usable_ids) == prompts._compact_evidence(evidence)


def test_agent_prompts_carry_the_note_only_when_signals_apply(evidence, unusable_ids, usable_ids):
    for build in (prompts.build_propose_prompt, lambda st: prompts.build_plan_prompt(st, {}, 3)):
        assert SIGNAL_NOTE in build(state_of(unusable_ids))
        assert "LOG_RATE_DROP" in build(state_of(unusable_ids))
        plain = build(state_of(evidence))
        assert SIGNAL_NOTE not in plain
        assert build(state_of(usable_ids)) == plain
