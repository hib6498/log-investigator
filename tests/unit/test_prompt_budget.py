"""Fix 7: the fixed pipeline keeps its prompt inside PIPELINE_PROMPT_CHARS and recovers from a full context.

Train Ticket cases (45 to 48 services) overflowed an 8192-token context: HTTP 400 "prompt is longer than the
context length" and replies cut off after a few tokens ("No JSON in LLM reply").
"""
import json
from types import SimpleNamespace

import pytest

from app.investigator import hypothesis as hyp_mod

GOOD = {
    "root_cause_service": "db-service",
    "root_cause_error_type": "DB_CONNECTION_FAILED",
    "explanation": "db-service failed first.",
    "propagation_path": ["db-service"],
    "confidence": 0.9,
}
CUT_OFF = '{\n"root_cause_service": "db-service",\n"root_cause_error_type": "DB_CONNECTION_FAILED",\n"explanation": "The db'
CONTEXT_ERROR = Exception(
    "Error code: 400 - {'error': {'message': 'the prompt is longer than the context length currently available'}}")


class SeqLLM:
    """Returns (or raises) the given items one request at a time and records every request."""

    def __init__(self, *items):
        self.items = list(items)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=item))])

    def prompts(self):
        return [r["messages"][0]["content"] for r in self.requests]


@pytest.fixture
def big_evidence(evidence, ts):
    """47 services, 40 timeline rows and 20 error groups, like a Train Ticket case."""
    evidence["services"] += [
        {"service": f"ts-svc-{i:02d}", "errors": 0, "warns": 0, "total_lines": 1000 + i,
         "first_error": None, "avg_latency_ms": None} for i in range(45)]
    evidence["timeline"] += [
        {"service": f"ts-svc-{i:02d}", "level": "WARN", "error_type": f"WARN_TYPE_{i}",
         "first_seen": ts("14:06:00"), "last_seen": ts("14:10:00"), "occurrences": 5} for i in range(40)]
    evidence["error_groups"] += [
        {"service": f"ts-svc-{i:02d}", "level": "WARN", "error_type": f"WARN_TYPE_{i}", "pattern": "x" * 150,
         "count": 5, "first_seen": ts("14:06:00"), "last_seen": ts("14:10:00")} for i in range(20)]
    return evidence


# ---- the prompt budget ---------------------------------------------------

def test_prompt_that_fits_is_unchanged(monkeypatch, evidence):
    llm = SeqLLM(json.dumps(GOOD))
    monkeypatch.setattr(hyp_mod, "client", llm)
    hyp_mod.generate_hypothesis("checkout is failing", evidence)
    expected = json.dumps(hyp_mod._clean({k: v for k, v in evidence.items() if k not in {"id_sharing", "signals"}}),
                          indent=1)
    assert expected in llm.prompts()[0]
    assert "omitted" not in llm.prompts()[0]


def test_big_evidence_is_cut_to_the_budget(monkeypatch, big_evidence):
    monkeypatch.setattr(hyp_mod.config, "PIPELINE_PROMPT_CHARS", 9000)
    llm = SeqLLM(json.dumps(GOOD))
    monkeypatch.setattr(hyp_mod, "client", llm)
    hyp_mod.generate_hypothesis("checkout is failing", big_evidence)
    prompt = llm.prompts()[0]
    assert len(prompt) <= 9000
    assert '"omitted"' in prompt
    assert "checkout is failing" in prompt


def test_cut_keeps_the_earliest_rows_and_counts_the_rest(big_evidence):
    view = hyp_mod._clean(big_evidence)
    out = hyp_mod._shrink(view, hyp_mod.EVIDENCE_LEVELS[2])
    assert out["timeline"] == view["timeline"][:15]          # head kept: the timeline is ordered by first error
    assert out["omitted"]["timeline"] == len(view["timeline"]) - 15
    assert out["omitted"]["services"] == len(view["services"]) - 12
    assert out["period"] == view["period"]                   # the window is never cut


def test_smallest_level_is_used_when_nothing_fits(monkeypatch, big_evidence):
    monkeypatch.setattr(hyp_mod.config, "PIPELINE_PROMPT_CHARS", 10)
    llm = SeqLLM(json.dumps(GOOD))
    monkeypatch.setattr(hyp_mod, "client", llm)
    assert hyp_mod.generate_hypothesis("x", big_evidence) == GOOD
    assert len(llm.requests) == 1


def test_signals_survive_the_cut(monkeypatch, big_evidence):
    big_evidence["signals"] = [{"service": "svc-x", "signal": "LOG_SILENCE", "strength": 1.0}]
    big_evidence["id_sharing"] = 0.0          # ids cannot link lines, so the signals are shown to the model
    monkeypatch.setattr(hyp_mod.config, "PIPELINE_PROMPT_CHARS", 9000)
    llm = SeqLLM(json.dumps(GOOD))
    monkeypatch.setattr(hyp_mod, "client", llm)
    hyp_mod.generate_hypothesis("x", big_evidence)
    assert "LOG_SILENCE" in llm.prompts()[0]


# ---- recovery ------------------------------------------------------------

def test_cut_off_reply_is_retried_with_a_smaller_prompt(monkeypatch, big_evidence):
    monkeypatch.setattr(hyp_mod.config, "PIPELINE_PROMPT_CHARS", 1_000_000)
    llm = SeqLLM(CUT_OFF, json.dumps(GOOD))
    monkeypatch.setattr(hyp_mod, "client", llm)
    assert hyp_mod.generate_hypothesis("x", big_evidence) == GOOD
    first, second = llm.prompts()
    assert len(second) < len(first)


def test_context_length_error_is_retried_with_a_smaller_prompt(monkeypatch, big_evidence):
    monkeypatch.setattr(hyp_mod.config, "PIPELINE_PROMPT_CHARS", 1_000_000)
    llm = SeqLLM(CONTEXT_ERROR, json.dumps(GOOD))
    monkeypatch.setattr(hyp_mod, "client", llm)
    assert hyp_mod.generate_hypothesis("x", big_evidence) == GOOD
    first, second = llm.prompts()
    assert len(second) < len(first)


def test_other_errors_are_not_retried(monkeypatch, big_evidence):
    llm = SeqLLM(RuntimeError("rate limit exceeded"))
    monkeypatch.setattr(hyp_mod, "client", llm)
    with pytest.raises(RuntimeError):
        hyp_mod.generate_hypothesis("x", big_evidence)
    assert len(llm.requests) == 1


def test_unusable_reply_is_retried_only_once(monkeypatch, big_evidence):
    llm = SeqLLM("I cannot determine the cause.")
    monkeypatch.setattr(hyp_mod, "client", llm)
    with pytest.raises(ValueError):
        hyp_mod.generate_hypothesis("x", big_evidence)
    assert len(llm.requests) == 2


def test_context_error_at_the_smallest_level_is_raised(monkeypatch, big_evidence):
    monkeypatch.setattr(hyp_mod.config, "PIPELINE_PROMPT_CHARS", 10)   # starts at the smallest level
    llm = SeqLLM(CONTEXT_ERROR)
    monkeypatch.setattr(hyp_mod, "client", llm)
    with pytest.raises(Exception, match="context length"):
        hyp_mod.generate_hypothesis("x", big_evidence)
    assert len(llm.requests) == 1
