"""Graph nodes and routers. Each node takes the state and returns only the keys it changes."""
import json
import time
from datetime import datetime
import pandas as pd
from langgraph.types import interrupt

from ..config import (
    AGENT_MAX_ATTEMPTS, AGENT_MAX_TOOL_CALLS, AGENT_MAX_TOTAL_TOOL_CALLS, AGENT_REVIEW_CONFIDENCE,
)
from ..investigator.enrichment import make_is_new
from ..investigator.evidence import collect_evidence
from ..investigator.hypothesis import rule_based_hypothesis
from ..investigator.pipeline import to_jsonable
from ..investigator.scope import collect_scoped
from ..investigator.verify import mark_for_review, verify
from .llm import get_structured
from .prompts import build_plan_prompt, build_propose_prompt
from .schemas import Hypothesis, NextAction
from .state import AgentState
from .tools import build_args, make_tools

PREVIEW_CHARS = 400


def _preview(observation, limit=PREVIEW_CHARS):
    """Short text summary of a tool result, shown in the trace."""
    body = {"error": observation["error"]} if observation.get("error") else observation.get("output")
    text = json.dumps(body, default=str, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit] + "..."

def _step(node, **info):
    return {"node": node, "at": datetime.now().isoformat(timespec="milliseconds"), **info}


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000)


def _llm_failure(state, node, ex):
    """Route to fallback. The reason keeps the node and the exception type, so the eval can group fallbacks by cause."""
    msg = f"{type(ex).__name__}: {ex}"
    return {
        "llm_failed": True,
        "fallback_reason": f"llm_error:{node}:{type(ex).__name__}",
        # attempts_log entries: "attempt" is an int for LLM/verify attempts and the string "fallback" for the fallback entry.
        "attempts_log": [{"attempt": state.get("attempt", 1), "error": msg}],
        "steps": [_step(node, error=msg)],
    }


def _call_key(tool_name, args):
    return (tool_name, json.dumps(args, sort_keys=True, default=str))


def _safe_verify(hypothesis, start, end):
    """verify() as a safety net that cannot throw: an exception becomes a failed verification."""
    try:
        return verify(hypothesis, start, end)
    except Exception as ex:  # malformed hypothesis, DB error...
        return {"verified": False, "error": f"{type(ex).__name__}: {ex}"}


def _tool_budget_left(state):
    """Calls left in the current attempt AND in the whole run, whichever is smaller."""
    per_attempt = AGENT_MAX_TOOL_CALLS - state.get("tool_calls_used", 0)
    total = AGENT_MAX_TOTAL_TOOL_CALLS - state.get("total_tool_calls", 0)
    return min(per_attempt, total)


# ------------------------------------------------------------------ nodes

def collect(state: AgentState) -> dict:
    """Deterministic baseline: anomaly window + services, error groups, traces, timeline.
    A time mentioned in the description ("around 9 AM") narrows the search first."""
    description, start, end = state["description"], state["start"], state["end"]
    evidence, scope = collect_scoped(collect_evidence, description, start, end)
    if evidence is None:
        result = {
            "status": "no_anomaly_found",
            "incident": description,
            "requested_range": {"start": str(start), "end": str(end)},
        }
        return {"result": to_jsonable(result), "steps": [_step("collect", note="no anomaly found")]}

    evidence = to_jsonable(evidence)
    p = evidence["period"]
    update = {
        "evidence": evidence,
        "period": p,
        "attempt": 1,
        "tool_calls_used": 0,
        "total_tool_calls": 0,
        "llm_failed": False,
        "steps": [_step("collect", note=f"anomalous period {p['start']} -> {p['end']}",
                        services=[s["service"] for s in evidence["services"]],
                        **({"scope": scope} if scope else {}))],
    }
    if scope:
        update["scope"] = to_jsonable(scope)
    return update


def plan(state: AgentState) -> dict:
    """The LLM picks the next tool (or 'finish')."""
    remaining = _tool_budget_left(state)
    if remaining <= 0:
        return {
            "next_action": {"action": "finish", "thought": "tool budget reached"},
            "llm_failed": False,
            "steps": [_step("plan", action="finish", note="tool budget reached")],
        }

    tools = make_tools(state["period"]["start"], state["period"]["end"])
    prompt = build_plan_prompt(state, tools, remaining)
    t0 = time.perf_counter()
    try:
        action = get_structured(NextAction).invoke(prompt).model_dump()
    except Exception as ex:  # quota, network, bad structured reply...
        return _llm_failure(state, "plan", ex)
    return {
        "next_action": action,
        "llm_failed": False,
        "steps": [_step("plan", action=action["action"], thought=action["thought"],
                llm_ms=_ms(t0), prompt_chars=len(prompt))],
    }


def run_tool(state: AgentState) -> dict:
    """Execute the chosen tool. Errors become observations, never exceptions."""
    action = state["next_action"]
    name = action["action"]
    args = build_args(action)
    # Duplicates are only skipped inside the CURRENT attempt: a revised attempt may re-run a call
    # (the earlier observations are still shown to the model, but it is not denied fresh evidence).
    seen = {
        _call_key(o["tool"], o["args"])
        for o in state.get("observations", [])
        if o.get("attempt") == state["attempt"]
    }

    t0 = time.perf_counter()
    output, error = None, None
    if _call_key(name, args) in seen:
        error = "duplicate call skipped; use the earlier observation"
    else:
        try:
            # Rebuilt per call on purpose: tools are cheap, stateless closures over the window,
            # and tool objects are not JSON-safe, so they cannot live in the checkpointed state.
            tools = make_tools(state["period"]["start"], state["period"]["end"])
            output = tools[name].invoke(args)
        except Exception as ex:  # bad arguments, unknown request id, DB error...
            error = f"{type(ex).__name__}: {ex}"

    observation = to_jsonable({
        "attempt": state["attempt"], "tool": name, "args": args, "output": output, "error": error,
    })
    return {
        "observations": [observation],
        # a skipped duplicate still counts, so a model that loops on it cannot stall the run
        "tool_calls_used": state.get("tool_calls_used", 0) + 1,
        "total_tool_calls": state.get("total_tool_calls", 0) + 1,
        "steps": [_step("run_tool", tool=name, args=args, error=error, tool_ms=_ms(t0),
                        preview=_preview(observation))],
    }


def propose(state: AgentState) -> dict:
    """One structured-output call: the final hypothesis."""
    prompt = build_propose_prompt(state)
    t0 = time.perf_counter()
    try:
        hyp = get_structured(Hypothesis).invoke(prompt).model_dump()
    except Exception as ex:
        return _llm_failure(state, "propose", ex)
    hyp["source"] = "llm"
    return {
        "hypothesis": hyp,
        "llm_failed": False,
        "steps": [_step("propose", service=hyp["root_cause_service"],
                        error_type=hyp["root_cause_error_type"],
                        confidence=hyp["confidence"], llm_ms=_ms(t0),
                        prompt_chars=len(prompt), hypothesis=hyp)],
    }


def verify_hypothesis(state: AgentState) -> dict:
    """The existing deterministic verifier checks the claim against the logs."""
    p = state["period"]
    ver = _safe_verify(state["hypothesis"], p["start"], p["end"])
    hyp = mark_for_review(state["hypothesis"], ver)   # an unverifiable answer becomes a flagged lead, confidence capped
    entry = {"attempt": state["attempt"], "hypothesis": hyp, "verification": ver}
    return {
        "hypothesis": hyp,
        "verification": ver,
        "attempts_log": [entry],
        "steps": [_step("verify", verified=bool(ver.get("verified")), attempt=state["attempt"],
                        verification=ver)],
    }


def revise(state: AgentState) -> dict:
    """Start another attempt: the per-attempt counter and the LLM-failure flag reset, the whole-run
    counter (total_tool_calls) does not. The rejected hypothesis is shown to the LLM via attempts_log."""
    return {
        "attempt": state["attempt"] + 1,
        "tool_calls_used": 0,
        "llm_failed": False,
        "steps": [_step("revise", note=f"starting attempt {state['attempt'] + 1}")],
    }


def _fallback_reason(state):
    if state.get("llm_failed"):
        return state.get("fallback_reason") or "llm_error"
    if (state.get("verification") or {}).get("error"):
        return "verify_error"
    if state.get("attempt", 1) >= AGENT_MAX_ATTEMPTS:
        return "verify_failed"
    return "unknown"


def _undetermined_hypothesis(error):
    """Well-formed 'could not determine' answer, used only if the rule-based fallback itself fails."""
    return {
        "root_cause_service": "unknown",
        "root_cause_error_type": "unknown",
        "explanation": f"Root cause could not be determined automatically ({error}).",
        "propagation_path": [],
        "confidence": 0.0,
        "source": "rule_based_fallback",
    }


def fallback(state: AgentState) -> dict:
    """Rule-based hypothesis, used when the LLM keeps failing verification or errors out.
    This is the error path, so it must not raise: any failure becomes an 'undetermined' answer."""
    reason = _fallback_reason(state)
    p = state["period"]
    error = None
    try:
        # The evidence is JSON-safe: timestamps are strings, some with milliseconds and some without.
        # rule_based_hypothesis() expects real timestamps, so parse each one on its own.
        evidence = dict(state["evidence"])
        evidence["timeline"] = [
            {**row, "first_seen": pd.Timestamp(row["first_seen"])} for row in evidence["timeline"]
        ]
        hyp = rule_based_hypothesis(evidence, is_new=make_is_new(p["start"], p["end"]))
    except Exception as ex:  # empty/malformed timeline, unparseable timestamp...
        error = f"{type(ex).__name__}: {ex}"
        hyp = _undetermined_hypothesis(error)

    ver = _safe_verify(hyp, p["start"], p["end"])
    hyp = mark_for_review(hyp, ver, fallback=True)
    # "attempt" is the string "fallback" here (an int for LLM/verify attempts): consumers must handle both.
    entry = {"attempt": "fallback", "reason": reason, "hypothesis": hyp, "verification": ver}
    if error:
        entry["error"] = error
    return {
        "hypothesis": hyp,
        "verification": ver,
        "fallback_reason": reason,
        "attempts_log": [entry],
        "steps": [_step("fallback", reason=reason, verified=bool(ver.get("verified")),
                        hypothesis=hyp, verification=ver, **({"error": error} if error else {}))],
    }


# ------------------------------------------------------------------ human review

def review_reasons(state) -> list:
    """Why this answer needs a human. Empty when the run did not ask for review or the answer is solid."""
    if not state.get("human_review"):
        return []
    hyp = state.get("hypothesis") or {}
    ver = state.get("verification") or {}
    reasons = []
    if hyp.get("source") == "rule_based_fallback":
        reasons.append("The answer came from the rule-based fallback, not from the model.")
    if ver.get("unverifiable"):
        reasons.append("Request ids cannot link log lines in this data, so the logs cannot confirm the answer. "
                       "It is a lead to check.")
    elif not ver.get("verified"):
        reasons.append("The answer did not pass verification against the logs.")
    conf = hyp.get("confidence")
    if (hyp.get("source") == "llm" and not ver.get("unverifiable")
            and isinstance(conf, (int, float)) and conf < AGENT_REVIEW_CONFIDENCE):
        reasons.append(f"The model's confidence is low ({conf:.0%}).")
    return reasons


def _candidates(state, limit=10):
    """Candidate causes for the reviewer: the significant timeline rows, earliest first."""
    rows = list((state.get("evidence") or {}).get("timeline") or [])
    if not rows:
        return []
    top = max((r.get("occurrences") or 0) for r in rows)
    shown = [r for r in rows if (r.get("occurrences") or 0) >= 0.1 * top] or rows
    shown.sort(key=lambda r: str(r.get("first_seen")))
    return [
        {"service": r.get("service"), "error_type": r.get("error_type"),
         "first_seen": r.get("first_seen"), "occurrences": int(r.get("occurrences") or 0)}
        for r in shown[:limit]
    ]


def _human_hypothesis(state, service, error_type, note):
    """Hypothesis for the cause the reviewer picked. The path is the chosen service plus whatever failed after it."""
    rows = _candidates(state)
    first = next((r["first_seen"] for r in rows if r["service"] == service and r["error_type"] == error_type), None)
    after = [r["service"] for r in rows if first is None or str(r["first_seen"]) >= str(first)]
    original = state["hypothesis"]
    explanation = (f"Chosen by a human reviewer instead of {original.get('root_cause_service')}/"
                   f"{original.get('root_cause_error_type')}.")
    if note:
        explanation += f" Reviewer note: {note}"
    return {
        "root_cause_service": service,
        "root_cause_error_type": error_type,
        "explanation": explanation,
        "propagation_path": list(dict.fromkeys([service, *after])),
        "confidence": 1.0,
        "source": "human_override",
    }


def await_review(state: AgentState) -> dict:
    """Pause the run (LangGraph interrupt) until a human approves the answer or picks another cause.

    On resume LangGraph runs this node again from the top and interrupt() returns the decision,
    so everything before it must be free of side effects. It is."""
    reasons = review_reasons(state)
    original, original_ver = state["hypothesis"], state["verification"]
    decision = interrupt(to_jsonable({
        "reasons": reasons,
        "hypothesis": original,
        "verification": original_ver,
        "candidates": _candidates(state),
    }))

    action = decision.get("action") if isinstance(decision, dict) else None
    if action not in ("approve", "override"):
        raise ValueError("review decision must be {'action': 'approve' | 'override', ...}")
    note = str(decision.get("note") or "").strip()[:500]

    update = {"review": {
        "action": action,
        "note": note,
        "reasons": reasons,
        "original": {
            "service": original.get("root_cause_service"),
            "error_type": original.get("root_cause_error_type"),
            "confidence": original.get("confidence"),
            "source": original.get("source"),
        },
    }}
    info = {"decision": action, "reasons": reasons}
    if note:
        info["note"] = note

    if action == "override":
        service = str(decision.get("service") or "").strip()
        error_type = str(decision.get("error_type") or "").strip()
        if not service or not error_type:
            raise ValueError("an override needs a service and an error_type")
        hyp = _human_hypothesis(state, service, error_type, note)
        # the human's claim is checked against the logs like any other claim
        ver = _safe_verify(hyp, state["period"]["start"], state["period"]["end"])
        update["hypothesis"], update["verification"] = hyp, ver
        info.update(service=service, error_type=error_type, verified=bool(ver.get("verified")), verification=ver)

    update["steps"] = [_step("review", **info)]
    return update


def finalize(state: AgentState) -> dict:
    """Assemble the same result shape as investigator.pipeline.investigate()."""
    hyp = dict(state["hypothesis"])
    hyp.setdefault("source", "llm")  # propose() and the fallback both set it already; this is only a safety net
    result = {
        "status": "ok",
        "incident": state["description"],
        "requested_range": {"start": str(state["start"]), "end": str(state["end"])},
        **state["evidence"],  # period, services, error_groups, traces, timeline
        "hypothesis": hyp,
        "verification": state["verification"],
        "attempts": state["attempts_log"],
    }
    if hyp.get("needs_review"):
        result["leads"] = state["evidence"].get("signals") or []
    if state.get("scope"):
        result["scope"] = state["scope"]
    if state.get("review"):
        result["review"] = state["review"]
    if hyp.get("source") == "rule_based_fallback":
        result["fallback_reason"] = state.get("fallback_reason", "unknown")
    return {"result": to_jsonable(result)}


# ------------------------------------------------------------------ routers

def route_after_collect(state: AgentState) -> str:
    return "end" if state.get("result") else "plan"


def route_after_plan(state: AgentState) -> str:
    if state.get("llm_failed"):
        return "fallback"
    if state["next_action"]["action"] == "finish":
        return "propose"
    return "run_tool"


def route_after_propose(state: AgentState) -> str:
    return "fallback" if state.get("llm_failed") else "verify"


def route_after_verify(state: AgentState) -> str:
    ver = state["verification"]
    if ver.get("verified") or ver.get("unverifiable"):   # unverifiable: another attempt cannot help, a human decides
        return "await_review" if review_reasons(state) else "finalize"
    # With AGENT_MAX_ATTEMPTS=3: attempt 1 -> revise, 2 -> revise, 3 -> fallback (3 LLM attempts in total).
    if state["attempt"] < AGENT_MAX_ATTEMPTS:
        return "revise"
    return "fallback"


def route_after_fallback(state: AgentState) -> str:
    return "await_review" if review_reasons(state) else "finalize"
