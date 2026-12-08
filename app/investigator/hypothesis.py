import json
import math

import pandas as pd

from .. import config
from ..config import LLM_MODEL
from ..llm_providers import FailoverOpenAI
from .signals import SIGNAL_NOTE, signals_apply

# Same call shape as the OpenAI client, but tries the primary provider first and fails over (llm_providers.py).
client = FailoverOpenAI()

PROMPT = """You are an experienced site reliability engineer investigating a software incident.
Use ONLY the evidence below. Do not invent services, errors or numbers.

Incident description from the user:
{description}

Evidence (JSON). The timeline is ordered by when each error first appeared:
{evidence}
{feedback}{signal_note}
Decide which single (service, error_type) is the ROOT cause: the first thing that
broke, not the downstream symptoms. Return ONLY a JSON object with these keys:
- "root_cause_service": string, exactly as it appears in the evidence
- "root_cause_error_type": string, exactly as it appears in the evidence
- "explanation": string, 2-4 sentences using numbers from the evidence
- "propagation_path": list of service names in the order the failure spread
- "confidence": number between 0 and 1
No text before or after the JSON."""


def _clean(o):
    """Make evidence JSON-safe: NaN -> None, timestamps -> strings."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    return str(o)


def _extract_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON in LLM reply: {text[:200]!r}")
    return json.loads(text[start:end + 1])


# What each prompt level keeps, richest first. Level 0 is the full evidence, formatted exactly as before, so a prompt
# that fits is unchanged. Later levels use compact JSON and cut the tail of each list (the lists are ordered by
# importance: earliest error first, noisiest service first); the cut is announced in an "omitted" entry.
EVIDENCE_LEVELS = [
    None,
    {"services": 25, "timeline": 30, "error_groups": 15, "signals": 5, "sample_traces": 1},
    {"services": 12, "timeline": 15, "error_groups": 8, "signals": 5, "sample_traces": 0},
    {"services": 6, "timeline": 8, "error_groups": 5, "signals": 3, "sample_traces": 0},
]
MAX_PARSE_RETRIES = 1   # an unusable reply is retried once, one level smaller (a cut-off reply often means a full context)


def _shrink(view, limits):
    out = dict(view)
    omitted = {}
    for key in ("services", "timeline", "error_groups", "signals"):
        rows = out.get(key)
        if isinstance(rows, list) and len(rows) > limits[key]:
            omitted[key] = len(rows) - limits[key]
            out[key] = rows[:limits[key]]
    traces = out.get("traces")
    if isinstance(traces, dict):
        samples = traces.get("sample_traces") or []
        out["traces"] = {"common_paths": (traces.get("common_paths") or [])[:3],
                         "sample_traces": samples[:limits["sample_traces"]]}
        if len(samples) > limits["sample_traces"]:
            omitted["sample_traces"] = len(samples) - limits["sample_traces"]
    if omitted:
        out["omitted"] = omitted
    return out


def _render(description, evidence, fb, use_signals, level):
    hidden = {"id_sharing"} if use_signals else {"id_sharing", "signals"}
    view = _clean({k: v for k, v in evidence.items() if k not in hidden})
    limits = EVIDENCE_LEVELS[level]
    if limits is None:
        text = json.dumps(view, indent=1)
    else:
        text = json.dumps(_shrink(view, limits), separators=(",", ":"))
    return PROMPT.format(
        description=description,
        evidence=text,
        feedback=fb,
        signal_note=f"\n{SIGNAL_NOTE}\n" if use_signals else "",
    )


def _first_level_that_fits(description, evidence, fb, use_signals):
    """The richest level whose whole prompt is within PIPELINE_PROMPT_CHARS (the smallest one if none is)."""
    last = len(EVIDENCE_LEVELS) - 1
    for level in range(last + 1):
        if level == last or len(_render(description, evidence, fb, use_signals, level)) <= config.PIPELINE_PROMPT_CHARS:
            return level


def _is_context_error(ex):
    msg = str(ex).lower()
    return "context length" in msg or "context window" in msg


def generate_hypothesis(description, evidence, feedback=None):
    fb = ""
    if feedback:
        fb = ("\nYour previous hypothesis FAILED verification against the logs:\n"
              + json.dumps(_clean(feedback), indent=2)
              + "\nReconsider and answer again.\n")
    use_signals = signals_apply(evidence)
    level = _first_level_that_fits(description, evidence, fb, use_signals)
    last = len(EVIDENCE_LEVELS) - 1
    parse_retries = 0
    while True:
        prompt = _render(description, evidence, fb, use_signals, level)
        try:
            r = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=4000,  # generous: Gemini 2.5 "thinking" tokens count against this
                response_format={"type": "json_object"},
            )
            return _extract_json(r.choices[0].message.content or "")
        except ValueError:  # no JSON, or cut-off JSON
            if level == last or parse_retries >= MAX_PARSE_RETRIES:
                raise
            parse_retries += 1
        except Exception as ex:
            if level == last or not _is_context_error(ex):
                raise
        level += 1


def _signal_hypothesis(evidence):
    """Fallback for logs whose requests cannot be followed across services: the strongest per-service signal."""
    top = evidence["signals"][0]
    svc = top["service"]
    seen = [r["service"] for r in evidence.get("timeline") or []]
    change = top.get("rate_change_pct")
    detail = f"its log rate went from {top['rate_per_min_before']}/min to {top['rate_per_min_in_window']}/min"
    if change is not None:
        detail += f" ({change:+.0f}%)"
    return {
        "root_cause_service": svc,
        "root_cause_error_type": top["signal"],
        "explanation": (
            f"{svc} shows {top['signal']} in the anomalous window: {detail}, while the other services' rates moved "
            "far less. Requests cannot be followed across services in this log, so the strongest per-service "
            "signal is used."),
        "propagation_path": [svc] + [x for x in dict.fromkeys(seen) if x != svc],
        "confidence": 0.5,
        "source": "rule_based_fallback",
    }


def rule_based_hypothesis(evidence, is_new=None):
    """No-LLM fallback: the significant error group that appeared first is the root cause
    (the strongest per-service signal instead, for logs whose requests cannot be followed).

    is_new(service, error_type) -> True / False / None (see enrichment.make_is_new): groups that are certainly not
    new, a steady background error or a one-off warning, are skipped. When every group is skipped the first
    one is kept (nothing better exists) and the caller flags the answer for review anyway."""
    if signals_apply(evidence):
        return _signal_hypothesis(evidence)
    tl = pd.DataFrame(evidence["timeline"])
    tl["first_seen"] = pd.to_datetime(tl["first_seen"])
    tl = tl[tl["occurrences"] >= 0.1 * tl["occurrences"].max()].sort_values("first_seen")
    skipped = 0
    if is_new is not None:
        for i, (_, row) in enumerate(tl.iterrows()):
            if is_new(row["service"], row["error_type"]) is not False:
                skipped = i
                break
    tl = tl.iloc[skipped:]
    first = tl.iloc[0]
    path = list(dict.fromkeys(tl["service"]))
    return {
        "root_cause_service": first["service"],
        "root_cause_error_type": first["error_type"],
        "explanation": (
            f"{first['service']} was the first service to fail with {first['error_type']} "
            f"at {first['first_seen']}, with {int(first['occurrences'])} occurrences in the "
            f"anomalous window. Other affected services failed after it."
            + (f" {skipped} earlier error group(s) were skipped: not more frequent than just before the window."
               if skipped else "")),
        "propagation_path": path,
        "confidence": 0.5,
        "source": "rule_based_fallback",
    }
