from .enrichment import make_is_new
from .hypothesis import generate_hypothesis, rule_based_hypothesis
from .verify import mark_for_review, verify


def find_root_cause(description, evidence):
    """LLM -> verify -> one retry with feedback -> rule-based fallback.
    Returns (hypothesis, verification, attempts_log)."""
    s, e = evidence["period"]["start"], evidence["period"]["end"]
    log = []
    feedback = None
    reason = "verify_failed"  # why the fallback ran; same vocabulary as the agent's fallback_reason

    for attempt in (1, 2):
        try:
            hyp = generate_hypothesis(description, evidence, feedback)
        except Exception as ex:  # quota, network, bad JSON...
            log.append({"attempt": attempt, "error": f"{type(ex).__name__}: {ex}"})
            reason = f"llm_error:hypothesis:{type(ex).__name__}"
            break
        ver = verify(hyp, s, e)
        log.append({"attempt": attempt, "hypothesis": hyp, "verification": ver})
        if ver.get("verified"):
            hyp["source"] = "llm"
            return hyp, ver, log
        if ver.get("unverifiable"):
            # Nothing in these logs can confirm or reject it, so a second attempt cannot help. Accept it as a lead.
            hyp = mark_for_review(hyp, ver)
            hyp["source"] = "llm"
            log[-1]["hypothesis"] = hyp
            return hyp, ver, log
        feedback = {"hypothesis": hyp, "verification": ver}

    hyp = rule_based_hypothesis(evidence, is_new=make_is_new(s, e))
    ver = verify(hyp, s, e)
    hyp = mark_for_review(hyp, ver, fallback=True)
    hyp["fallback_reason"] = reason
    log.append({"attempt": "fallback", "hypothesis": hyp, "verification": ver})
    return hyp, ver, log
