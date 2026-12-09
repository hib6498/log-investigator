"""Diagnosis only, no assertions: what does the real pipeline do on each failure-mode scenario?

    uv run python -m eval.failure_mode_probe [--only NAME]

Needs the MariaDB `logs` table (DB_URL as usual). It writes rows dated 2001-02-03 and deletes exactly those rows;
it does not empty the table, so the normal database is fine. No LLM is called: the model is a scripted claim.
"""
import argparse

from app.db import engine

from .failure_modes import FAILURE_MODES, run


def summarize(res):
    if res.get("status") != "ok":
        return {"status": res.get("status")}
    h, v = res["hypothesis"], res["verification"]
    attempts = res.get("attempts") or []
    return {
        "answer": f"{h.get('root_cause_service')} / {h.get('root_cause_error_type')}",
        "source": h.get("source"), "confidence": h.get("confidence"), "needs_review": bool(h.get("needs_review")),
        "fallback_reason": h.get("fallback_reason"),
        "verified": v.get("verified"), "unverifiable": v.get("unverifiable"),
        "window": f"{res['period']['start']} .. {res['period']['end']}",
        "id_sharing": res.get("id_sharing"),
        "attempts": [{"attempt": a.get("attempt"),
                      "claim": ((a.get("hypothesis") or {}).get("root_cause_service"),
                                (a.get("hypothesis") or {}).get("root_cause_error_type")),
                      "verified": (a.get("verification") or {}).get("verified"),
                      "enriched": (a.get("verification") or {}).get("enriched"),
                      "coverage": (a.get("verification") or {}).get("coverage_of_failing_requests"),
                      "rival": (a.get("verification") or {}).get("stronger_signal_elsewhere"),
                      "error": a.get("error")} for a in attempts],
        "leads": [(x["service"], x["signal"], x["strength"]) for x in (res.get("leads") or [])],
        "signals": [(x["service"], x["signal"], x["strength"]) for x in (res.get("signals") or [])],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    args = ap.parse_args()
    for name, mode in FAILURE_MODES.items():
        if args.only and name != args.only:
            continue
        for label in mode.claims:
            print(f"\n=== {name} | scripted claim '{label}' = {mode.claims[label]}\n    expected: {mode.expected}")
            for k, v in summarize(run(engine, mode, label)).items():
                print(f"    {k}: {v}")


if __name__ == "__main__":
    main()
