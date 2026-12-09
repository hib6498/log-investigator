"""No-ground-truth evaluation framework, report only (no LLM, no database, no re-runs).

Reads the result CSVs of eval.run_rcaeval and prints the five dimensions D1-D5, with n on every cell.

    uv run python -m eval.eval_framework \\
        --reference eval/results/rcaeval_20261206_231326.csv \\
        --post eval/results/rcaeval_20261207_092403.csv eval/results/rcaeval_20261207_124922.csv \\
               eval/results/rcaeval_20261207_181727.csv

--reference: runs of an OLDER pipeline (before Fix 8). Shown on their own, never pooled.
--post:      runs of the current pipeline. Shown one by one and pooled (all, then per suite).

Honest labels (read these before quoting a number):
- D1 and D2 and D4 use RE2 labels (`rcaeval_signal`, the injected service). They are diagnostics on a labeled
  benchmark, not label-free. D1's labels share thresholds with the signal detector (circular by design).
- D3 here is COARSE: it checks that a lead carries a signal kind. It does not check that the cited evidence exists.
- D5 is INFERRED from `llm_errors` and `error` unless the CSV has a `fallback_reason` column.
"""
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

QUIET = ("none", "absent")  # what the logs allow: no discriminative signal for the true service


def load(path, system="baseline"):
    df = pd.read_csv(path)
    if "system" in df:
        df = df[df["system"] == system].copy()
    df["answered"] = df["status"] == "ok"
    df["has_lead_col"] = "lead_kind" in df.columns  # so pooled D3 only counts splits that carry the Fix 9b columns
    if "needs_review" not in df:
        df["needs_review"] = False
    df["needs_review"] = df["needs_review"].fillna(False).astype(bool)
    return df


def fmt(num, den):
    return f"{num}/{den} ({100 * num / den:.1f}%)" if den else f"0/0 (n/a)"


# ---------------------------------------------------------------- dimensions: each returns {column: (num, den) or str}

def d1(df):
    """Abstention correctness. Quiet cases = the logs hold no signal for the true service (labels: none / absent)."""
    q = df[df["truth_signal"].isin(QUIET)]
    safe = q[~q["answered"] | q["needs_review"]]            # abstained, or answered but flagged for review
    unflagged = q[q["answered"] & ~q["needs_review"]]       # asserted a cause on logs that carry none
    a = df[df["truth_signal"] == "answerable"]
    return {"quiet cases": len(q), "safe (abstain or flagged)": (len(safe), len(q)),
            "abstained": (int((~q["answered"]).sum()), len(q)),
            "unflagged answers": (len(unflagged), len(q)),
            "answerable: answered": (int(a["answered"].sum()), len(a))}


def d2(df):
    """Lead precision@k among answered runs. Rank = position of the true service among the per-service leads."""
    a = df[df["answered"]]
    n = len(a)
    out = {"answered": n, "top-1 (answer)": (int(a["correct"].sum()), n)}
    for k in (3, 5):
        out[f"truth in top-{k} leads"] = (int((a["signals_rank"].notna() & (a["signals_rank"] <= k)).sum()), n)
    chance = (1 / a["n_services"]).mean() if n else 0
    out["chance top-1"] = f"{100 * chance:.1f}%"
    return out


def d3(df):
    """Evidence grounding, COARSE: answered runs whose answer carries a lead_kind. Counts only runs from CSVs
    that have the Fix 9b columns (lead_kind, n_not_enriched); others are excluded, not counted as failures."""
    if "lead_kind" not in df.columns:
        return {"answered": int(df["answered"].sum()), "with lead_kind": "n/a (column absent)"}
    sub = df[df["has_lead_col"]] if "has_lead_col" in df.columns else df
    if sub.empty:
        return {"answered": int(df["answered"].sum()), "with lead_kind": "n/a (column absent)"}
    a = sub[sub["answered"]]
    return {"answered": len(a), "with lead_kind": (int(a["lead_kind"].notna().sum()), len(a)),
            "rejected as not enriched (runs)": (int((sub["n_not_enriched"] > 0).sum()), len(sub))}


def d4(df):
    """Misdirection among answered runs: named a service other than the injected one."""
    a = df[df["answered"]]
    wrong = a[~a["correct"]]
    return {"answered": len(a), "named a wrong service": (len(wrong), len(a)),
            "wrong and NOT flagged": (int((~wrong["needs_review"]).sum()), len(a)),
            "wrong and flagged": (int(wrong["needs_review"].sum()), len(a))}


def fallback_reason(row):
    if "fallback_reason" in row and isinstance(row["fallback_reason"], str) and row["fallback_reason"]:
        return row["fallback_reason"].split(":")[0]
    if row.get("llm_errors", 0) > 0:
        err = str(row.get("error") or "")
        if "longer than the context" in err or "context length" in err:
            return "llm_error:context_overflow"
        if "No JSON" in err:
            return "llm_error:cut_reply"
        return "llm_error:other"
    return "verify_failed"


def d5(df):
    fb = df[df["source"] == "rule_based_fallback"]
    out = {"runs": len(df), "fallbacks": (len(fb), len(df))}
    reasons = fb.apply(fallback_reason, axis=1) if len(fb) else pd.Series(dtype=str)
    for r in ("verify_failed", "llm_error:context_overflow", "llm_error:cut_reply", "llm_error:other"):
        out[r] = (int((reasons == r).sum()), len(fb))
    return out


DIMENSIONS = [("D1 Abstention correctness", d1), ("D2 Lead precision@k", d2), ("D3 Evidence grounding (coarse)", d3),
              ("D4 Misdirection", d4), ("D5 Fallback reasons (inferred)", d5)]


# ---------------------------------------------------------------- report

def _cell(v):
    return fmt(*v) if isinstance(v, tuple) else str(v)


def table(fn, groups):
    results = {name: fn(g) for name, g in groups.items()}
    cols = max((list(m) for m in results.values()), key=len)   # a group without the columns has fewer keys
    lines = ["| group | " + " | ".join(cols) + " |", "|" + "|".join(["---"] * (len(cols) + 1)) + "|"]
    for name, m in results.items():
        lines.append(f"| {name} | " + " | ".join(_cell(m.get(c, "n/a")) for c in cols) + " |")
    return lines


def build_report(reference, post):
    """reference, post: {label: DataFrame}. Returns markdown."""
    groups = {f"{k} (before Fix 8, reference)": v for k, v in reference.items()}
    groups.update(post)
    pooled = pd.concat(post.values(), ignore_index=True) if post else None
    if pooled is not None:
        groups["POOLED post-Fix 8"] = pooled
        for ds, g in pooled.groupby("dataset"):
            groups[f"  pooled {ds}"] = g
    out = ["# No-ground-truth evaluation framework (D1-D5)", "",
           f"Generated {datetime.now():%Y-%m-%d %H:%M}. n is shown in every cell. Reference rows are an older pipeline and are never pooled.", "",
           "D1, D2 and D4 use RE2 labels (diagnostic on a labeled benchmark). D1 labels share thresholds with the signal detector. "
           "D3 is a coarse formatting check. D5 is inferred from `llm_errors`/`error` unless the CSV has `fallback_reason`.", ""]
    for title, fn in DIMENSIONS:
        out += [f"## {title}", ""] + table(fn, groups) + [""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", nargs="*", default=[], help="result CSVs of the pipeline before Fix 8 (not pooled)")
    ap.add_argument("--post", nargs="+", required=True, help="result CSVs of the current pipeline (pooled)")
    ap.add_argument("--system", default="baseline")
    ap.add_argument("--out", default="eval/results")
    args = ap.parse_args()
    ref = {Path(p).stem: load(p, args.system) for p in args.reference}
    post = {Path(p).stem: load(p, args.system) for p in args.post}
    text = build_report(ref, post)
    print(text)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"eval_framework_{datetime.now():%Y%m%d_%H%M%S}.md"
    f.write_text(text + "\n")
    print(f"\nWrote {f}")


if __name__ == "__main__":
    main()
