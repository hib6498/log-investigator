"""What can the logs of an RCAEval case tell? Harness-side analysis, not used by the investigator.

The RE2 logs of many cases hold nothing about the injected fault: every line is INFO, rates do not move, or
the true service logged nothing. A score of 0% on such cases says nothing about the investigator, so the
evaluation reports how many cases are answerable from the logs at all, and how the systems do on those.

For each case the loaded `logs` table is split at the injection time and compared per service:

  absent      no container maps to the true service
  answerable  the true service shows at least one of
                errors  at least MIN_EXCESS_BAD more ERROR/WARN lines after injection than its own
                        before-rate predicts
                rate    its log rate changed by at least MIN_RATE_GAP percentage points more (or less)
                        than the median change of the other services (a system-wide drop is not a signal)
                new     it logged nothing before the injection and at least MIN_LINES lines after
  none        loaded, but none of the above

This only looks at counts and the injection time. It uses no ground truth beyond the service name, and
nothing here feeds back into the pipeline. The thresholds are judgment calls: change them and the
"answerable" share changes, which is why they are printed in the summary.
"""
import pandas as pd

MIN_LINES = 30          # a service needs this many lines before the injection to have a usable rate
MIN_RATE_GAP = 20.0     # percentage points away from the median change of the other services
MIN_EXCESS_BAD = 5      # extra ERROR/WARN lines after injection, beyond the before-rate

SIGNAL_COLUMNS = ["truth_signal", "truth_signal_why", "truth_bad_excess", "truth_rate_change", "truth_rate_gap"]
# rank of the true service among the investigator's service signals: in the window the detector chose
# (signals_rank), and in the window that starts at the injection time (oracle_rank; oracle_n = how many signals)
RANK_COLUMNS = ["signals_rank", "oracle_rank", "oracle_n"]

# one row per (service, before/after injection); `inject` is a naive UTC datetime like `ts`
COUNTS_SQL = """
    SELECT service,
           (ts >= :inject) AS is_after,
           COUNT(*) AS n,
           SUM(level IN ('ERROR', 'WARN')) AS bad
    FROM logs
    GROUP BY service, is_after
"""


def signal_profile(counts, truth, before_min, after_min,
                   min_lines=MIN_LINES, min_gap=MIN_RATE_GAP, min_bad=MIN_EXCESS_BAD):
    """Classify one case from per-service counts (columns: service, is_after, n, bad).

    before_min / after_min are the minutes of logs before and after the injection, so cases with a short
    "after" part (3 minutes in checkoutservice_cpu_2) are compared by rate, not by count.
    """
    out = {"truth_signal": "absent", "truth_signal_why": "", "truth_bad_excess": None,
           "truth_rate_change": None, "truth_rate_gap": None}
    if counts is None or counts.empty or truth not in set(counts["service"]):
        return out
    out["truth_signal"] = "none"
    if before_min <= 0 or after_min <= 0:
        return out

    c = counts.assign(is_after=counts["is_after"].astype(int),
                      n=counts["n"].astype(float), bad=counts["bad"].astype(float))

    def pivot(col):
        t = c.pivot_table(index="service", columns="is_after", values=col, aggfunc="sum", fill_value=0.0)
        for side in (0, 1):
            if side not in t.columns:
                t[side] = 0.0
        return t

    n, bad = pivot("n"), pivot("bad")
    why = []

    excess = float(bad.loc[truth, 1] - bad.loc[truth, 0] * after_min / before_min)
    out["truth_bad_excess"] = round(excess, 1)
    if excess >= min_bad:
        why.append("errors")

    def change(service):  # percent change of the per-minute rate
        return (n.loc[service, 1] / after_min) / (n.loc[service, 0] / before_min) * 100 - 100

    before, after = float(n.loc[truth, 0]), float(n.loc[truth, 1])
    if before == 0 and after >= min_lines:
        why.append("new")
    elif before >= min_lines:
        truth_change = float(change(truth))
        others = [float(change(s)) for s in n.index if s != truth and n.loc[s, 0] >= min_lines]
        gap = truth_change - (float(pd.Series(others).median()) if others else 0.0)
        out["truth_rate_change"] = round(truth_change, 1)
        out["truth_rate_gap"] = round(gap, 1)
        if abs(gap) >= min_gap:
            why.append("rate")

    if why:
        out["truth_signal"] = "answerable"
        out["truth_signal_why"] = "+".join(why)
    return out


# ------------------------------------------------------------------ summary sections

def _pct(s):
    return round(100 * s.astype(bool).mean(), 1)


def _md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def signal_sections(df, systems):
    """Markdown lines: what the logs allow, answered vs abstained, and the answerable subset.
    Empty when the results have no signal columns (a run made before they existed)."""
    if "truth_signal" not in df.columns or df["truth_signal"].isna().all():
        return []

    cases = df.drop_duplicates("case")
    counts = cases["truth_signal"].value_counts()
    rows = [[k, int(counts.get(k, 0)), round(100 * counts.get(k, 0) / len(cases), 1)]
            for k in ("answerable", "none", "absent")]
    lines = [
        "## What the logs allow", "",
        "Per case, from the loaded logs and the injection time, independent of the investigator. "
        "answerable = the true service shows excess ERROR/WARN lines "
        f"(>= {MIN_EXCESS_BAD}), a log-rate change >= {MIN_RATE_GAP:g} points away from the median of the other "
        f"services, or it started logging after the injection (>= {MIN_LINES} lines). "
        "none = loaded but none of that. absent = no container maps to the true service. "
        "A system-wide rate drop is not counted as a signal.", "",
    ] + _md_table(["logs allow", "cases", "% of cases"], rows) + [
        "", f"A perfect log-based system could answer at most {rows[0][2]} % of these cases.", ""]

    lines += ["## Answered vs abstained", "",
              "answered = the system named a cause; abstained = no anomaly found. "
              "accuracy when answered = correct among answered runs; verified and wrong = answered, "
              "passed the verifier and named the wrong service.", ""]
    table = []
    for s in systems:
        g = df[df["system"] == s]
        if g.empty:
            continue
        ans = g[g["status"] == "ok"]
        table.append([s, len(g), _pct(g["status"] == "ok"), _pct(g["status"] != "ok"), _pct(g["correct"]),
                      _pct(ans["correct"]) if len(ans) else "n/a",
                      _pct(ans["verified"].astype(bool) & ~ans["correct"].astype(bool)) if len(ans) else "n/a"])
    lines += _md_table(["system", "runs", "answered %", "abstained %", "correct % (all runs)",
                        "accuracy when answered %", "verified and wrong % (of answered)"], table) + [""]

    lines += ["## Answerable subset", ""]
    table = []
    for s in systems:
        g = df[(df["system"] == s) & (df["truth_signal"] == "answerable")]
        if g.empty:
            continue
        table.append([s, len(g), g["case"].nunique(), _pct(g["status"] == "ok"), _pct(g["correct"]),
                      _pct(g["verified"].astype(bool) & ~g["correct"].astype(bool))])
    lines += (_md_table(["system", "runs", "cases", "answered %", "correct %", "verified and wrong %"], table)
              if table else ["No answerable cases."]) + [""]
    return lines


def review_section(df, systems):
    """Markdown lines: how many answers were returned as leads for a human, and how good the leads are.
    Empty when the results have no needs_review column (a run made before it existed).

    A flagged answer is never "verified", so "verified and wrong" is 0 for it by construction. The honest numbers
    are here: how often the top lead is right, and how many wrong answers were NOT flagged."""
    if "needs_review" not in df.columns:
        return []
    lines = ["## Leads for human review", "",
             "needs review = the logs cannot confirm the answer (request ids cannot link lines), so it is returned "
             "as a lead with capped confidence. top lead correct = the flagged answer names the injected service. "
             "unflagged wrong = answered, not flagged and wrong (a confident mistake).", ""]
    table = []
    for s in systems:
        ans = df[(df["system"] == s) & (df["status"] == "ok")]
        if ans.empty:
            continue
        flagged = ans[ans["needs_review"].astype(bool)]
        unflagged = ans[~ans["needs_review"].astype(bool)]
        ok = unflagged[unflagged["verified"].astype(bool)]
        table.append([s, len(ans), len(flagged),
                      f"{int(flagged['correct'].astype(bool).sum())}/{len(flagged)}",
                      f"{int(ok['correct'].astype(bool).sum())}/{len(ok)}",
                      int((~unflagged["correct"].astype(bool)).sum())])
    lines += (_md_table(["system", "answered", "needs review", "top lead correct", "verified, correct",
                         "unflagged wrong"], table) if table else ["No answered runs."]) + [""]

    if "n_not_enriched" in df.columns:
        rejected = df[df["n_not_enriched"].fillna(0) > 0]
        lines += [f"Claims rejected as not enriched (the claimed error is not more frequent than just before the "
                  f"window): {int(df['n_not_enriched'].fillna(0).sum())} attempts in {len(rejected)} runs.", ""]

    if "lead_kind" in df.columns:
        led = df[(df["status"] == "ok") & df["lead_kind"].notna()]
        if not led.empty:
            rows = []
            for kind, g in led.groupby("lead_kind"):
                right, wrong = g[g["correct"].astype(bool)], g[~g["correct"].astype(bool)]
                med = lambda x: "-" if x.empty else f"{x['lead_strength'].astype(float).median():.0f}"
                rows.append([kind, len(g), len(right), med(right), med(wrong)])
            lines += ["Leads by signal kind: does a stronger signal mean a better lead? (strength 0 to 100)", ""]
            lines += _md_table(["lead kind", "answers", "correct", "median strength, correct",
                                "median strength, wrong"], rows) + [""]
    return lines


def ranking_section(df, systems):
    """Markdown lines about the investigator's service signals (app.investigator.signals).
    Empty when the results have no rank columns."""
    if "oracle_n" not in df.columns or df["oracle_n"].isna().all() or "truth_signal" not in df.columns:
        return []
    num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731
    cases = df.drop_duplicates("case")
    rows = []
    for k in ("answerable", "none", "absent"):
        g = cases[cases["truth_signal"] == k]
        r, n = num(g["oracle_rank"]), num(g["oracle_n"]).fillna(0)
        rows.append([k, len(g), int((r == 1).sum()), int((r >= 2).sum()),
                     int((r.isna() & (n > 0)).sum()), int((n == 0).sum())])
    lines = [
        "## Service signals: window starting at the injection (component test)", "",
        "Uses the true injection time to pick the window, so it tests the ranking and its false candidates, "
        "not the detector. It shares its thresholds with \"What the logs allow\", so on answerable cases it "
        "agrees by design; the useful columns are the false candidates on none/absent cases and the rank "
        "when another service also deviates.", "",
    ] + _md_table(["logs allow", "cases", "truth ranked 1st", "truth ranked 2nd-5th",
                   "candidates, truth not among them", "no candidates"], rows) + [""]

    lines += ["## Service signals: window chosen by the detector", ""]
    table = []
    for s in systems:
        g = df[(df["system"] == s) & (df["status"] == "ok")]
        if g.empty:
            continue
        r = num(g["signals_rank"])
        table.append([s, len(g), int((r == 1).sum()), int((r >= 2).sum()), int(r.isna().sum())])
    lines += (_md_table(["system", "runs with a window", "truth ranked 1st", "truth ranked 2nd-5th",
                         "truth not among the signals"], table) if table else ["No runs with a window."]) + [""]
    return lines
