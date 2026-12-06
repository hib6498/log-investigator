"""Do the per-service signals generalize? A check on cases the thresholds were NOT tuned on. No LLM involved.

For every selected RCAEval case: load it, take the window that starts at the injection time (a component test,
as in the "window starting at the injection" table of run_rcaeval), and measure three things:

  1. Is the true service the biggest log-rate outlier among the services? Threshold-free: the rank of the true
     service by |rate change minus the median change of the other services|, against the chance of picking it
     at random. This is the check that does not depend on any threshold I chose.
  2. How do the signals behave when the thresholds move? The rate gap (10..40 points) and the minimum number
     of lines (30, 100) are swept. Labels (answerable / none / absent) stay fixed at the DEFAULT thresholds,
     so rows near the default look good by construction: read the trend, and the false candidates on
     none/absent cases.
  3. How the cases split by what the logs allow, per dataset.

WARNING: empties the `logs` table for every case. Use a dedicated database whose name contains "rcaeval":
    DB_URL=mysql+pymysql://loguser:logpass@127.0.0.1:3306/logsdb_rcaeval uv run python -m eval.rcaeval_sweep \\
        --dataset re2-ob re2-ss re2-tt --per-group 3 --seed 1 --max-logs 400000 \\
        --exclude eval/results/rcaeval_20261206_161621.csv
"""
import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

GAPS = (10.0, 15.0, 20.0, 30.0, 40.0)
LINES = (30, 100)
DEFAULT_GAP, DEFAULT_LINES = 20.0, 30


def deviations(df, before_min, after_min, min_lines=DEFAULT_LINES):
    """Per-service rate deviation: change of the per-minute rate minus the median change of the OTHER services.
    Returns ({service: gap} for services with a usable rate, {services that started logging inside the window})."""
    d = df.copy()
    for col in ("n_before", "n_after"):
        d[col] = d[col].astype(float)
    usable = d["n_before"] >= min_lines
    change = (d["n_after"] / after_min) / (d["n_before"] / before_min).where(usable) * 100 - 100
    started = set(d.loc[(d["n_before"] == 0) & (d["n_after"] >= min_lines), "service"])
    gaps = {}
    for i in d.index[usable]:
        others = change[usable & (d.index != i)]
        gaps[str(d.loc[i, "service"])] = float(change[i] - (others.median() if len(others) else 0.0))
    return gaps, {str(s) for s in started}


def case_row(df, truth, before_min, after_min):
    """Measurements for one case from per-service counts (columns: service, n_before, n_after, bad_before, bad_after)."""
    from app.investigator.signals import rank_signals

    gaps, started = deviations(df, before_min, after_min)
    row = {"n_usable": len(gaps) + (1 if truth in started else 0), "truth_gap": None, "truth_gap_rank": None}
    if truth in started:
        row["truth_gap_rank"] = 1                       # a rate cannot be computed; the strongest possible outlier
    elif truth in gaps:
        row["truth_gap"] = round(gaps[truth], 1)
        row["truth_gap_rank"] = 1 + sum(abs(g) > abs(gaps[truth]) for s, g in gaps.items() if s != truth)
    for gap in GAPS:
        for lines in LINES:
            names = [x["service"] for x in rank_signals(df, before_min, after_min, min_lines=lines, min_gap=gap, top=50)]
            row[f"rank_g{int(gap)}_l{lines}"] = names.index(truth) + 1 if truth in names else None
            row[f"n_g{int(gap)}_l{lines}"] = len(names)
    return row


def _pct(k, n):
    return f"{k}/{n} ({round(100 * k / n, 1)} %)" if n else "n/a"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def build_summary(rows):
    """Markdown for a list of case rows (dicts with dataset, fault, case, klass, n_usable, truth_gap_rank, rank_*/n_*)."""
    df = pd.DataFrame(rows)
    for col in ["truth_gap_rank", "n_usable"] + [f"{p}_g{int(g)}_l{n}" for p in ("rank", "n") for g in GAPS for n in LINES]:
        if col not in df.columns:
            df[col] = float("nan")
    lines = ["# RCAEval signal generalization check", "", f"Cases: {len(df)}   Date: {datetime.now():%Y-%m-%d %H:%M}", ""]

    split = df.groupby(["dataset", "klass"]).size().unstack(fill_value=0).reindex(
        columns=["answerable", "none", "absent"], fill_value=0)
    lines += ["## What the logs allow, per dataset", ""] + _table(
        ["dataset", "answerable", "none", "absent", "cases"],
        [[ds, r["answerable"], r["none"], r["absent"], int(r.sum())] for ds, r in split.iterrows()]) + [""]

    ranked = df[df["truth_gap_rank"].notna()]
    lines += ["## Is the true service the biggest rate outlier? (threshold-free)", "",
              "Rank of the true service by |rate change - median change of the other services| in the window that "
              "starts at the injection. chance = 1 / number of services with a usable rate. A service that started "
              "logging counts as rank 1. Cases where the true service has no usable rate are left out.", ""]
    table = []
    for name, g in [("ALL", ranked)] + [(f, x) for f, x in ranked.groupby("fault")]:
        top1 = int((g["truth_gap_rank"] == 1).sum())
        table.append([name, len(g), _pct(top1, len(g)), f"{round(100 * (1 / g['n_usable'].clip(lower=1)).mean(), 1)} %"])
    lines += _table(["fault", "cases", "true service is the top outlier", "chance"], table) + [""]

    lines += ["## Threshold sensitivity (labels fixed at the default thresholds; * = default)", "",
              "answerable: true service ranked 1st among the signals. none/absent: cases with at least one signal "
              "(a false candidate). Loosening the thresholds should raise false candidates, tightening should lose "
              "answerable cases; a flat region around the default means the choice is not fragile.", ""]
    answerable, quiet = df[df["klass"] == "answerable"], df[df["klass"].isin(["none", "absent"])]
    table = []
    for lines_min in LINES:
        for gap in GAPS:
            tag = f"g{int(gap)}_l{lines_min}"
            star = "*" if (gap, lines_min) == (DEFAULT_GAP, DEFAULT_LINES) else ""
            table.append([f"gap >= {gap:g}{star}", lines_min,
                          _pct(int((answerable[f"rank_{tag}"] == 1).sum()), len(answerable)),
                          _pct(int((quiet[f"n_{tag}"] > 0).sum()), len(quiet))])
    lines += _table(["rate gap (points)", "min lines", "answerable: truth ranked 1st",
                     "none/absent: false candidates"], table) + [""]
    return "\n".join(lines)


def main():
    from app.db import engine, query_df
    from app.investigator.signals import COUNTS_SQL as SIGNALS_SQL
    from app.ingest.rcaeval import (
        DEFAULT_DATA_DIR, discover_cases, load_case, normalize_service, resolve_datasets, select_cases,
    )
    from .rcaeval_signal import COUNTS_SQL as LABEL_SQL, signal_profile

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["re2-ob"], help="re2 (all), re2-ob, re2-ss, re2-tt")
    ap.add_argument("--data", default=DEFAULT_DATA_DIR)
    ap.add_argument("--faults", nargs="+")
    ap.add_argument("--services", nargs="+")
    ap.add_argument("--cases", nargs="+")
    ap.add_argument("--per-group", type=int, help="sample N cases per (dataset, fault)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-logs", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="+", default=[], help="results CSV(s) whose cases are skipped (the dev set)")
    ap.add_argument("--service-map")
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--allow-any-db", action="store_true")
    args = ap.parse_args()

    db_name = engine.url.database or ""
    if "rcaeval" not in db_name.lower() and not args.allow_any_db:
        raise SystemExit(f"Refusing to empty the logs table of database {db_name!r}: use a database whose name "
                         "contains 'rcaeval' (or pass --allow-any-db).")
    mapping = json.loads(Path(args.service_map).read_text(encoding="utf-8")) if args.service_map else None

    excluded = {c for p in args.exclude for c in pd.read_csv(p, usecols=["case"])["case"]}
    found = [c for c in discover_cases(args.data, resolve_datasets(args.dataset)) if c.name not in excluded]
    cases = select_cases(found, faults=args.faults, services=args.services, names=args.cases,
                         per_group=args.per_group, limit=args.limit, max_logs=args.max_logs, seed=args.seed)
    if not cases:
        raise SystemExit("No cases selected.")
    print(f"{len(cases)} cases ({len(excluded)} excluded as already seen)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    rows, skipped = [], []
    for i, case in enumerate(cases, 1):
        try:
            stats = load_case(case, mapping=mapping)
        except Exception as ex:  # noqa: BLE001 - one bad case must not stop the sweep
            skipped.append((case.name, f"{type(ex).__name__}: {ex}"))
            print(f"!! [{i}/{len(cases)}] skipped {case.name}: {ex}")
            continue
        truth = normalize_service(case.service, mapping)
        inject = datetime.fromtimestamp(case.inject_time, timezone.utc).replace(tzinfo=None)
        end = (stats["time_max"].floor("min") + pd.Timedelta(minutes=2)).to_pydatetime()
        window_min = (end - inject).total_seconds() / 60
        labels = signal_profile(
            query_df(LABEL_SQL, inject=inject), truth,
            (pd.Timestamp(inject) - stats["time_min"]).total_seconds() / 60,
            (stats["time_max"] - pd.Timestamp(inject)).total_seconds() / 60)
        df = query_df(SIGNALS_SQL, s=inject, b=inject - timedelta(minutes=max(window_min, 5.0)), e=end)
        row = {"dataset": case.dataset, "fault": case.fault, "case": case.name, "truth": truth,
               "klass": labels["truth_signal"], "n_logs": case.n_logs}
        if not df.empty:
            first = pd.to_datetime(df["first_ts"]).min().to_pydatetime()
            row.update(case_row(df, truth, (inject - first).total_seconds() / 60, window_min))
        rows.append(row)
        print(f"== [{i}/{len(cases)}] {case.name}: {row['klass']}, truth rate-outlier rank {row.get('truth_gap_rank')}")

    if not rows:
        raise SystemExit("No cases were measured.")
    with open(out_dir / f"rcaeval_sweep_{stamp}.csv", "w", newline="", encoding="utf-8") as fh:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    summary = build_summary(rows)
    if skipped:
        summary += "\n## Skipped cases\n\n" + "\n".join(f"- {n}: {why}" for n, why in skipped) + "\n"
    (out_dir / f"rcaeval_sweep_{stamp}.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)


if __name__ == "__main__":
    main()
