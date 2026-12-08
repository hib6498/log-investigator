"""Evaluate the baseline pipeline and the LangGraph agent on RCAEval RE2 cases (real microservice incidents).

For every selected case: empty the `logs` table, load that case's logs (app.ingest.rcaeval), then run each
system `reps` times over the whole time span of the logs, with a neutral description that does not name the
service or the fault. Results go to a CSV after every run (an interrupted evaluation keeps what it has and can
be continued with --resume), and a Markdown summary is written at the end.

correct = the predicted root-cause SERVICE equals the injected service. RE2 has no error_type ground truth,
so error_type is not scored.

WARNING: empties the `logs` table of the database in DB_URL for every case. Point DB_URL at a dedicated
database, whose name must contain "rcaeval" (or pass --allow-any-db):
    DB_URL=mysql+pymysql://loguser:logpass@127.0.0.1:3306/logsdb_rcaeval uv run python -m eval.run_rcaeval \\
        --dataset re2-ob --per-group 2 --reps 1

Other examples:
    ... --dataset re2-tt --faults cpu mem --limit 10 --systems baseline        # quick, no LLM
    ... --resume eval/results/rcaeval_20261206_101500.csv                      # continue an interrupted run
"""
import argparse
import csv
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.db import engine, query_df
from app.investigator.signals import service_signals
from app.ingest.rcaeval import (
    DATASET_PREFIX,
    DEFAULT_DATA_DIR,
    Case,
    discover_cases,
    load_case,
    normalize_service,
    resolve_datasets,
    select_cases,
)

from .rcaeval_signal import (
    COUNTS_SQL,
    RANK_COLUMNS,
    SIGNAL_COLUMNS,
    ranking_section,
    review_section,
    signal_profile,
    signal_sections,
)
from .run_eval import SYSTEMS, run_system

DEFAULT_DESCRIPTION = "Users reported errors and slowness. Find the root cause."

COLUMNS = [
    "dataset", "case", "fault", "truth", "rep", "system", "status", "correct", "window_ok",
    "truth_in_logs", "truth_in_evidence", "truth_first", "n_services", "verified", "needs_review", "n_not_enriched", "lead_kind", "lead_strength", "source",
    "service", "error_type", "confidence", "attempts", "tool_calls", "llm_calls", "llm_errors",
    "models_used", "failovers", "seconds", "n_logs", *SIGNAL_COLUMNS, *RANK_COLUMNS, "error",
]


@dataclass(frozen=True)
class EvalCase:
    """What run_system() needs: a description and the range to search."""
    case: Case
    description: str
    start: datetime
    end: datetime

    def search(self):
        return self.start, self.end


# ------------------------------------------------------------------ one run

def right_window(result, ec: EvalCase, inject: datetime) -> bool:
    """The investigated period overlaps the time after the fault was injected."""
    period = result.get("period")
    if not period:
        return False
    start, end = pd.Timestamp(period["start"]), pd.Timestamp(period["end"])
    return bool(end > pd.Timestamp(inject) and start < pd.Timestamp(ec.end))


def to_row(ec: EvalCase, rep, system, result, err, seconds, events, services_in_logs, inject, mapping, signal):
    case = ec.case
    truth = normalize_service(case.service, mapping)
    hyp = result.get("hypothesis") or {}
    ver = result.get("verification") or {}
    attempts = result.get("attempts") or []
    ok = result.get("status") == "ok"
    pred, error_type = hyp.get("root_cause_service"), hyp.get("root_cause_error_type")
    llm_errors = [a["error"] for a in attempts if "error" in a]

    if system == "agent":
        agent = result.get("agent") or {}
        tool_calls, llm_calls = agent.get("tool_calls", 0), agent.get("llm_calls", 0)
    else:
        tool_calls = 0
        llm_calls = sum(1 for a in attempts if a.get("attempt") != "fallback")

    evid = result.get("services") or []
    with_bad_lines = {s.get("service") for s in evid if (s.get("errors") or 0) + (s.get("warns") or 0) > 0}
    first_err = next((s for s in evid if (s.get("errors") or 0) > 0), None)
    sigs = [normalize_service(x["service"], mapping) for x in (result.get("signals") or [])]
    # the strength of the signal behind the answered service (only flagged answers carry the leads)
    lead = next((x for x in (result.get("leads") or []) if x.get("service") == pred), None)
    n_not_enriched = sum(1 for a in attempts if (a.get("verification") or {}).get("enriched") is False)

    return {
        "dataset": case.dataset, "case": case.name, "fault": case.fault, "truth": truth, "rep": rep,
        "system": system, "status": result.get("status"),
        "correct": bool(ok and pred and normalize_service(pred) == truth),
        "window_ok": bool(ok and right_window(result, ec, inject)),
        "truth_in_logs": truth in services_in_logs,
        "truth_in_evidence": truth in with_bad_lines,
        "truth_first": bool(first_err and first_err.get("service") == truth),
        "n_services": len(services_in_logs),
        "verified": bool(ver.get("verified")) if ok else False,
        "needs_review": bool(hyp.get("needs_review")) if ok else False,
        "n_not_enriched": n_not_enriched,
        "lead_kind": lead.get("signal") if lead else None,
        "lead_strength": lead.get("strength") if lead else None,
        "source": hyp.get("source"),
        "service": pred, "error_type": error_type, "confidence": hyp.get("confidence"),
        "attempts": sum(1 for a in attempts if a.get("attempt") != "fallback"),
        "tool_calls": tool_calls, "llm_calls": llm_calls, "llm_errors": len(llm_errors),
        "models_used": "+".join(sorted({e["model"] for e in events if e["ok"]})),
        "failovers": sum(1 for e in events if not e["ok"] and e["retryable"]),
        "seconds": round(seconds, 2), "n_logs": case.n_logs,
        "signals_rank": sigs.index(truth) + 1 if truth in sigs else None,
        **signal,
        "error": err or (llm_errors[0][:200] if llm_errors else ""),
    }


# ------------------------------------------------------------------ summary

def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _pct(s):
    return round(100 * s.mean(), 1)


def _stats(g):
    return [
        len(g), _pct(g["correct"]), _pct(g["window_ok"]), _pct(g["truth_in_logs"]), _pct(g["truth_in_evidence"]),
        _pct(g["verified"]), _pct(g["source"] == "rule_based_fallback"),
        round(g["tool_calls"].mean(), 2), round(g["llm_calls"].mean(), 2), round(g["seconds"].mean(), 1),
    ]


def _clean(x, n=120):
    return str(x).replace("|", "/").replace("\n", " ")[:n] if isinstance(x, str) else ""


def build_summary(rows, systems, skipped):
    df = pd.DataFrame(rows)
    header = ["group", "system", "runs", "correct %", "right window %", "truth in logs %",
              "truth has errors in window %", "verified %", "fallback %",
              "avg tool calls", "avg LLM calls", "avg seconds"]
    lines = [
        "# RCAEval RE2 evaluation", "",
        f"Runs: {len(df)}   Cases: {df['case'].nunique()}   Date: {datetime.now():%Y-%m-%d %H:%M}", "",
        "correct = predicted root-cause service equals the injected service (no error_type ground truth in RE2). "
        "right window = the investigated period overlaps the time after injection. "
        "truth in logs = the true service appears among the loaded services (low = it logged nothing, "
        "or a naming/mapping problem). "
        "truth has errors in window = the true service has ERROR/WARN lines in the investigated period "
        "(low = the logs hold little signal for the pipeline to use; false when no window was found, so read \"What the logs allow\" instead). "
        "level, error_type and request_id are derived from the message text, see app/ingest/rcaeval.py.", "",
    ]

    models = df["models_used"].fillna("").value_counts()
    lines += ["## Models used", ""] + _table(["models_used", "runs"], [[m or "(none)", n] for m, n in models.items()]) + [""]
    failed_over = int((df["failovers"] > 0).sum())
    if failed_over:
        lines += [f"WARNING: {failed_over} run(s) hit a provider error and failed over, so results may mix models. "
                  "Re-run with LLM_MODE=primary to pin one model.", ""]

    def section(title, key):
        rows_ = []
        for name in sorted(df[key].unique()):
            for system in systems:
                g = df[(df[key] == name) & (df["system"] == system)]
                if len(g):
                    rows_.append([name, system] + _stats(g))
        return [f"## {title}", ""] + _table(header, rows_) + [""]

    overall = [["ALL", s] + _stats(df[df["system"] == s]) for s in systems if (df["system"] == s).any()]
    lines += ["## Overall", ""] + _table(header, overall) + [""]
    chance = df[df["truth_in_logs"]]
    if len(chance):
        lines += [f"Random-guess baseline (pick any loaded service): {round(100 * (1 / chance['n_services']).mean(), 1)} %", ""]
    lines += signal_sections(df, systems) + review_section(df, systems) + ranking_section(df, systems)
    lines += section("By dataset", "dataset") + section("By fault", "fault")

    wrong = df[~df["correct"]].copy()
    wrong["service"] = wrong["service"].fillna("(abstained)")
    lines += ["## Most frequent wrong answers", ""]
    if wrong.empty:
        lines.append("None.")
    else:
        top = wrong.groupby(["system", "truth", "service"], dropna=False).size().sort_values(ascending=False).head(15)
        lines += _table(["system", "expected", "got", "runs"], [[s, t, g, n] for (s, t, g), n in top.items()])
    lines.append("")

    lines += ["## Incorrect runs (first 40)", ""]
    if wrong.empty:
        lines.append("None.")
    else:
        lines += _table(
            ["case", "rep", "system", "got", "expected", "window ok", "truth in logs", "source", "error"],
            [[r.case, r.rep, r.system, r.service, r.truth, r.window_ok, r.truth_in_logs, r.source, _clean(r.error)]
             for r in wrong.head(40).itertuples()])
    if skipped:
        lines += ["", "## Skipped cases", ""] + [f"- {name}: {why}" for name, why in skipped]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["re2-ob"], help="re2 (all), re2-ob, re2-ss, re2-tt")
    ap.add_argument("--data", default=DEFAULT_DATA_DIR, help="folder with the downloaded cases")
    ap.add_argument("--faults", nargs="+", help="cpu mem disk delay loss socket")
    ap.add_argument("--services", nargs="+", help="only cases whose root cause is one of these services")
    ap.add_argument("--cases", nargs="+", help="only these case names")
    ap.add_argument("--per-group", type=int, help="sample N cases per (dataset, fault)")
    ap.add_argument("--limit", type=int, help="sample N cases overall (ignored with --per-group)")
    ap.add_argument("--max-logs", type=int, help="skip cases with more log lines than this")
    ap.add_argument("--exclude", nargs="+", default=[], help="results CSV(s) whose cases are skipped (a held-out run)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the case sampling")
    ap.add_argument("--systems", nargs="+", choices=list(SYSTEMS), default=list(SYSTEMS))
    ap.add_argument("--reps", type=int, default=1, help="runs per system per case (LLM output varies)")
    ap.add_argument("--description", default=DEFAULT_DESCRIPTION)
    ap.add_argument("--service-map", help="JSON file {raw container name: service name}")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds to wait between runs")
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--resume", help="continue this results CSV, skipping the runs it already has")
    ap.add_argument("--allow-any-db", action="store_true", help="allow a database whose name lacks 'rcaeval'")
    args = ap.parse_args()

    db_name = engine.url.database or ""
    if "rcaeval" not in db_name.lower() and not args.allow_any_db:
        raise SystemExit(
            f"Refusing to empty the logs table of database {db_name!r}. Create a separate database and run with "
            "DB_URL=mysql+pymysql://loguser:logpass@127.0.0.1:3306/logsdb_rcaeval ... (or pass --allow-any-db).")

    import json
    mapping = json.loads(Path(args.service_map).read_text(encoding="utf-8")) if args.service_map else None

    excluded = {c for p in args.exclude for c in pd.read_csv(p, usecols=["case"])["case"]}
    cases = select_cases(
        [c for c in discover_cases(args.data, resolve_datasets(args.dataset)) if c.name not in excluded],
        faults=args.faults, services=args.services, names=args.cases, per_group=args.per_group,
        limit=args.limit, max_logs=args.max_logs, seed=args.seed)
    if not cases:
        raise SystemExit("No cases selected. Download first: uv run python -m app.ingest.rcaeval download --dataset re2-ob")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, done = [], set()
    if args.resume:
        csv_path, mode = Path(args.resume), "a"
        if pd.read_csv(csv_path, nrows=0).columns.tolist() != COLUMNS:
            raise SystemExit(f"{csv_path} has a different column set (made before the signal columns existed). "
                             "Start a new run instead of --resume.")
        rows = pd.read_csv(csv_path).to_dict("records")
        done = {(r["case"], int(r["rep"]), r["system"]) for r in rows}
    else:
        csv_path, mode = out_dir / f"rcaeval_{datetime.now():%Y%m%d_%H%M%S}.csv", "w"
    summary_path = csv_path.with_suffix(".md")

    total = len(cases) * args.reps * len(args.systems)
    print(f"{len(cases)} cases x {args.reps} reps x {len(args.systems)} systems = {total} runs "
          f"({len(done)} already done)\nresults -> {csv_path}\n")

    skipped, finished = [], 0
    with open(csv_path, mode, newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        if mode == "w":
            writer.writeheader()

        for i, case in enumerate(cases, 1):
            todo = [(rep, s) for rep in range(1, args.reps + 1) for s in args.systems
                    if (case.name, rep, s) not in done]
            if not todo:
                continue
            t0 = time.time()
            try:
                stats = load_case(case, mapping=mapping)
            except Exception as ex:  # noqa: BLE001 - one bad case must not stop the evaluation
                skipped.append((case.name, f"{type(ex).__name__}: {ex}"))
                print(f"!! [{i}/{len(cases)}] skipped {case.name}: {type(ex).__name__}: {ex}")
                continue

            services_in_logs = {svc for svc, _ in stats["containers"].values()}
            truth = normalize_service(case.service, mapping)
            print(f"== [{i}/{len(cases)}] {case.name}: {stats['rows']:,} lines loaded in {time.time() - t0:.1f}s, "
                  f"{stats['levels'].get('ERROR', 0):,} ERROR / {stats['levels'].get('WARN', 0):,} WARN")
            if truth not in services_in_logs:
                print(f"   NOTE: truth service {truth!r} is not among the loaded services "
                      f"{sorted(services_in_logs)}: it logged nothing in this case, or its container is named "
                      "differently (--service-map)")

            start = stats["time_min"].floor("min").to_pydatetime()
            end = (stats["time_max"].floor("min") + pd.Timedelta(minutes=2)).to_pydatetime()
            inject = datetime.fromtimestamp(case.inject_time, timezone.utc).replace(tzinfo=None)
            ec = EvalCase(case, args.description, start, end)
            signal = signal_profile(
                query_df(COUNTS_SQL, inject=inject), truth,
                before_min=(pd.Timestamp(inject) - stats["time_min"]).total_seconds() / 60,
                after_min=(stats["time_max"] - pd.Timestamp(inject)).total_seconds() / 60)
            # component test: the window starts at the TRUE injection time. Never fed to the pipeline.
            oracle = [normalize_service(x["service"], mapping) for x in service_signals(inject, end)]
            signal["oracle_n"] = len(oracle)
            signal["oracle_rank"] = oracle.index(truth) + 1 if truth in oracle else None
            print(f"   logs allow: {signal['truth_signal']} {signal['truth_signal_why']} "
                  f"(rate gap {signal['truth_rate_gap']}, excess ERROR/WARN {signal['truth_bad_excess']}); "
                  f"service signals from the injection: {oracle or 'none'}")

            for rep, system in todo:
                result, err, seconds, events = run_system(system, ec)
                row = to_row(ec, rep, system, result, err, seconds, events, services_in_logs, inject, mapping, signal)
                rows.append(row)
                writer.writerow(row)
                fh.flush()
                finished += 1
                print(f"   [{finished}/{total - len(done)}] rep={rep} {system:<8} -> {row['service']} "
                      f"(truth {truth}) correct={row['correct']} window_ok={row['window_ok']} "
                      f"verified={row['verified']} source={row['source']} tools={row['tool_calls']} {row['seconds']}s"
                      + (f"  ERROR {row['error']}" if row["error"] else ""))
                if args.pause:
                    time.sleep(args.pause)

    if not rows:
        raise SystemExit("No runs were made.")
    summary = build_summary(rows, args.systems, skipped)
    summary_path.write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"saved {csv_path}\nsaved {summary_path}")


if __name__ == "__main__":
    main()
