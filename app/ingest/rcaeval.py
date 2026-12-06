"""Ingest RCAEval RE2 logs into the `logs` table, so the investigator can be evaluated on real incidents.

RE2 case layout (Hugging Face copy of RCAEval):
    <data>/re2tt_ts-order-service_cpu_1/logs.parquet      timestamp, container_name, message
    <data>/re2tt_ts-order-service_cpu_1/inject_time.txt   unix seconds of the fault injection
The folder name is the ground truth: {suite}{system}_{root-cause service}_{fault}_{repetition}.

The investigator needs level, error_type, request_id and latency_ms, which RE2 logs do not have.
They are DERIVED from the message text by the heuristics below (see `inspect` to check them on a case).

Commands (run from the project root, DB_URL must point at a DEDICATED database for `load`):
    uv run python -m app.ingest.rcaeval download --dataset re2-ob          # logs only, no metrics/traces
    uv run python -m app.ingest.rcaeval list --dataset re2-ob
    uv run python -m app.ingest.rcaeval inspect --case re2ob_adservice_cpu_1   # no database needed
    uv run python -m app.ingest.rcaeval load --case re2ob_adservice_cpu_1      # EMPTIES the logs table first
"""
from __future__ import annotations

import argparse
import json
import random
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HF_REPO = "phamquiluan/RCAEval"
DATASET_PREFIX = {"re2-ob": "re2ob", "re2-ss": "re2ss", "re2-tt": "re2tt"}
DEFAULT_DATA_DIR = "data/rcaeval"

# same columns, same order as app.generator.COLUMNS
COLUMNS = ["ts", "service", "level", "request_id", "message", "error_type", "latency_ms"]
RAW_COLUMNS = {"timestamp", "container_name", "message"}
MAX_MESSAGE_CHARS = 8000          # the column is TEXT (64 KB); this keeps rows small
_NS = uuid.NAMESPACE_URL          # namespace for the placeholder request ids


# ------------------------------------------------------------------ cases

@dataclass(frozen=True)
class Case:
    name: str
    dataset: str          # re2-ob | re2-ss | re2-tt
    service: str          # ground-truth root cause service (from the folder name)
    fault: str            # cpu | mem | disk | delay | loss | socket
    repetition: int
    inject_time: int      # unix seconds
    path: Path
    n_logs: int

    @property
    def logs_path(self) -> Path:
        return self.path / "logs.parquet"


def parse_case_name(name: str) -> tuple[str, str, str, int]:
    """'re2tt_ts-order-service_cpu_1' -> ('re2tt', 'ts-order-service', 'cpu', 1)"""
    try:
        head, fault, rep = name.rsplit("_", 2)
        prefix, service = head.split("_", 1)
        return prefix, service, fault, int(rep)
    except ValueError as ex:
        raise ValueError(f"not an RCAEval case name: {name!r}") from ex


def resolve_datasets(names=None) -> list[str]:
    """None or 're2' -> all three RE2 systems; otherwise the names given."""
    if not names or "re2" in names:
        return list(DATASET_PREFIX)
    bad = [n for n in names if n not in DATASET_PREFIX]
    if bad:
        raise ValueError(f"unknown dataset(s) {bad}; choose from re2, {', '.join(DATASET_PREFIX)}")
    return list(names)


def discover_cases(data_dir, datasets=None) -> list[Case]:
    """Cases found under data_dir that have logs.parquet and inject_time.txt."""
    try:
        import pyarrow.parquet as pq
    except ImportError as ex:
        raise ImportError("pyarrow is required: uv add pyarrow huggingface-hub") from ex

    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"{root} does not exist. Download first: uv run python -m app.ingest.rcaeval download --dataset re2-ob")
    by_prefix = {v: k for k, v in DATASET_PREFIX.items()}
    wanted = {DATASET_PREFIX[d] for d in resolve_datasets(datasets)}

    cases = []
    for p in sorted(root.iterdir()):
        if not p.is_dir() or not (p / "logs.parquet").exists() or not (p / "inject_time.txt").exists():
            continue
        try:
            prefix, service, fault, rep = parse_case_name(p.name)
        except ValueError:
            continue
        if prefix not in wanted:
            continue
        inject = int(float((p / "inject_time.txt").read_text().strip()))
        n_logs = pq.ParquetFile(p / "logs.parquet").metadata.num_rows
        cases.append(Case(p.name, by_prefix[prefix], service, fault, rep, inject, p, n_logs))
    return cases


def select_cases(cases, *, faults=None, services=None, names=None, per_group=None,
                 limit=None, max_logs=None, seed=0) -> list[Case]:
    """Filter, then optionally sample `per_group` cases per (dataset, fault) or `limit` cases overall."""
    out = list(cases)
    if names:
        out = [c for c in out if c.name in set(names)]
    if faults:
        out = [c for c in out if c.fault in set(faults)]
    if services:
        out = [c for c in out if c.service in set(services)]
    if max_logs:
        out = [c for c in out if c.n_logs <= max_logs]

    rng = random.Random(seed)
    if per_group:
        groups: dict = {}
        for c in out:
            groups.setdefault((c.dataset, c.fault), []).append(c)
        out = []
        for key in sorted(groups):
            g = sorted(groups[key], key=lambda c: c.name)
            rng.shuffle(g)
            out += g[:per_group]
    elif limit:
        out.sort(key=lambda c: c.name)
        rng.shuffle(out)
        out = out[:limit]
    out.sort(key=lambda c: c.name)
    return out


def download(datasets=None, data_dir=DEFAULT_DATA_DIR, names=None) -> None:
    """Fetch only logs.parquet and inject_time.txt (metrics and traces are skipped: they are huge)."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as ex:
        raise ImportError("huggingface_hub is required: uv add huggingface-hub pyarrow") from ex

    patterns = []
    if names:
        for n in names:
            patterns += [f"{n}/logs.parquet", f"{n}/inject_time.txt"]
    else:
        for d in resolve_datasets(datasets):
            p = DATASET_PREFIX[d]
            patterns += [f"{p}_*/logs.parquet", f"{p}_*/inject_time.txt"]
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", allow_patterns=patterns, local_dir=str(data_dir))


# ------------------------------------------------------------------ columns derived from the raw logs

_K8S_NAME = re.compile(r"^k8s_[^_]+_(?P<pod>[^_]+)_")
_POD_HASH = re.compile(r"-[bcdfghjklmnpqrstvwxz2456789]{8,10}-[bcdfghjklmnpqrstvwxz2456789]{5}$")
_STATEFUL = re.compile(r"-\d+$")


def normalize_service(name, mapping=None) -> str:
    """container_name -> service name. Strips Kubernetes pod suffixes and the k8s_ docker prefix.
    `mapping` ({raw container name: service}) wins over the rules."""
    raw = str(name if name is not None else "").strip()
    if mapping and raw in mapping:
        return mapping[raw]
    n = raw.strip("/").lower()
    m = _K8S_NAME.match(n)
    if m:
        n = m["pod"]
    n = _POD_HASH.sub("", n)
    n = _STATEFUL.sub("", n)
    return n[:50]


def to_datetime(ts: pd.Series) -> pd.Series:
    """Unix timestamps in seconds, ms, us or ns (detected from their size) -> naive UTC datetimes."""
    if pd.api.types.is_datetime64_any_dtype(ts):
        return pd.to_datetime(ts, utc=True).dt.tz_convert(None)
    nums = pd.to_numeric(ts, errors="coerce")
    ref = nums.abs().median()
    if pd.isna(ref):
        return pd.to_datetime(nums, unit="s", errors="coerce")
    unit = "ns" if ref >= 1e17 else "us" if ref >= 1e14 else "ms" if ref >= 1e11 else "s"
    return pd.to_datetime(nums, unit=unit, errors="coerce")


# --- level
_WORD_LEVEL = {
    "fatal": "ERROR", "crit": "ERROR", "critical": "ERROR", "severe": "ERROR", "error": "ERROR", "err": "ERROR",
    "panic": "ERROR", "alert": "ERROR", "emerg": "ERROR", "emergency": "ERROR",
    "warn": "WARN", "warning": "WARN",
    "info": "INFO", "information": "INFO", "notice": "INFO", "debug": "INFO", "trace": "INFO", "verbose": "INFO",
}
_NUM_LEVEL = {"10": "INFO", "20": "INFO", "30": "INFO", "40": "WARN", "50": "ERROR", "60": "ERROR"}  # pino / bunyan
_KEYED_LEVEL = re.compile(r"""["']?(?:level|severity|lvl|loglevel)["']?\s*[=:]\s*["']?([A-Za-z]+|\d{2})\b""", re.I)
_PREFIX_LEVEL = re.compile(
    r"(?<![A-Za-z_])(FATAL|CRITICAL|SEVERE|ERROR|WARN(?:ING)?|INFO|DEBUG|TRACE)(?![A-Za-z_])")
_BRACKET_LEVEL = re.compile(r"\[(fatal|crit(?:ical)?|error|err|warn(?:ing)?|info|notice|debug|trace)\]", re.I)

_NO_ERROR = re.compile(r"\bno errors?\b|\berrors?\s*[=:]\s*(?:0|nil|null|none|false)\b|\b0 errors?\b|without errors?", re.I)
_HTTP_STATUS = re.compile(r"""(?:status(?:[_ ]code)?|code|HTTP/\d(?:\.\d)?"?)[\s=:"]+([1-5]\d\d)\b""", re.I)
_ERROR_HINT = re.compile(
    r"Traceback \(most recent call last\)|\bpanic\b|\bfatal\b|\w+Exception\b|\bexception\b|\berror\b|"
    r"connection (?:refused|reset)|\bECONN\w+|\bETIMEDOUT\b|timed out|deadline exceeded|"
    r"out of memory|\bOOM\b|no space left|broken pipe|unavailable|\bfailed\b|\bfailure\b", re.I)
_WARN_HINT = re.compile(r"\bwarn(?:ing)?\b|\bretry(?:ing)?\b|\bslow\b|deprecated", re.I)


def classify_level(message: str) -> tuple[str, str]:
    """(ERROR | WARN | INFO, how). how is 'explicit' (a level written in the line), 'hint' (guessed from
    keywords or an HTTP status) or 'default' (INFO, nothing suspicious)."""
    m = _KEYED_LEVEL.search(message)
    if m:
        v = m.group(1)
        level = _NUM_LEVEL.get(v) if v.isdigit() else _WORD_LEVEL.get(v.lower())
        if level:
            return level, "explicit"

    head = message[:200]
    found = []
    for rx in (_PREFIX_LEVEL, _BRACKET_LEVEL):
        mm = rx.search(head)
        if mm:
            found.append((mm.start(), _WORD_LEVEL[mm.group(1).lower()]))
    if found:
        return min(found)[1], "explicit"

    if _NO_ERROR.search(message):
        return "INFO", "default"
    http = _HTTP_STATUS.search(message)
    status = int(http.group(1)) if http else 0
    if status >= 500 or _ERROR_HINT.search(message):
        return "ERROR", "hint"
    if 400 <= status < 500 or _WARN_HINT.search(message):
        return "WARN", "hint"
    return "INFO", "default"


# --- error_type
_GRPC_CODE = re.compile(r"\bcode\s*=\s*([A-Za-z]+)\b")
_EXC_CLASS = re.compile(r"\b(?:[a-z_]\w*\.)*([A-Z][A-Za-z0-9_]*(?:Exception|Error))\b")
_KEYWORD_TYPES = [
    (re.compile(r"connection refused|ECONNREFUSED", re.I), "CONNECTION_REFUSED"),
    (re.compile(r"connection reset|ECONNRESET|broken pipe", re.I), "CONNECTION_RESET"),
    (re.compile(r"timed out|timeout|deadline exceeded|ETIMEDOUT", re.I), "TIMEOUT"),
    (re.compile(r"no such host|unknown host|ENOTFOUND|name resolution", re.I), "DNS_FAILURE"),
    (re.compile(r"out of memory|OutOfMemory|\bOOM\b|cannot allocate memory", re.I), "OUT_OF_MEMORY"),
    (re.compile(r"no space left|disk full|ENOSPC|read-only file system", re.I), "DISK_ERROR"),
    (re.compile(r"unavailable", re.I), "UNAVAILABLE"),
]
_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_TS_PREFIX = re.compile(r"^\W*\d{4}-\d{2}-\d{2}[T ][\d:.,]+(?:Z|[+-]\d{2}:?\d{2})?\W*")
_BRACKETED = re.compile(r"\[[^\]]*\]")
_LEVEL_WORDS = {"error", "warn", "warning", "info", "debug", "trace", "fatal", "critical", "severe"}
_KEY_WORDS = {"level", "msg", "message", "time", "caller"}


def message_core(message: str) -> str:
    """The human text of a log line: the msg/error fields of a JSON line, otherwise the line itself."""
    s = message.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
        except ValueError:
            return message
        if isinstance(obj, dict):
            parts = [str(obj[k]) for k in ("msg", "message", "error", "err", "log", "exception") if obj.get(k)]
            if parts:
                return " ".join(parts)
    return message


def _snake_upper(s: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s).upper()


def template_code(core: str) -> str:
    """Stable label from the first words of a message: 'Failed to get product 12' -> FAILED_TO_GET_PRODUCT."""
    t = core
    if " : " in t:                       # Spring style: "<logger> : <message>"
        t = t.split(" : ", 1)[1]
    t = _TS_PREFIX.sub("", t)
    t = _BRACKETED.sub(" ", t)
    t = _UUID.sub(" ", t)
    t = re.sub(r"https?://\S+", " ", t)
    words = [w for w in re.findall(r"[A-Za-z]{2,}", t) if w.lower() not in _KEY_WORDS]
    while words and words[0].lower() in _LEVEL_WORDS:   # drop a leading level word, keep 'request error'
        words.pop(0)
    return "_".join(w.upper() for w in words[:4])[:50] or "UNCLASSIFIED"


def derive_error_type(level: str, message: str):
    """None for INFO lines. For ERROR/WARN: gRPC status, exception class, a keyword class,
    an HTTP status, or a label made from the first words of the message (first match wins)."""
    if level == "INFO":
        return None
    core = message_core(message)
    m = _GRPC_CODE.search(core)
    if m:
        return ("GRPC_" + _snake_upper(m.group(1)))[:50]
    m = _EXC_CLASS.search(core)
    if m:
        return m.group(1)[:50]
    for rx, code in _KEYWORD_TYPES:
        if rx.search(core):
            return code
    m = _HTTP_STATUS.search(core)
    if m and int(m.group(1)) >= 400:
        return f"HTTP_{m.group(1)}"
    return template_code(core)


# --- request_id and latency
_TRACE_ID = re.compile(
    r"""(?:trace[_.\-]?id|request[_.\-]?id|correlation[_.\-]?id|x-request-id)["'=:\s]+([0-9a-fA-F\-]{16,36})""", re.I)
_LATENCY = re.compile(
    r"""\b(?:latency|duration|elapsed|took|response[_ ]?time|time[_ ]?taken)\s*[=:]?\s*"?"""
    r"""(\d+(?:\.\d+)?)\s*(ms|msec|milliseconds?|µs|us|ns|s|sec|seconds?)\b""", re.I)
_UNIT_MS = {"ms": 1.0, "msec": 1.0, "millisecond": 1.0, "milliseconds": 1.0, "µs": 0.001, "us": 0.001,
            "ns": 1e-6, "s": 1000.0, "sec": 1000.0, "second": 1000.0, "seconds": 1000.0}


def extract_request_id(message: str):
    """A trace/request id written in the line, as a UUID string; None when there is none."""
    m = _TRACE_ID.search(message)
    if not m:
        return None
    raw = m.group(1).replace("-", "").lower()
    if not 16 <= len(raw) <= 32:
        return None
    return str(uuid.UUID(raw.rjust(32, "0")))


def extract_latency_ms(message: str):
    """A duration written in the line ('took 12ms', 'duration=1.5s') in milliseconds; None when there is none."""
    m = _LATENCY.search(message)
    if not m:
        return None
    ms = float(m.group(1)) * _UNIT_MS[m.group(2).lower()]
    return int(round(ms)) if 0 <= ms <= 3_600_000 else None


# ------------------------------------------------------------------ transform and load

def transform(raw: pd.DataFrame, mapping=None):
    """Raw RE2 log table -> (frame with the `logs` columns sorted by time, stats about what was derived)."""
    missing = RAW_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"logs.parquet is missing {sorted(missing)}; it has {list(raw.columns)}")

    ts_all = to_datetime(raw["timestamp"])
    containers_all = raw["container_name"].fillna("").astype(str)
    keep = ts_all.notna() & (containers_all != "")
    ts = ts_all[keep].reset_index(drop=True)
    containers = containers_all[keep].reset_index(drop=True)
    messages = raw["message"][keep].fillna("").astype(str).str.slice(0, MAX_MESSAGE_CHARS).reset_index(drop=True)

    counts = containers.value_counts()
    service_map = {c: normalize_service(c, mapping) for c in counts.index}
    service = containers.map(service_map)

    levels, how, types, rids, lats = [], [], [], [], []
    from_log = 0
    for i, m in enumerate(messages.tolist()):
        level, source = classify_level(m)
        levels.append(level)
        how.append(source)
        types.append(derive_error_type(level, m))
        rid = extract_request_id(m)
        from_log += rid is not None
        rids.append(rid or str(uuid.uuid5(_NS, str(i))))      # no id in the line: a unique placeholder
        lats.append(extract_latency_ms(m))

    frame = pd.DataFrame({
        "ts": ts, "service": service, "level": levels, "request_id": rids,
        "message": messages, "error_type": types, "latency_ms": pd.array(lats, dtype="Int64"),
    })[COLUMNS]
    frame = frame.sort_values("ts", kind="stable").reset_index(drop=True)

    stats = {
        "rows": len(frame),
        "dropped": int((~keep).sum()),
        "time_min": frame["ts"].min() if len(frame) else None,
        "time_max": frame["ts"].max() if len(frame) else None,
        "levels": Counter(levels),
        "level_source": Counter(how),
        "request_ids_from_logs": from_log,
        "with_latency": sum(v is not None for v in lats),
        "containers": {raw_name: (service_map[raw_name], int(n)) for raw_name, n in counts.items()},
    }
    return frame, stats


def read_case(case: Case) -> pd.DataFrame:
    return pd.read_parquet(case.logs_path)


def load_case(case: Case, *, truncate=True, mapping=None, chunksize=5000) -> dict:
    """Transform one case and insert it into the `logs` table (emptied first unless truncate=False)."""
    from sqlalchemy import text

    from ..db import engine

    frame, stats = transform(read_case(case), mapping)
    if frame.empty:
        raise ValueError(f"{case.name}: no usable log rows")
    if truncate:
        with engine.begin() as c:
            c.execute(text("TRUNCATE TABLE logs"))
    frame.to_sql("logs", engine, if_exists="append", index=False, chunksize=chunksize, method="multi")
    return stats


# ------------------------------------------------------------------ command line

def _load_mapping(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def _report(case: Case, frame: pd.DataFrame, stats: dict, mapping) -> str:
    lines = [f"case        {case.name}", f"truth       {case.service}  (fault: {case.fault})",
             f"log lines   {stats['rows']:,} kept, {stats['dropped']:,} dropped (bad timestamp or empty container)"]
    t0, t1 = stats["time_min"], stats["time_max"]
    inject = pd.Timestamp(case.inject_time, unit="s")
    lines += [f"time span   {t0} -> {t1}",
              f"injection   {inject}  ({(inject - t0).total_seconds() / 60:.1f} min after the first log line)",
              "",
              f"levels      {dict(stats['levels'])}",
              f"level from  {dict(stats['level_source'])}   (explicit = written in the line; hint = guessed)",
              f"request ids {stats['request_ids_from_logs']:,} read from the lines, the rest are unique placeholders",
              f"latency_ms  {stats['with_latency']:,} lines have a parsed duration",
              "", "containers -> services"]
    for raw, (svc, n) in sorted(stats["containers"].items(), key=lambda kv: -kv[1][1]):
        lines.append(f"  {raw:<45} -> {svc:<30} {n:>9,}")
    services = {svc for svc, _ in stats["containers"].values()}
    truth = normalize_service(case.service, mapping)
    lines.append("")
    lines.append(f"truth service '{truth}' " + ("is among the services above." if truth in services
                 else "is NOT among the services above: fix it with --service-map."))

    bad = frame[frame["level"] != "INFO"]
    lines += ["", f"top ERROR/WARN groups ({len(bad):,} lines):"]
    if bad.empty:
        lines.append("  none: the level heuristics found nothing, extend the rules in classify_level().")
    else:
        top = bad.groupby(["service", "level", "error_type"]).size().sort_values(ascending=False).head(15)
        for (svc, lvl, et), n in top.items():
            lines.append(f"  {svc:<30} {lvl:<5} {et:<40} {n:>8,}")
    for lvl in ("ERROR", "WARN", "INFO"):
        sample = frame[frame["level"] == lvl].head(3)
        lines += ["", f"first {lvl} lines:"] + [f"  [{r.service}] {r.message[:160]!r}" for r in sample.itertuples()]
    return "\n".join(lines)

def _pattern(message: str) -> str:
    p = _UUID.sub("<uuid>", message)
    return re.sub(r"\d+", "<n>", p)[:90]


def profile(case: Case, frame: pd.DataFrame, top: int = 8) -> str:
    """Diagnostic only: what changed in the logs after the fault was injected."""
    inject = pd.Timestamp(case.inject_time, unit="s")
    t0, t1 = frame["ts"].min(), frame["ts"].max()
    before_min = max((inject - t0).total_seconds() / 60, 1e-9)
    after_min = max((t1 - inject).total_seconds() / 60, 1e-9)

    work = frame[["ts", "service", "message"]].copy()
    work["after"] = work["ts"] >= inject
    work["pattern"] = work["message"].map(_pattern)

    def split(df):
        return df.rename(columns={False: "before", True: "after"}).reindex(
            columns=["before", "after"], fill_value=0)

    truth = normalize_service(case.service)
    out = [f"truth: {truth}   injected at {inject}   ({before_min:.0f} min before, {after_min:.0f} min after)",
           "", "lines per minute by service (before -> after):"]
    per_service = split(work.groupby(["service", "after"]).size().unstack(fill_value=0))
    for svc, r in per_service.iterrows():
        b, a = r["before"] / before_min, r["after"] / after_min
        change = f"{100 * (a / b - 1):+.0f}%" if b else "n/a"
        out.append(f"  {'*' if svc == truth else ' '} {svc:<28} {b:>9.1f} -> {a:>9.1f}   {change}")

    g = split(work.groupby(["service", "pattern", "after"]).size().unstack(fill_value=0))
    new_only = g[(g["before"] == 0) & (g["after"] >= 5)].sort_values("after", ascending=False).head(top)
    gone = g[(g["after"] == 0) & (g["before"] >= 5)].sort_values("before", ascending=False).head(top)
    out += ["", "message patterns that appear only after injection:"]
    out += [f"  {svc:<24} {int(r['after']):>8,}  {pat}" for (svc, pat), r in new_only.iterrows()] or ["  none"]
    out += ["", "message patterns that disappear after injection:"]
    out += [f"  {svc:<24} {int(r['before']):>8,}  {pat}" for (svc, pat), r in gone.iterrows()] or ["  none"]

    if truth in g.index.get_level_values("service"):
        t = g.xs(truth, level="service")
        delta = (t["after"] / after_min - t["before"] / before_min).abs().sort_values(ascending=False).head(top)
        out += ["", f"biggest rate changes inside {truth} (per minute, before -> after):"]
        for pat in delta.index:
            out.append(f"  {t.loc[pat, 'before'] / before_min:>8.1f} -> {t.loc[pat, 'after'] / after_min:>8.1f}  {pat}")
    return "\n".join(out)

def main(argv=None):
    ap = argparse.ArgumentParser(description="RCAEval RE2 log ingestion")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p, need_case=False):
        p.add_argument("--data", default=DEFAULT_DATA_DIR)
        p.add_argument("--dataset", nargs="+", default=["re2"], help="re2 (all), re2-ob, re2-ss, re2-tt")
        p.add_argument("--service-map", help="JSON file {raw container name: service name}")
        if need_case:
            p.add_argument("--case", required=True)

    p = sub.add_parser("download", help="fetch logs.parquet + inject_time.txt from Hugging Face")
    p.add_argument("--data", default=DEFAULT_DATA_DIR)
    p.add_argument("--dataset", nargs="+", default=["re2-ob"])
    p.add_argument("--case", nargs="+", help="download only these cases")

    p = sub.add_parser("list", help="list downloaded cases")
    add_common(p)
    p.add_argument("--faults", nargs="+")

    p = sub.add_parser("inspect", help="transform one case and print what was derived (no database)")
    add_common(p, need_case=True)

    p = sub.add_parser("load", help="empty the logs table and load one case")
    add_common(p, need_case=True)
    p.add_argument("--keep", action="store_true", help="do not empty the logs table first")

    p = sub.add_parser("profile", help="what changed in the logs after the injection (diagnostic only)")
    add_common(p, need_case=True)
    
    a = ap.parse_args(argv)

    if a.cmd == "download":
        download(a.dataset, a.data, a.case)
        print(f"downloaded to {a.data}")
        return

    cases = discover_cases(a.data, a.dataset)
    if a.cmd == "list":
        for c in select_cases(cases, faults=a.faults):
            print(f"{c.name:<48} {c.n_logs:>9,} lines   truth={c.service}  fault={c.fault}")
        print(f"{len(cases)} cases")
        return

    match = [c for c in cases if c.name == a.case]
    if not match:
        raise SystemExit(f"case {a.case!r} not found under {a.data}")
    case, mapping = match[0], _load_mapping(a.service_map)

    if a.cmd == "inspect":
        frame, stats = transform(read_case(case), mapping)
        print(_report(case, frame, stats, mapping))
    elif a.cmd == "profile":
        frame, _ = transform(read_case(case), mapping)
        print(profile(case, frame))
    else:
        stats = load_case(case, truncate=not a.keep, mapping=mapping)
        t0, t1 = stats["time_min"], stats["time_max"]
        print(f"loaded {stats['rows']:,} lines of {case.name}")
        print(f"search range for the investigator: {t0.floor('min')} -> {t1.floor('min') + pd.Timedelta(minutes=2)}")

if __name__ == "__main__":
    main()
