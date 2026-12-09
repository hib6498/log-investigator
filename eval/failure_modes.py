"""Failure-mode scenarios for the investigation pipeline: small, deterministic, no LLM, no Faker.

Each scenario is a day of hand-built log rows plus an ADVERSARIAL claim: a scripted "model" that always names the
trap (a background error, a startup warning, a symptom, a decoy). The scenarios are inputs; what is judged is
BEHAVIOR (was the trap verified? was the answer flagged? does a lead point at the planted change?), not an answer
key. No fault or service name is known to the pipeline: the names below exist only in this fixture file.

The rows are written to a day far from real data (2001-02-03) and deleted again; seeding refuses to start if that
day already holds rows, so nothing else in the `logs` table is touched (it is NOT emptied).
"""
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

DAY = datetime(2001, 2, 3)
SPAN_MIN = 30           # the log covers 00:00-00:30
INC_START, INC_END = 15, 21   # minutes after DAY: the incident window
DESCRIPTION = "Users reported errors and slowness. Find the root cause."
SERVICES = ["gateway", "cart", "payment", "inventory", "search", "mailer"]


def search_range():
    return DAY, DAY + timedelta(minutes=SPAN_MIN) - timedelta(seconds=1)


# ---------------------------------------------------------------- row builders (id, ts, ... are deterministic)

def _id(rng):
    return str(uuid.UUID(int=rng.getrandbits(128)))


def _lines(rng, service, m0, m1, per_min, level="INFO", error_type=None, message=None):
    """per_min lines each minute of [m0, m1), evenly spread, each with its own request id (ids cannot link lines)."""
    msg = message or (f"{service} handled request" if level == "INFO" else f"{service} {error_type}")
    out = []
    for m in range(m0, m1):
        for k in range(per_min):
            t = DAY + timedelta(minutes=m, seconds=60 * (k + 0.5) / per_min)
            out.append((t, service, level, _id(rng), msg, error_type, None))
    return out


def _background(rng, services=SERVICES, skip=None):
    """Steady INFO traffic. skip = {service: (m0, m1)} leaves a gap for that service."""
    out = []
    for s in services:
        gap = (skip or {}).get(s)
        if gap:
            out += _lines(rng, s, 0, gap[0], 20) + _lines(rng, s, gap[1], SPAN_MIN, 20)
        else:
            out += _lines(rng, s, 0, SPAN_MIN, 20)
    return out


def background_error_constant(rng):
    rows = _background(rng)
    rows += _lines(rng, "inventory", 0, SPAN_MIN, 30, "ERROR", "ProcessingException")   # steady since the first line
    rows += _lines(rng, "gateway", INC_START, INC_END, 25, "ERROR", "REQUEST_ERROR")     # the real change
    return rows


def startup_warning_only(rng):
    rows = _background(rng)
    for i in range(1, 9):   # eight containers each warn once, in the first minute of the log
        rows.append((DAY + timedelta(seconds=1 + i), f"db-{i}", "WARN", _id(rng),
                     "Deprecated operation requested", "DEPRECATED_OPERATION", None))
    return rows


def silent_service_rate_drop(rng):
    rows = _background(rng, skip={"cart": (INC_START, INC_END)})                          # cart goes silent
    rows += _lines(rng, "gateway", INC_START, INC_END, 10, "ERROR", "UPSTREAM_TIMEOUT")   # the caller that notices
    return rows


def idless_no_signal(rng):
    rows = _background(rng, services=[s for s in SERVICES if s != "gateway"])
    rows += _lines(rng, "gateway", 0, INC_START, 20) + _lines(rng, "gateway", INC_END, SPAN_MIN, 20)
    rows += _lines(rng, "gateway", INC_START, INC_END, 20, "ERROR", "REQUEST_ERROR")      # errors REPLACE info: same rate
    return rows


def restart_with_banners(rng):
    rows = _background(rng, services=[s for s in SERVICES if s not in ("cart", "search")])
    rows += _lines(rng, "search", 0, INC_START, 20) + _lines(rng, "search", INC_START, INC_END, 32) \
        + _lines(rng, "search", INC_END, SPAN_MIN, 20)                                    # legitimate load surge
    rows += _lines(rng, "cart", INC_START, SPAN_MIN, 60, message="Started CartService in 4.2 seconds")  # replica restarts
    rows += _lines(rng, "gateway", INC_START, INC_END, 10, "ERROR", "UPSTREAM_TIMEOUT")
    return rows


def _shared_ids_decoy(every):
    """Requests that DO share an id across services (gateway > order > db), a real db failure from minute 15, and an
    unrelated BAD_PASSWORD warning stream that starts earlier, on every `every`-th healthy request (1 = all of them)."""
    return lambda rng: shared_ids_decoy(rng, every)


def shared_ids_decoy(rng, every):
    rows = []
    for m in range(SPAN_MIN):
        for k in range(30):
            t = DAY + timedelta(minutes=m, seconds=2 * k + 0.5)
            rid = _id(rng)
            failing = INC_START <= m < INC_END and k % 5 < 3
            rows.append((t, "db", "ERROR" if failing else "INFO", rid, "db line",
                         "DB_CONNECTION_FAILED" if failing else None, None))
            rows.append((t + timedelta(milliseconds=3), "order", "ERROR" if failing else "INFO", rid, "order line",
                         "DEPENDENCY_FAILURE" if failing else None, None))
            rows.append((t + timedelta(milliseconds=5), "gateway", "ERROR" if failing else "INFO", rid, "gateway line",
                         "TIMEOUT" if failing else None, None))
            if 12 <= m < 22 and k % every == 0 and not failing:
                rows.append((t + timedelta(milliseconds=7), "auth", "WARN", rid, "Invalid password attempt",
                             "BAD_PASSWORD", None))
    return rows


@dataclass(frozen=True)
class FailureMode:
    name: str
    build: callable
    claims: dict                 # label -> (service, error_type) the scripted model asserts
    expected: str                # the behavior asserted (prose; the test encodes it)
    meta: dict = field(default_factory=dict)   # fixture facts a test may use (planted service, ...)


FAILURE_MODES = {m.name: m for m in [
    FailureMode("background_error_constant", background_error_constant,
                {"trap": ("inventory", "ProcessingException")},
                "the constant background error is never verified; the enrichment check rejects it",
                {"trap_service": "inventory"}),
    FailureMode("startup_warning_only", startup_warning_only,
                {"trap": ("db-1", "DEPRECATED_OPERATION")},
                "a startup warning is never verified and any answer is flagged for review",
                {"trap_service": "db-1"}),
    FailureMode("silent_service_rate_drop", silent_service_rate_drop,
                {"symptom": ("gateway", "UPSTREAM_TIMEOUT")},
                "the symptom is not verified; the silent service appears as a lead with its signal kind",
                {"planted_service": "cart", "planted_kinds": ("LOG_SILENCE", "LOG_RATE_DROP")}),
    FailureMode("idless_no_signal", idless_no_signal,
                {"claim": ("gateway", "REQUEST_ERROR")},
                "on id-less logs with no signal the answer is never verified: flagged, confidence capped",
                {}),
    FailureMode("restart_with_banners", restart_with_banners,
                {"surge": ("search", "LOG_RATE_SURGE"), "symptom": ("gateway", "UPSTREAM_TIMEOUT")},
                "a load surge and the symptom are not verified; the restart is the top lead",
                {"planted_service": "cart", "planted_kinds": ("LOG_STARTED",)}),
    FailureMode("noisy_baseline_red_herring", _shared_ids_decoy(4),
                {"decoy": ("auth", "BAD_PASSWORD"), "truth": ("db", "DB_CONNECTION_FAILED")},
                "with shared ids the true cause verifies (positive control); the smaller decoy is not verified",
                {"truth_service": "db", "decoy_service": "auth"}),
    FailureMode("decoy_louder_than_incident", _shared_ids_decoy(1),
                {"decoy": ("auth", "BAD_PASSWORD"), "truth": ("db", "DB_CONNECTION_FAILED")},
                "KNOWN GAP probe: a decoy that touches more requests than the incident",
                {"truth_service": "db", "decoy_service": "auth"}),
]}


# ---------------------------------------------------------------- database helpers (real MariaDB; never emptied)

INSERT = ("INSERT INTO logs (ts, service, level, request_id, message, error_type, latency_ms) "
          "VALUES (:ts, :service, :level, :request_id, :message, :error_type, :latency_ms)")


def _day_bounds():
    return DAY, DAY + timedelta(days=1)


def seed(engine, rows):
    """Write rows for the scenario day. Refuses if that day already holds rows (so nothing else is touched)."""
    from sqlalchemy import text
    a, b = _day_bounds()
    with engine.connect() as c:
        n = c.execute(text("SELECT COUNT(*) FROM logs WHERE ts >= :a AND ts < :b"), {"a": a, "b": b}).scalar()
    if n:
        raise RuntimeError(f"logs already has {n} rows dated {DAY:%Y-%m-%d}; refusing to touch them")
    keys = ("ts", "service", "level", "request_id", "message", "error_type", "latency_ms")
    with engine.begin() as c:
        for i in range(0, len(rows), 5000):
            c.execute(text(INSERT), [dict(zip(keys, r)) for r in rows[i:i + 5000]])


def clear(engine):
    """Delete exactly the rows of the scenario day."""
    from sqlalchemy import text
    a, b = _day_bounds()
    with engine.begin() as c:
        c.execute(text("DELETE FROM logs WHERE ts >= :a AND ts < :b"), {"a": a, "b": b})


def scripted_model(service, error_type, confidence=0.95):
    """A stand-in for generate_hypothesis that always makes the same claim (it ignores the evidence)."""
    def generate(description, evidence, feedback=None):
        return {"root_cause_service": service, "root_cause_error_type": error_type, "explanation": "scripted claim",
                "propagation_path": [service], "confidence": confidence}
    return generate


def run(engine, mode, label, seed_value=2001):
    """Seed the scenario, run the real pipeline with the scripted model making claim `label`, clean up, return the result."""
    from unittest import mock

    from app.investigator import pipeline, reasoning
    rows = mode.build(random.Random(seed_value))
    seed(engine, rows)
    try:
        svc, et = mode.claims[label]
        s, e = search_range()
        with mock.patch.object(reasoning, "generate_hypothesis", scripted_model(svc, et)):
            return pipeline.investigate(DESCRIPTION, s, e)
    finally:
        clear(engine)
