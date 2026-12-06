"""Unit tests for app.ingest.rcaeval: no database, no network, no dataset files."""
from pathlib import Path

import pandas as pd
import pytest

from app.ingest.rcaeval import (
    COLUMNS,
    Case,
    classify_level,
    derive_error_type,
    extract_latency_ms,
    extract_request_id,
    normalize_service,
    parse_case_name,
    resolve_datasets,
    select_cases,
    to_datetime,
    transform,
)


# ---------------------------------------------------------------- case names and selection

def test_parse_case_name():
    assert parse_case_name("re2tt_ts-order-service_cpu_1") == ("re2tt", "ts-order-service", "cpu", 1)
    assert parse_case_name("re2ob_adservice_delay_3") == ("re2ob", "adservice", "delay", 3)


def test_parse_case_name_rejects_other_names():
    with pytest.raises(ValueError):
        parse_case_name("metrics")


def test_resolve_datasets():
    assert resolve_datasets(None) == ["re2-ob", "re2-ss", "re2-tt"]
    assert resolve_datasets(["re2"]) == ["re2-ob", "re2-ss", "re2-tt"]
    assert resolve_datasets(["re2-tt"]) == ["re2-tt"]
    with pytest.raises(ValueError):
        resolve_datasets(["re1-ob"])


def _case(name, dataset, service, fault, rep):
    return Case(name, dataset, service, fault, rep, 1_700_000_000, Path("x"), 1000)


def test_select_cases_per_group_is_deterministic():
    cases = [_case(f"re2ob_{s}_{f}_{r}", "re2-ob", s, f, r)
             for s in ("adservice", "cartservice") for f in ("cpu", "mem") for r in (1, 2, 3)]
    a = select_cases(cases, per_group=2, seed=1)
    b = select_cases(cases, per_group=2, seed=1)
    assert [c.name for c in a] == [c.name for c in b]
    assert len(a) == 4                                   # 2 cases for each of the 2 faults
    assert {c.fault for c in a} == {"cpu", "mem"}


def test_select_cases_filters():
    cases = [_case("re2ob_adservice_cpu_1", "re2-ob", "adservice", "cpu", 1),
             _case("re2ob_adservice_mem_1", "re2-ob", "adservice", "mem", 1),
             _case("re2ob_cartservice_cpu_1", "re2-ob", "cartservice", "cpu", 1)]
    assert [c.name for c in select_cases(cases, faults=["cpu"], services=["cartservice"])] == ["re2ob_cartservice_cpu_1"]
    assert len(select_cases(cases, limit=2, seed=0)) == 2


# ---------------------------------------------------------------- service names and timestamps

def test_normalize_service():
    assert normalize_service("AdService") == "adservice"
    assert normalize_service("ts-order-service") == "ts-order-service"
    assert normalize_service("k8s_server_cartservice-6d4f8b9c7d-x7k2p_default_abc_0") == "cartservice"
    assert normalize_service("cartservice-6d4f8b9c7d-x7k2p") == "cartservice"
    assert normalize_service("redis-cart-0") == "redis-cart"
    assert normalize_service("weird", {"weird": "adservice"}) == "adservice"


def test_to_datetime_detects_the_unit():
    expected = pd.Timestamp(1685202688, unit="s")
    assert to_datetime(pd.Series([1685202688])).iloc[0] == expected
    assert to_datetime(pd.Series([1685202688 * 1000])).iloc[0] == expected
    assert to_datetime(pd.Series([1685202688 * 10**9])).iloc[0] == expected


# ---------------------------------------------------------------- level

@pytest.mark.parametrize("message, level, how", [
    ('{"level":"error","msg":"boom"}', "ERROR", "explicit"),
    ('time="2023" level=warning msg="x"', "WARN", "explicit"),
    ('{"level":50,"msg":"x"}', "ERROR", "explicit"),
    ("2023-10-01 12:00:00.123 ERROR 1 --- [nio-8080-exec-1] c.f.Foo : Failed to x", "ERROR", "explicit"),
    ("INFO: started server on port 8080", "INFO", "explicit"),
    ("java.net.SocketTimeoutException: Read timed out", "ERROR", "hint"),
    ("request failed with status 503", "ERROR", "hint"),
    ("status=404 not found", "WARN", "hint"),
    ("retrying connection in 5s", "WARN", "hint"),
    ("no errors found", "INFO", "default"),
    ("GET /cart 200 12ms", "INFO", "default"),
])
def test_classify_level(message, level, how):
    assert classify_level(message) == (level, how)


# ---------------------------------------------------------------- error_type

@pytest.mark.parametrize("level, message, expected", [
    ("INFO", "all good", None),
    ("ERROR", "rpc error: code = Unavailable desc = connection error", "GRPC_UNAVAILABLE"),
    ("ERROR", "rpc error: code = DeadlineExceeded desc = x", "GRPC_DEADLINE_EXCEEDED"),
    ("ERROR", "java.net.SocketTimeoutException: Read timed out", "SocketTimeoutException"),
    ("ERROR", "dial tcp 10.0.0.1:3306: connect: connection refused", "CONNECTION_REFUSED"),
    ("WARN", "upstream request timeout", "TIMEOUT"),
    ("ERROR", "HTTP/1.1 status 503 returned", "HTTP_503"),
    ("ERROR", "failed to get product 1234 from catalog", "FAILED_TO_GET_PRODUCT"),
    ("ERROR", "2023-10-01 12:00:00.123 ERROR 1 --- [nio-8080-exec-1] c.f.Foo : Failed to charge card",
     "FAILED_TO_CHARGE_CARD"),
    ("ERROR", '{"level":"error","msg":"cart lookup failed","error":"redis unavailable"}', "UNAVAILABLE"),
])
def test_derive_error_type(level, message, expected):
    assert derive_error_type(level, message) == expected


# ---------------------------------------------------------------- request id and latency

def test_extract_request_id():
    assert extract_request_id("trace_id=4bf92f3577b34da6a3ce929d0e0e4736 done") == "4bf92f35-77b3-4da6-a3ce-929d0e0e4736"
    rid = extract_request_id('{"traceID":"00f067aa0ba902b7","msg":"x"}')
    assert rid is not None and len(rid) == 36 and rid.endswith("67aa0ba902b7")
    assert extract_request_id("nothing to see") is None


def test_extract_latency_ms():
    assert extract_latency_ms("request took 12ms") == 12
    assert extract_latency_ms("duration=1.5s") == 1500
    assert extract_latency_ms("elapsed=3600001ms") is None      # above the one-hour cap
    assert extract_latency_ms("nothing to see") is None


# ---------------------------------------------------------------- transform

def _raw():
    return pd.DataFrame({
        "timestamp": [1685202700, 1685202690, 1685202695, 1685202699],
        "container_name": ["cartservice", "adservice", "cartservice", ""],
        "message": ["INFO ok", "ERROR rpc error: code = Unavailable desc = x", "plain line", "dropped"],
    })


def test_transform_builds_the_logs_columns_sorted_by_time():
    frame, stats = transform(_raw())
    assert list(frame.columns) == COLUMNS
    assert frame["ts"].is_monotonic_increasing
    assert stats["rows"] == 3 and stats["dropped"] == 1        # the empty container is dropped
    first = frame.iloc[0]
    assert (first.service, first.level, first.error_type) == ("adservice", "ERROR", "GRPC_UNAVAILABLE")
    assert frame["request_id"].nunique() == 3                  # unique placeholders
    assert stats["levels"]["ERROR"] == 1
    assert stats["containers"]["cartservice"] == ("cartservice", 2)


def test_transform_reports_a_schema_mismatch():
    with pytest.raises(ValueError, match="missing"):
        transform(pd.DataFrame({"time": [1], "message": ["x"]}))
