"""Unit tests for eval.rcaeval_sweep: pure pandas, no database, no dataset files."""
import pandas as pd

from eval.rcaeval_sweep import build_summary, case_row, deviations


def frame(rows):
    """rows: {service: (lines_before, lines_after)}"""
    return pd.DataFrame([{"service": s, "n_before": nb, "n_after": na, "bad_before": 0, "bad_after": 0}
                         for s, (nb, na) in rows.items()])


FLAT = {s: (1000, 1000) for s in ("a", "b", "c", "d")}


def test_deviations_are_zero_for_flat_logs():
    gaps, started = deviations(frame({**FLAT, "t": (1000, 1000)}), 10, 10)
    assert set(gaps) == {"a", "b", "c", "d", "t"} and all(g == 0 for g in gaps.values()) and started == set()


def test_deviation_is_relative_to_the_other_services():
    gaps, _ = deviations(frame({**{s: (1000, 700) for s in "abcd"}, "t": (1000, 200)}), 10, 10)
    assert gaps["t"] == -50.0 and gaps["a"] == 0.0              # everyone -30 %, t -80 %


def test_started_and_tiny_services():
    gaps, started = deviations(frame({**FLAT, "new": (0, 500), "tiny": (5, 900), "late": (0, 10)}), 10, 10)
    assert started == {"new"} and "tiny" not in gaps and "late" not in gaps and "new" not in gaps


def test_case_row_ranks_the_true_service_among_outliers():
    row = case_row(frame({**FLAT, "t": (1000, 700), "x": (1000, 400)}), "t", 10, 10)
    assert row["truth_gap_rank"] == 2 and row["truth_gap"] < 0     # x deviates more
    assert row["n_usable"] == 6


def test_a_started_truth_is_the_top_outlier_and_is_counted():
    row = case_row(frame({**FLAT, "t": (0, 500)}), "t", 10, 10)
    assert row["truth_gap_rank"] == 1 and row["n_usable"] == 5 and row["truth_gap"] is None


def test_an_absent_truth_has_no_rank():
    row = case_row(frame(FLAT), "t", 10, 10)
    assert row["truth_gap_rank"] is None and row["rank_g20_l30"] is None and row["n_g20_l30"] == 0


def test_thresholds_move_the_candidates():
    row = case_row(frame({**FLAT, "t": (1000, 750)}), "t", 10, 10)           # -25 points
    assert row["rank_g10_l30"] == 1 and row["rank_g20_l30"] == 1
    assert row["rank_g30_l30"] is None and row["n_g30_l30"] == 0 and row["n_g40_l30"] == 0


def test_a_higher_minimum_of_lines_drops_small_services():
    row = case_row(frame({**FLAT, "t": (60, 20)}), "t", 10, 10)
    assert row["rank_g20_l30"] == 1 and row["rank_g20_l100"] is None


def rows():
    base = {"dataset": "re2-ob", "n_logs": 1}
    keys = lambda rank, n: {f"rank_g{int(g)}_l{l}": rank for g in (10, 15, 20, 30, 40) for l in (30, 100)} | \
                           {f"n_g{int(g)}_l{l}": n for g in (10, 15, 20, 30, 40) for l in (30, 100)}  # noqa: E731
    return [
        {**base, "fault": "loss", "case": "a", "truth": "x", "klass": "answerable", "n_usable": 5,
         "truth_gap_rank": 1, **keys(1, 1)},
        {**base, "fault": "cpu", "case": "b", "truth": "x", "klass": "none", "n_usable": 5,
         "truth_gap_rank": 3, **keys(None, 0)},
        {**base, "dataset": "re2-ss", "fault": "cpu", "case": "c", "truth": "x", "klass": "absent", "n_usable": 4,
         "truth_gap_rank": None, **keys(None, 2)},
    ]


def test_summary_reports_the_split_the_outlier_check_and_the_sweep():
    text = build_summary(rows())
    assert "| re2-ob | 1 | 1 | 0 | 2 |" in text and "| re2-ss | 0 | 0 | 1 | 1 |" in text
    assert "| ALL | 2 | 1/2 (50.0 %) |" in text and "| loss | 1 | 1/1 (100.0 %) |" in text
    assert "| gap >= 20* | 30 | 1/1 (100.0 %) | 1/2 (50.0 %) |" in text


def test_summary_survives_cases_without_any_measurements():
    only_labels = [{"dataset": "re2-ob", "fault": "cpu", "case": "a", "truth": "x", "klass": "absent", "n_logs": 1}]
    text = build_summary(only_labels)
    assert "| re2-ob | 0 | 0 | 1 | 1 |" in text
