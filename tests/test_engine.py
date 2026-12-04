"""Unit tests for the replay engine (pure functions, no HTTP)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from app.engine import CUTOFF_TIME, Record, run_replay

TZ = timezone(timedelta(hours=8))


def rec(seq: int, day: str, price: int, hour: int = 16, minute: int = 0, batch: int = 1) -> Record:
    d = date.fromisoformat(day)
    return Record(
        seq=seq,
        batch_id=batch,
        trade_date=d,
        publish_dt=datetime.combine(d, datetime.min.time(), TZ).replace(hour=hour, minute=minute),
        price=price,
    )


def by_day(result: dict) -> dict:
    return {row["trade_date"]: row for row in result["rows"]}


def test_initial_position_flat_and_insufficient_history_carries_flat():
    # N=3 but only 3 days exist -> never enough history -> always flat
    records = [rec(1, "2026-01-05", 100), rec(2, "2026-01-06", 200), rec(3, "2026-01-07", 300)]
    result = run_replay(records, n=3, batch_ids=[1])
    assert all(row["cutoff_position"] == 0 for row in result["rows"])
    assert all(row["revised_position"] == 0 for row in result["rows"])
    assert all(row["cutoff_rule"] == "carry" for row in result["rows"])
    assert result["first_divergence"] is None


def test_strict_greater_than_mean_holds_otherwise_flat():
    # N=1: day2 price 101 > prev 100 -> hold; day3 price 101 == prev 101 -> flat
    records = [rec(1, "2026-01-05", 100), rec(2, "2026-01-06", 101), rec(3, "2026-01-07", 101)]
    rows = by_day(run_replay(records, n=1, batch_ids=[1]))
    assert rows["2026-01-05"]["revised_position"] == 0  # no history -> carry flat
    assert rows["2026-01-06"]["revised_position"] == 1
    assert rows["2026-01-07"]["revised_position"] == 0  # equal is NOT greater
    assert rows["2026-01-07"]["revised_mean"] == pytest.approx(101.0)


def test_cutoff_ignores_late_quote_and_revised_uses_it():
    # Day 2: 16:00 print 101, then a late 17:00 revision to 102.
    # N=1: cutoff sees 101 > 100 -> hold; revised sees 102 > 100 -> hold too.
    # Then add a third day without quotes to test missing carry.
    records = [
        rec(1, "2026-01-05", 100),
        rec(2, "2026-01-06", 101),
        rec(3, "2026-01-06", 102, hour=17, batch=2),
    ]
    rows = by_day(run_replay(records, n=1, batch_ids=[1, 2]))
    d2 = rows["2026-01-06"]
    assert d2["cutoff_price"] == 101
    assert d2["cutoff_publish_time"].endswith("16:00:00+08:00")
    assert d2["cutoff_source_batch_id"] == 1
    assert d2["revised_price"] == 102
    assert d2["revised_source_batch_id"] == 2
    assert d2["cutoff_position"] == d2["revised_position"] == 1


def test_late_downward_revision_creates_first_divergence():
    # N=3 sample-like series; D5 on-time 101 revised down to 102? Use values
    # where cutoff holds but revised stays flat.
    records = [
        rec(1, "2026-01-05", 100),
        rec(2, "2026-01-06", 101),
        rec(3, "2026-01-07", 102),
        rec(4, "2026-01-08", 103),
        rec(5, "2026-01-09", 104),                       # 16:00 print
        rec(6, "2026-01-09", 102, hour=17, batch=2),     # late revision
    ]
    result = run_replay(records, n=3, batch_ids=[1, 2])
    rows = by_day(result)
    d5 = rows["2026-01-09"]
    # mean of D2..D4 = 102. cutoff 104 > 102 -> hold; revised 102 == 102 -> flat
    assert d5["cutoff_price"] == 104 and d5["cutoff_position"] == 1
    assert d5["revised_price"] == 102 and d5["revised_position"] == 0
    assert result["first_divergence"]["trade_date"] == "2026-01-09"
    detail = result["first_divergence"]
    assert detail["cutoff_quote"]["price"] == 104
    assert detail["revised_quote"]["price"] == 102
    assert detail["revised_quote"]["source_batch_id"] == 2
    assert [w["trade_date"] for w in detail["cutoff_window"]] == [
        "2026-01-06", "2026-01-07", "2026-01-08",
    ]
    assert detail["cutoff_missing_dates"] == []
    assert detail["revised_missing_dates"] == []


def test_missing_current_day_carries_previous_position():
    # D4 16:30 cutoff has no quote (only a late 17:00 print) -> cutoff side
    # carries the previous position; revised side evaluates the signal.
    records = [
        rec(1, "2026-01-05", 100),
        rec(2, "2026-01-06", 101),
        rec(3, "2026-01-07", 102),
        rec(4, "2026-01-08", 103, hour=16),  # hold: 103 > mean(100,101,102)=101
        rec(5, "2026-01-09", 200, hour=17),  # invisible at 16:30 on D5
        rec(6, "2026-01-12", 50, hour=16),
    ]
    rows = by_day(run_replay(records, n=3, batch_ids=[1]))
    gap = rows["2026-01-09"]
    assert gap["cutoff_price"] is None and gap["revised_price"] == 200
    assert gap["cutoff_rule"] == "carry" and gap["revised_rule"] == "signal"
    assert gap["cutoff_position"] == 1  # carried from D4 hold
    assert gap["revised_position"] == 1  # 200 > mean(101,102,103)=102
    assert gap["cutoff_missing_dates"] == ["2026-01-09"]
    # Next day cutoff window still contains the D5 missing date -> carry again
    nxt = rows["2026-01-12"]
    assert nxt["cutoff_rule"] == "carry"
    assert nxt["cutoff_position"] == 1
    assert nxt["cutoff_missing_dates"] == ["2026-01-09"]
    # Revised side has every window price: 50 <= mean(102,103,200)=135 -> flat
    assert nxt["revised_rule"] == "signal" and nxt["revised_position"] == 0
    assert nxt["revised_missing_dates"] == []


def test_cutoff_side_missing_but_revised_has_late_quote():
    records = [
        rec(1, "2026-01-05", 100),
        rec(2, "2026-01-06", 100),
        rec(3, "2026-01-07", 100),
        # D4 only has a 17:00 quote -> cutoff side missing, revised side sees 103
        rec(4, "2026-01-08", 103, hour=17),
    ]
    rows = by_day(run_replay(records, n=3, batch_ids=[1]))
    d4 = rows["2026-01-08"]
    assert d4["cutoff_price"] is None
    assert d4["cutoff_rule"] == "carry" and d4["cutoff_position"] == 0
    assert d4["revised_price"] == 103 and d4["revised_rule"] == "signal"
    assert d4["revised_position"] == 1
    assert d4["cutoff_missing_dates"] == ["2026-01-08"]
    assert d4["revised_missing_dates"] == []


def test_cutoff_boundary_16_30_inclusive():
    records = [
        rec(1, "2026-01-05", 100),
        rec(2, "2026-01-06", 100),
        rec(3, "2026-01-07", 100),
        rec(4, "2026-01-08", 101, hour=16, minute=30),  # exactly 16:30 counts
        rec(5, "2026-01-08", 102, hour=16, minute=31),  # one minute late
    ]
    rows = by_day(run_replay(records, n=3, batch_ids=[1]))
    d4 = rows["2026-01-08"]
    assert d4["cutoff_price"] == 101
    assert d4["revised_price"] == 102
    assert CUTOFF_TIME.hour == 16 and CUTOFF_TIME.minute == 30


def test_replay_requires_records():
    with pytest.raises(ValueError):
        run_replay([], n=3, batch_ids=[])
