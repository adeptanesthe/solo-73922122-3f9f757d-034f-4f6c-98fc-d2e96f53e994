"""Tests for the simulated securities-lending batch fee drill.

Covers: fixed calendar selection/validation, return-batch cap rules,
missing-price return-first + backfill + immutable receipts, the cumulative
ceil-to-cent charge rule (including a zero charge), idempotent re-settlement,
thread-concurrent settlement exactly-once, and the clear-quotes-ends-drill
lifecycle.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.main import loans


def csv_file(content: str, name: str = "LEND.csv") -> dict:
    return {"file": (name, content.encode("utf-8"), "text/csv")}


# Three clean trading days, all 16:00 prints at 100 分.
THREE_DAYS = """trade_date,publish_time,price
2026-02-02,2026-02-02T16:00:00+08:00,100
2026-02-03,2026-02-03T16:00:00+08:00,100
2026-02-04,2026-02-04T16:00:00+08:00,100
"""

# Four days; D3 (2026-01-07) only has a 17:00 late quote -> cutoff missing.
MISSING_D3 = """trade_date,publish_time,price
2026-01-05,2026-01-05T16:00:00+08:00,100
2026-01-06,2026-01-06T16:00:00+08:00,101
2026-01-07,2026-01-07T17:00:00+08:00,106
2026-01-08,2026-01-08T16:00:00+08:00,103
"""

BACKFILL_D3_1600 = """trade_date,publish_time,price
2026-01-07,2026-01-07T16:00:00+08:00,105
"""

REVISE_D1_1629 = """trade_date,publish_time,price
2026-01-05,2026-01-05T16:29:00+08:00,999
"""


def open_loan(client, **over) -> dict:
    body = {
        "calendar_start": "2026-02-02",
        "calendar_end": "2026-02-04",
        "borrow_shares": 100,
        "daily_rate": 1,
    }
    body.update(over)
    resp = client.post("/api/loans", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


# --------------------------------------------------------------------------- #
# Calendar & opening
# --------------------------------------------------------------------------- #
def test_calendar_endpoint_lists_imported_trading_days(client):
    assert client.get("/api/calendar").json()["trading_days"] == []
    client.post("/api/batches", files=csv_file(THREE_DAYS))
    cal = client.get("/api/calendar").json()
    assert cal["symbol"] == "LEND" and cal["timezone"] == "+08:00"
    assert cal["trading_days"] == ["2026-02-02", "2026-02-03", "2026-02-04"]


def test_open_loan_requires_data_and_valid_parameters(client):
    assert client.post(
        "/api/loans",
        json={"calendar_start": "2026-02-02", "calendar_end": "2026-02-04",
              "borrow_shares": 10, "daily_rate": 1},
    ).status_code == 400

    client.post("/api/batches", files=csv_file(THREE_DAYS))

    bad = [
        {"calendar_start": "2026-02-02", "calendar_end": "2026-02-04",
         "borrow_shares": 0, "daily_rate": 1},
        {"calendar_start": "2026-02-02", "calendar_end": "2026-02-04",
         "borrow_shares": -3, "daily_rate": 1},
        {"calendar_start": "2026-02-02", "calendar_end": "2026-02-04",
         "borrow_shares": 10, "daily_rate": -1},
        {"calendar_start": "2026-02-09", "calendar_end": "2026-02-04",
         "borrow_shares": 10, "daily_rate": 1},
        {"calendar_start": "2026-02-02", "calendar_end": "2026-02-09",
         "borrow_shares": 10, "daily_rate": 1},
        {"calendar_start": "not-a-date", "calendar_end": "2026-02-04",
         "borrow_shares": 10, "daily_rate": 1},
        {"calendar_start": "2026-02-02", "calendar_end": "2026-02-04",
         "borrow_shares": "abc", "daily_rate": 1},
        {"calendar_start": "2026-02-02", "calendar_end": "2026-02-04",
         "borrow_shares": True, "daily_rate": 1},
    ]
    for body in bad:
        resp = client.post("/api/loans", json=body)
        assert resp.status_code == 400, (body, resp.text)

    missing = {"calendar_start": "2026-02-02", "calendar_end": "2026-02-04"}
    assert client.post("/api/loans", json=missing).status_code == 400

    loan = open_loan(client)
    assert loan["id"] == 1 and loan["status"] == "open"
    assert loan["calendar"] == ["2026-02-02", "2026-02-03", "2026-02-04"]
    assert loan["borrow_date"] == "2026-02-02"
    assert loan["borrow_shares"] == 100 and loan["daily_rate"] == 1
    assert loan["remaining_shares"] == 100 and loan["returned_shares"] == 0

    # one active drill at a time
    conflict = client.post(
        "/api/loans",
        json={"calendar_start": "2026-02-02", "calendar_end": "2026-02-04",
              "borrow_shares": 1, "daily_rate": 0},
    )
    assert conflict.status_code == 409


def test_explicit_calendar_must_be_contiguous_imported_segment(client):
    client.post("/api/batches", files=csv_file(THREE_DAYS))
    ok = client.post(
        "/api/loans",
        json={"calendar": ["2026-02-02", "2026-02-03"],
              "borrow_shares": 1, "daily_rate": 0},
    )
    assert ok.status_code == 200, ok.text
    # non-contiguous subset rejected
    resp = client.post(
        "/api/loans",
        json={"calendar": ["2026-02-02", "2026-02-04"],
              "borrow_shares": 1, "daily_rate": 0},
    )
    assert resp.status_code == 400 and "连续" in resp.json()["detail"]


# --------------------------------------------------------------------------- #
# Return registration
# --------------------------------------------------------------------------- #
def test_register_batches_cap_and_dates(client):
    client.post("/api/batches", files=csv_file(THREE_DAYS))
    loan = open_loan(client, borrow_shares=10)

    r1 = client.post(
        f"/api/loans/{loan['id']}/batches",
        json={"return_date": "2026-02-03", "shares": 6},
    )
    assert r1.status_code == 200, r1.text
    state = r1.json()
    assert state["returned_shares"] == 6 and state["remaining_shares"] == 4
    assert state["batches"][0]["status"] == "pending"

    r2 = client.post(
        "/api/loans/current/batches",
        json={"return_date": "2026-02-04", "shares": 4},
    )
    assert r2.status_code == 200 and r2.json()["remaining_shares"] == 0

    over = client.post(
        f"/api/loans/{loan['id']}/batches",
        json={"return_date": "2026-02-04", "shares": 1},
    )
    assert over.status_code == 409 and "超过借入量" in over.json()["detail"]

    bad_date = client.post(
        f"/api/loans/{loan['id']}/batches",
        json={"return_date": "2026-02-09", "shares": 1},
    )
    assert bad_date.status_code == 400 and "不在固定日历" in bad_date.json()["detail"]

    zero = client.post(
        f"/api/loans/{loan['id']}/batches",
        json={"return_date": "2026-02-03", "shares": 0},
    )
    assert zero.status_code == 400

    assert client.post("/api/loans/999/batches",
                       json={"return_date": "2026-02-03", "shares": 1}).status_code == 404


# --------------------------------------------------------------------------- #
# Core accounting: cumulative ceil with a zero charge
# --------------------------------------------------------------------------- #
def test_cumulative_ceil_rounding_can_produce_zero_charge(client):
    client.post("/api/batches", files=csv_file(THREE_DAYS))
    loan = open_loan(client, borrow_shares=10, daily_rate=1)
    lid = loan["id"]
    b1 = client.post(f"/api/loans/{lid}/batches",
                     json={"return_date": "2026-02-03", "shares": 1}).json()["batches"][-1]["id"]
    b2 = client.post(f"/api/loans/{lid}/batches",
                     json={"return_date": "2026-02-04", "shares": 1}).json()["batches"][-1]["id"]

    s1 = client.post(f"/api/loans/{lid}/batches/{b1}/settle")
    assert s1.status_code == 200, s1.text
    r1 = s1.json()
    assert r1["status"] == "settled" and r1["replayed"] is False
    rec1 = r1["receipt"]
    # batch 1: one day at 100 分, 1 share, rate 1/10000 -> exact 0.01 分 -> ceil 1
    assert rec1["batch_numerator"] == 100
    assert rec1["batch_exact_cents"] == "0.01"
    assert rec1["cum_rounded_cents"] == 1
    assert rec1["already_collected_cents"] == 0
    assert rec1["charged_cents"] == 1
    assert [l["trade_date"] for l in rec1["lines"]] == ["2026-02-02"]
    assert rec1["lines"][0]["publish_time"].endswith("T16:00:00+08:00")

    s2 = client.post(f"/api/loans/{lid}/batches/{b2}/settle")
    rec2 = s2.json()["receipt"]
    # batch 2 exact = 1*1*(100+100)/10000 = 0.02; cumulative exact 0.03 -> ceil 1
    # minus already collected 1 -> this charge is ZERO.
    assert rec2["batch_numerator"] == 200
    assert rec2["cum_numerator"] == 300
    assert rec2["cum_exact_cents"] == "0.03"
    assert rec2["cum_rounded_cents"] == 1
    assert rec2["already_collected_cents"] == 1
    assert rec2["charged_cents"] == 0
    assert rec2["charged_yuan"] == "0.00"

    state = client.get(f"/api/loans/{lid}").json()
    assert state["collected_cents"] == 1
    assert state["settled_count"] == 2
    assert [r["batch_id"] for r in state["receipts"]] == [b1, b2]

    # Re-settling batch 1 returns the original receipt unchanged.
    again = client.post(f"/api/loans/current/batches/{b1}/settle").json()
    assert again["replayed"] is True
    assert again["receipt"]["receipt_no"] == rec1["receipt_no"]
    assert again["receipt"]["issued_at"] == rec1["issued_at"]
    assert again["receipt"]["charged_cents"] == 1
    # collection did not move
    assert client.get(f"/api/loans/{lid}").json()["collected_cents"] == 1

    # Direct receipt endpoint works.
    got = client.get(f"/api/loans/{lid}/receipts/{b2}").json()
    assert got["receipt_no"] == rec2["receipt_no"] and got["charged_cents"] == 0
    assert client.get(f"/api/loans/{lid}/receipts/999").status_code == 404


def test_cumulative_ceil_positive_charge_and_exact_rational(client):
    data = """trade_date,publish_time,price
2026-03-02,2026-03-02T16:00:00+08:00,100
2026-03-03,2026-03-03T16:00:00+08:00,101
2026-03-04,2026-03-04T16:00:00+08:00,102
2026-03-05,2026-03-05T16:00:00+08:00,103
"""
    client.post("/api/batches", files=csv_file(data, "RATE.csv"))
    loan = client.post("/api/loans", json={
        "calendar_start": "2026-03-02", "calendar_end": "2026-03-05",
        "borrow_shares": 2000, "daily_rate": 10}).json()
    lid = loan["id"]
    ba = client.post(f"/api/loans/{lid}/batches",
                     json={"return_date": "2026-03-04", "shares": 1000}).json()["batches"][-1]["id"]
    bb = client.post(f"/api/loans/{lid}/batches",
                     json={"return_date": "2026-03-05", "shares": 500}).json()["batches"][-1]["id"]

    ra = client.post(f"/api/loans/{lid}/batches/{ba}/settle").json()["receipt"]
    # A window D1,D2: sum 201; 1000*10*201 = 2,010,000 -> 201.0000 分
    assert ra["batch_exact_cents"] == "201"
    assert ra["cum_rounded_cents"] == 201 and ra["charged_cents"] == 201
    assert [l["price"] for l in ra["lines"]] == [100, 101]

    rb = client.post(f"/api/loans/{lid}/batches/{bb}/settle").json()["receipt"]
    # B window D1..D3: sum 303; 500*10*303 = 1,515,000 -> 151.5 分
    # cumulative 352.5 -> ceil 353; charge 353 - 201 = 152
    assert rb["batch_exact_cents"] == "151.5"
    assert rb["cum_exact_cents"] == "352.5"
    assert rb["cum_rounded_cents"] == 353
    assert rb["already_collected_cents"] == 201
    assert rb["charged_cents"] == 152
    assert [l["price"] for l in rb["lines"]] == [100, 101, 102]
    assert client.get(f"/api/loans/{lid}").json()["collected_cents"] == 353


def test_zero_rate_issues_zero_charge_receipts(client):
    client.post("/api/batches", files=csv_file(THREE_DAYS))
    loan = open_loan(client, borrow_shares=5, daily_rate=0)
    lid = loan["id"]
    b = client.post(f"/api/loans/{lid}/batches",
                    json={"return_date": "2026-02-04", "shares": 5}).json()["batches"][-1]["id"]
    rec = client.post(f"/api/loans/{lid}/batches/{b}/settle").json()["receipt"]
    assert rec["batch_numerator"] == 0 and rec["charged_cents"] == 0
    assert rec["lines"] and all(l["price"] == 100 for l in rec["lines"])


# --------------------------------------------------------------------------- #
# Missing-price return first, backfill, receipt immutability
# --------------------------------------------------------------------------- #
def test_return_with_missing_price_then_backfill_and_immutable_receipt(client):
    client.post("/api/batches", files=csv_file(MISSING_D3, "MISS.csv"))
    loan = client.post("/api/loans", json={
        "calendar_start": "2026-01-05", "calendar_end": "2026-01-08",
        "borrow_shares": 1000, "daily_rate": 10}).json()
    lid = loan["id"]
    b1 = client.post(f"/api/loans/{lid}/batches",
                     json={"return_date": "2026-01-08", "shares": 200}).json()["batches"][-1]["id"]

    # First settlement attempt: D3 has only a 17:00 quote -> cutoff missing.
    pending = client.post(f"/api/loans/{lid}/batches/{b1}/settle")
    assert pending.status_code == 200, pending.text
    body = pending.json()
    assert body["status"] == "pending" and body["missing_days"] == ["2026-01-07"]
    assert body["replayed"] is False
    state = client.get(f"/api/loans/{lid}").json()
    batch = next(b for b in state["batches"] if b["id"] == b1)
    assert batch["status"] == "pending" and batch["missing_days"] == ["2026-01-07"]
    assert state["receipts"] == [] and state["collected_cents"] == 0

    # Return registration itself had succeeded despite missing prices.
    assert state["returned_shares"] == 200 and state["remaining_shares"] == 800

    # Backfill a 16:00 quote for D3 (new timestamp -> accepted).
    up = client.post("/api/batches", files=csv_file(BACKFILL_D3_1600, "MISS.csv"))
    assert up.status_code == 200, up.text
    assert up.json()["id"] == 2

    settled = client.post(f"/api/loans/{lid}/batches/{b1}/settle")
    assert settled.status_code == 200, settled.text
    result = settled.json()
    assert result["status"] == "settled" and result["replayed"] is False
    rec = result["receipt"]
    # Window D1,D2,D3 uses cutoff prices 100,101,105 (the 17:00 print ignored).
    assert [(l["trade_date"], l["price"]) for l in rec["lines"]] == [
        ("2026-01-05", 100), ("2026-01-06", 101), ("2026-01-07", 105),
    ]
    d3_line = rec["lines"][2]
    assert d3_line["publish_time"].endswith("T16:00:00+08:00")
    assert d3_line["source_batch_id"] == 2
    # 200 * 10 * 306 = 612,000 / 10000 = 61.2 -> ceil 62
    assert rec["batch_exact_cents"] == "61.2"
    assert rec["cum_rounded_cents"] == 62 and rec["charged_cents"] == 62
    receipt_no = rec["receipt_no"]
    issued_at = rec["issued_at"]

    # Backfill a later 16:29 quote for D1 that would change cutoff selection.
    assert client.post("/api/batches", files=csv_file(REVISE_D1_1629, "MISS.csv")).status_code == 200

    # Old receipt is untouched; re-settle returns the same frozen receipt.
    replay = client.post(f"/api/loans/{lid}/batches/{b1}/settle").json()
    assert replay["replayed"] is True
    assert replay["receipt"]["receipt_no"] == receipt_no
    assert replay["receipt"]["issued_at"] == issued_at
    assert [(l["price"]) for l in replay["receipt"]["lines"]] == [100, 101, 105]
    stored = client.get(f"/api/loans/{lid}/receipts/{b1}").json()
    assert stored["lines"][0]["price"] == 100
    assert stored["lines"][0]["publish_time"].endswith("T16:00:00+08:00")

    # A NEW batch settled afterwards DOES use the newly added 16:29 D1 print.
    b2 = client.post(f"/api/loans/{lid}/batches",
                     json={"return_date": "2026-01-06", "shares": 1}).json()["batches"][-1]["id"]
    rec2 = client.post(f"/api/loans/{lid}/batches/{b2}/settle").json()["receipt"]
    assert rec2["lines"][0]["price"] == 999
    assert rec2["lines"][0]["publish_time"].endswith("T16:29:00+08:00")
    # b2 num = 1*10*999 = 9990; cumulative 612000+9990 = 621990 -> ceil 63
    # charge = 63 - 62 = 1
    assert rec2["cum_rounded_cents"] == 63 and rec2["charged_cents"] == 1
    assert client.get(f"/api/loans/{lid}").json()["collected_cents"] == 63


def test_settle_unknown_batch_404(client):
    client.post("/api/batches", files=csv_file(THREE_DAYS))
    loan = open_loan(client)
    resp = client.post(f"/api/loans/{loan['id']}/batches/42/settle")
    assert resp.status_code == 404


# --------------------------------------------------------------------------- #
# Concurrency
# --------------------------------------------------------------------------- #
def test_concurrent_settlement_is_exactly_once_and_accounts_correctly(client):
    client.post("/api/batches", files=csv_file(THREE_DAYS))
    loan = open_loan(client, borrow_shares=100, daily_rate=1)
    lid = loan["id"]
    ids = []
    for ret, sh in [("2026-02-03", 1), ("2026-02-04", 1), ("2026-02-04", 1)]:
        b = client.post(f"/api/loans/{lid}/batches",
                        json={"return_date": ret, "shares": sh}).json()["batches"][-1]["id"]
        ids.append(b)
    assert ids == [1, 2, 3]

    # Fire every batch twice from independent threads at the service layer,
    # exactly as concurrent HTTP requests would enter the locked service.
    tasks = [(lid, bid) for bid in ids for _ in range(2)]
    results: list[dict] = []
    errors: list[Exception] = []

    def work(args):
        loan_id, batch_id = args
        try:
            return loans.settle(loan_id, batch_id)
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)
            raise

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(work, t) for t in tasks]
        for f in futs:
            results.append(f.result())

    assert not errors
    settled = [r for r in results if r["status"] == "settled"]
    assert len(settled) == 6
    firsts = [r for r in settled if r["replayed"] is False]
    replays = [r for r in settled if r["replayed"] is True]
    assert len(firsts) == 3 and len(replays) == 3

    # One receipt per batch, all with distinct receipt numbers.
    state = client.get(f"/api/loans/{lid}").json()
    assert state["settled_count"] == 3
    assert {r["batch_id"] for r in state["receipts"]} == {1, 2, 3}
    assert len({r["receipt_no"] for r in state["receipts"]}) == 3

    # Expected numerators: b1 window D1 sum100 -> 100; b2/b3 window D1+D2 sum200
    # each -> 200. Total 500 / 10000 = 0.05 分 -> ceil 1 分 collected.
    assert sum(r["charged_cents"] for r in state["receipts"]) == state["collected_cents"] == 1
    assert sum(r["batch_numerator"] for r in state["receipts"]) == 500

    # Every duplicate call returned the exact original receipt.
    for r in replays:
        bid = r["receipt"]["batch_id"]
        original = next(x for x in state["receipts"] if x["batch_id"] == bid)
        assert r["receipt"]["receipt_no"] == original["receipt_no"]
        assert r["receipt"]["issued_at"] == original["issued_at"]


# --------------------------------------------------------------------------- #
# Clear quotes ends the drill
# --------------------------------------------------------------------------- #
def test_clearing_quotes_ends_drill_but_keeps_receipts_and_allows_new_drill(client):
    client.post("/api/batches", files=csv_file(THREE_DAYS))
    loan = open_loan(client, borrow_shares=10, daily_rate=1)
    lid = loan["id"]
    bid = client.post(f"/api/loans/{lid}/batches",
                      json={"return_date": "2026-02-03", "shares": 2}).json()["batches"][-1]["id"]
    rec = client.post(f"/api/loans/{lid}/batches/{bid}/settle").json()["receipt"]

    cleared = client.delete("/api/state")
    assert cleared.status_code == 200
    assert cleared.json()["loan_ended"] == lid

    current = client.get("/api/loans/current").json()
    assert current["id"] == lid and current["status"] == "ended"
    assert "清空" in current["ended_reason"]

    # No further registrations or settlements on the ended drill.
    assert client.post(f"/api/loans/{lid}/batches",
                       json={"return_date": "2026-02-04", "shares": 1}).status_code == 409
    assert client.post(f"/api/loans/{lid}/batches/{bid}/settle").status_code == 409

    # Historical receipt remains queryable.
    got = client.get(f"/api/loans/{lid}/receipts/{bid}")
    assert got.status_code == 200 and got.json()["receipt_no"] == rec["receipt_no"]

    # Quotes are gone: opening without re-import fails.
    assert client.post("/api/loans", json={
        "calendar_start": "2026-02-02", "calendar_end": "2026-02-04",
        "borrow_shares": 1, "daily_rate": 0}).status_code == 400

    # Re-import and open a fresh drill; the old one is archived.
    client.post("/api/batches", files=csv_file(THREE_DAYS))
    new_loan = open_loan(client, borrow_shares=1, daily_rate=0)
    assert new_loan["id"] == lid + 1 and new_loan["status"] == "open"
    listed = client.get("/api/loans").json()
    assert {l["id"] for l in listed} == {lid, lid + 1}
    assert client.get("/api/loans/current").json()["id"] == lid + 1
    ok = client.post(f"/api/loans/{new_loan['id']}/batches",
                     json={"return_date": "2026-02-03", "shares": 1})
    assert ok.status_code == 200


def test_concurrent_lock_serialisers_mixed_operations_without_lost_updates(client):
    """Threads registering batches and settling must never exceed borrow cap."""
    client.post("/api/batches", files=csv_file(THREE_DAYS))
    loan = open_loan(client, borrow_shares=1000, daily_rate=1)
    lid = loan["id"]

    def register(i: int):
        return loans.register_batch(lid, "2026-02-04", 10)

    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(register, range(20)))  # 20 * 10 = 200 <= 1000

    state = loans.get_loan_dict(lid)
    assert state["batch_count"] == 20
    assert state["returned_shares"] == 200 and state["remaining_shares"] == 800

    # Over-cap registrations under contention are rejected atomically.
    def over(i: int):
        try:
            loans.register_batch(lid, "2026-02-04", 900)
            return "ok"
        except Exception as exc:
            return exc.status_code

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(over, range(8)))
    assert all(code == 409 for code in outcomes)
    assert loans.get_loan_dict(lid)["returned_shares"] == 200
