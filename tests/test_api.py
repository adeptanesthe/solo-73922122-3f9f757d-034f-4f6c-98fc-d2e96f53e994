"""End-to-end API tests via FastAPI TestClient."""

from __future__ import annotations

import io

import app.main as main_mod


def csv_file(content: str, name: str = "SAMPLE.csv") -> dict:
    return {"file": (name, io.BytesIO(content.encode("utf-8")), "text/csv")}


BASE = """trade_date,publish_time,price
2026-01-05,2026-01-05T16:00:00+08:00,100
2026-01-06,2026-01-06T16:00:00+08:00,101
2026-01-07,2026-01-07T16:00:00+08:00,102
2026-01-08,2026-01-08T16:00:00+08:00,103
2026-01-09,2026-01-09T16:00:00+08:00,101
2026-01-13,2026-01-13T16:00:00+08:00,104
2026-01-14,2026-01-14T16:00:00+08:00,105
2026-01-15,2026-01-15T16:00:00+08:00,104
2026-01-16,2026-01-16T16:00:00+08:00,103
2026-01-19,2026-01-19T16:00:00+08:00,102
2026-01-20,2026-01-20T16:00:00+08:00,101
"""

REVISIONS = """trade_date,publish_time,price
2026-01-09,2026-01-09T17:00:00+08:00,102
2026-01-12,2026-01-12T17:00:00+08:00,106
"""


# --------------------------------------------------------------------------- #
# Sample & ingestion
# --------------------------------------------------------------------------- #
def test_builtin_sample_loads_two_batches_with_expected_divergence(client):
    resp = client.post("/api/sample")
    assert resp.status_code == 200, resp.text
    batches = resp.json()
    assert [b["id"] for b in batches] == [1, 2]
    assert batches[0]["record_count"] == 11  # D6 missing on-time
    assert batches[1]["record_count"] == 2
    assert {b["symbol"] for b in batches} == {"SAMPLE"}
    assert {b["timezone"] for b in batches} == {"+08:00"}

    result = client.post("/api/replay?n=3").json()
    assert result["batch_ids"] == [1, 2]
    # D5 stays flat on both sides (102 == mean 102 is not a hold), so the
    # first position divergence is D6, where only the revised side has a quote.
    assert result["first_divergence"]["trade_date"] == "2026-01-12"
    d6 = result["first_divergence"]
    assert d6["cutoff_quote"]["price"] is None
    assert d6["revised_quote"]["price"] == 106
    assert d6["cutoff_position"] == 0 and d6["revised_position"] == 1
    rows = {r["trade_date"]: r for r in result["rows"]}
    d6row = rows["2026-01-12"]
    assert d6row["cutoff_price"] is None and d6row["revised_price"] == 106
    assert d6row["cutoff_missing_dates"] == ["2026-01-12"]
    # D5 detail: both sides flat, but they still use different quotes
    d5row = rows["2026-01-09"]
    assert d5row["cutoff_price"] == 101 and d5row["revised_price"] == 102


def test_sample_conflicts_when_data_exists(client):
    client.post("/api/sample")
    resp = client.post("/api/sample")
    assert resp.status_code == 409


def test_csv_roundtrip_and_listing(client):
    resp = client.post("/api/batches", files=csv_file(BASE))
    assert resp.status_code == 200, resp.text
    batch = resp.json()
    assert batch["id"] == 1 and batch["record_count"] == 11
    assert batch["symbol"] == "SAMPLE" and batch["timezone"] == "+08:00"

    quotes = client.get("/api/quotes").json()
    assert len(quotes) == 11
    assert quotes[0]["trade_date"] == "2026-01-05"
    assert quotes[0]["publish_time"].endswith("+08:00")
    assert all(isinstance(q["price"], int) for q in quotes)


def test_csv_validation_is_atomic(client):
    bad = BASE + "2026-01-21,2026-01-21T16:00:00+08:00,not-a-number\n"
    resp = client.post("/api/batches", files=csv_file(bad, "SAMPLE.csv"))
    assert resp.status_code == 400 and "整数" in resp.json()["detail"]
    assert client.get("/api/batches").json() == []

    missing_tz = "trade_date,publish_time,price\n2026-01-05,2026-01-05T16:00:00,100\n"
    resp = client.post("/api/batches", files=csv_file(missing_tz))
    assert resp.status_code == 400 and "时区" in resp.json()["detail"]

    bad_header = "date,time,price\n2026-01-05,2026-01-05T16:00:00+08:00,100\n"
    resp = client.post("/api/batches", files=csv_file(bad_header))
    assert resp.status_code == 400 and "表头" in resp.json()["detail"]

    empty = ""
    resp = client.post("/api/batches", files=csv_file(empty))
    assert resp.status_code == 400


def test_duplicate_timestamps_rejected_within_and_across_batches(client):
    assert client.post("/api/batches", files=csv_file(BASE)).status_code == 200
    dup_inside = (
        "trade_date,publish_time,price\n"
        "2026-02-02,2026-02-02T16:00:00+08:00,10\n"
        "2026-02-02,2026-02-02T16:00:00+08:00,11\n"
    )
    resp = client.post("/api/batches", files=csv_file(dup_inside, "SAMPLE.csv"))
    assert resp.status_code == 400 and "重复" in resp.json()["detail"]

    dup_cross = (
        "trade_date,publish_time,price\n"
        "2026-01-05,2026-01-05T16:00:00+08:00,100\n"
    )
    resp = client.post("/api/batches", files=csv_file(dup_cross, "SAMPLE.csv"))
    assert resp.status_code == 409 and "已存在" in resp.json()["detail"]
    # only the original batch exists
    assert [b["id"] for b in client.get("/api/batches").json()] == [1]


def test_symbol_and_timezone_must_stay_consistent(client):
    assert client.post("/api/batches", files=csv_file(BASE)).status_code == 200
    other_symbol = BASE.replace("2026-01-05", "2026-02-05").replace("2026-01-06", "2026-02-06")
    other_symbol = "trade_date,publish_time,price\n2026-02-05,2026-02-05T16:00:00+08:00,100\n"
    resp = client.post("/api/batches", files=csv_file(other_symbol, "OTHER.csv"))
    assert resp.status_code == 409 and "标的" in resp.json()["detail"]

    other_tz = "trade_date,publish_time,price\n2026-02-05,2026-02-05T16:00:00+00:00,100\n"
    resp = client.post("/api/batches", files=csv_file(other_tz, "SAMPLE.csv"))
    assert resp.status_code == 409 and "时区" in resp.json()["detail"]


# --------------------------------------------------------------------------- #
# Replay behaviour
# --------------------------------------------------------------------------- #
def test_replay_requires_data_and_valid_n(client):
    assert client.post("/api/replay?n=3").status_code == 400
    client.post("/api/batches", files=csv_file(BASE))
    assert client.post("/api/replay?n=0").status_code == 400
    assert client.post("/api/replay?n=-2").status_code == 400


def test_late_quote_self_test_end_to_end(client):
    """Self-test scenario 1: late quote changes one side and creates divergence."""
    client.post("/api/batches", files=csv_file(BASE, "SAMPLE.csv"))
    before = client.post("/api/replay?n=3").json()
    rows_before = {r["trade_date"]: r for r in before["rows"]}
    # before revisions, D5 cutoff == revised (both see 101), both flat
    d5 = rows_before["2026-01-09"]
    assert d5["cutoff_price"] == d5["revised_price"] == 101
    assert d5["cutoff_position"] == d5["revised_position"] == 0
    # D6 does not exist as a trading day yet (no quote at all)
    assert "2026-01-12" not in rows_before

    # import the late/revision batch
    resp = client.post("/api/batches", files=csv_file(REVISIONS, "SAMPLE.csv"))
    assert resp.status_code == 200 and resp.json()["id"] == 2

    after = client.post("/api/replay?n=3").json()
    assert after["batch_ids"] == [1, 2]
    rows_after = {r["trade_date"]: r for r in after["rows"]}
    d5b = rows_after["2026-01-09"]
    assert d5b["cutoff_price"] == 101 and d5b["revised_price"] == 102
    assert d5b["cutoff_source_batch_id"] == 1
    assert d5b["revised_source_batch_id"] == 2
    d6 = rows_after["2026-01-12"]
    assert d6["cutoff_price"] is None and d6["revised_price"] == 106
    assert d6["cutoff_rule"] == "carry"
    assert d6["cutoff_missing_dates"] == ["2026-01-12"]
    assert d6["revised_rule"] == "signal" and d6["revised_position"] == 1
    # first divergence is D6 (D5 stays flat on both sides)
    assert after["first_divergence"]["trade_date"] == "2026-01-12"
    detail = after["first_divergence"]
    assert detail["cutoff_quote"]["price"] is None
    assert detail["revised_quote"]["price"] == 106
    assert detail["revised_quote"]["source_batch_id"] == 2


def test_snapshot_isolation_appending_during_replay_keeps_old_result(client):
    """Self-test scenario 2: batches added after a replay don't change it."""
    client.post("/api/batches", files=csv_file(BASE, "SAMPLE.csv"))
    first = client.post("/api/replay?n=3").json()
    assert first["batch_ids"] == [1]
    first_rows = first["rows"]
    first_computed_at = first["computed_at"]

    # append a new batch (the revisions)
    client.post("/api/batches", files=csv_file(REVISIONS, "SAMPLE.csv"))
    # the stored last result must be unchanged
    last = client.get("/api/replay/last").json()
    assert last["batch_ids"] == [1]
    assert last["rows"] == first_rows
    assert last["computed_at"] == first_computed_at
    assert last["total_records"] == 11

    summary = client.get("/api/replay/last/summary").json()
    assert summary["batch_ids"] == [1]
    assert summary["row_count"] == len(first_rows)
    assert summary["first_divergence_date"] is None  # no divergence pre-revision

    # a fresh replay now sees both batches
    fresh = client.post("/api/replay?n=3").json()
    assert fresh["batch_ids"] == [1, 2]
    assert fresh["total_records"] == 13
    assert fresh["first_divergence"]["trade_date"] == "2026-01-12"


def test_failed_replay_keeps_last_result(client, monkeypatch):
    client.post("/api/batches", files=csv_file(BASE))
    good = client.post("/api/replay?n=3").json()

    def boom(*args, **kwargs):
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(main_mod, "run_replay", boom)
    resp = client.post("/api/replay?n=3")
    assert resp.status_code == 500
    assert "保留上次结果" in resp.json()["detail"]

    monkeypatch.undo()
    last = client.get("/api/replay/last").json()
    assert last["computed_at"] == good["computed_at"]
    assert last["rows"] == good["rows"]


def test_last_result_empty_and_reset(client):
    assert client.get("/api/replay/last").json() is None
    assert client.get("/api/replay/last/summary").json() is None
    client.post("/api/sample")
    replayed = client.post("/api/replay?n=2").json()
    assert client.get("/api/replay/last").json()["n"] == 2

    client.delete("/api/state")
    assert client.get("/api/batches").json() == []
    assert client.get("/api/quotes").json() == []
    # reset clears imported data but keeps the last successful replay result
    last = client.get("/api/replay/last").json()
    assert last["computed_at"] == replayed["computed_at"]
    # replay on empty store fails and the preserved result stays untouched
    assert client.post("/api/replay?n=2").status_code == 400
    assert client.get("/api/replay/last").json()["computed_at"] == replayed["computed_at"]


def test_index_page_served(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "离线均线回放" in resp.text
