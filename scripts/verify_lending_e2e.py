"""Live E2E verification for the lending drill against a running uvicorn.

Trials required by the task:
  1. 缺价先还券: register a return batch whose accrual window contains a day
     with no 16:30 cutoff quote -> settle reports missing days and stays
     pending; backfill the quote; settle produces the frozen receipt.
  2. 并发结费: fire duplicate concurrent settle requests for several batches;
     verify exactly-once receipts, cumulative ceil accounting and idempotent
     replay. Also checks receipt immutability after a later quote revision
     and that clearing quotes ends the drill.

Run (after `docker compose up --build` or `uvicorn app.main:app`):
    pip install httpx
    python3 scripts/verify_lending_e2e.py [base_url]   # default http://127.0.0.1:8000
"""
from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
LOCK = threading.Lock()
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, ok, detail))
    mark = "PASS" if ok else "FAIL"
    with LOCK:
        print(f"[{mark}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        raise AssertionError(f"check failed: {name} {detail}")


def section(t: str) -> None:
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def upload_csv(client: httpx.Client, filename: str, content: str) -> dict:
    r = client.post(
        "/api/batches",
        files={"file": (filename, content.encode("utf-8"), "text/csv")},
    )
    assert r.status_code == 200, r.text
    return r.json()


D6_BACKFILL = """trade_date,publish_time,price
2026-01-12,2026-01-12T16:00:00+08:00,105
"""
D1_REVISION = """trade_date,publish_time,price
2026-01-05,2026-01-05T16:29:00+08:00,999
"""


def main() -> None:
    with httpx.Client(base_url=BASE, timeout=30) as c:
        # wait for server
        for _ in range(50):
            try:
                if c.get("/api/batches").status_code == 200:
                    break
            except Exception:
                pass
            import time
            time.sleep(0.3)

        section("0. 重置并载入内置样例（2 批次 / 13 条报价 / 12 个交易日）")
        c.delete("/api/state")
        r = c.post("/api/sample")
        check("load sample 2 batches", r.status_code == 200 and len(r.json()) == 2,
              f"status={r.status_code}")
        cal = c.get("/api/calendar").json()
        print("calendar:", cal["trading_days"])
        check("calendar has 12 days", len(cal["trading_days"]) == 12)

        section("1. 开借券演练：日历 2026-01-05 ~ 2026-01-14（8 个交易日，含截时缺价的 D6=01-12）")
        r = c.post("/api/loans", json={
            "calendar_start": "2026-01-05", "calendar_end": "2026-01-14",
            "borrow_shares": 2000, "daily_rate": 10,
        })
        check("open loan", r.status_code == 200, r.text[:200])
        loan = r.json()
        lid = loan["id"]
        print(f"loan #{lid}, calendar={loan['calendar']}")

        section("2. 登记还券批次（A 的窗口含缺价日 D6；D 窗口完整，先结一张旧回执）")
        def reg(ret: str, sh: int) -> int:
            rr = c.post(f"/api/loans/{lid}/batches", json={"return_date": ret, "shares": sh})
            assert rr.status_code == 200, rr.text
            return rr.json()["batches"][-1]["id"]

        bid_a = reg("2026-01-14", 500)   # window D1..D7 includes D6 missing
        bid_d = reg("2026-01-08", 100)   # window D1..D3 complete
        bid_b = reg("2026-01-09", 300)   # window D1..D4
        bid_c = reg("2026-01-13", 200)   # window D1..D6
        print("batch ids: A=%s D=%s B=%s C=%s" % (bid_a, bid_d, bid_b, bid_c))
        st = c.get(f"/api/loans/{lid}").json()
        check("registered 4 batches, returned 1100/2000",
              st["batch_count"] == 4 and st["returned_shares"] == 1100
              and st["remaining_shares"] == 900,
              f"returned={st['returned_shares']} remaining={st['remaining_shares']}")

        section("3. 缺价先还券：先结 A -> 应列出缺日 2026-01-12 并保留待结")
        r = c.post(f"/api/loans/{lid}/batches/{bid_a}/settle")
        body = r.json()
        print("settle A before backfill:", body.get("status"), body.get("missing_days"))
        check("A pending with missing D6",
              r.status_code == 200 and body["status"] == "pending"
              and body["missing_days"] == ["2026-01-12"], str(body.get("missing_days")))
        st = c.get(f"/api/loans/{lid}").json()
        ba = next(b for b in st["batches"] if b["id"] == bid_a)
        check("A stays pending in loan view with missing day",
              ba["status"] == "pending" and ba["missing_days"] == ["2026-01-12"])
        check("no receipt/charge while pending", st["receipts"] == [] and st["collected_cents"] == 0)

        section("4. 先结 D（窗口 D1-D3 价 100/101/102）-> 旧回执，实收 ceil(30.3)=31 分")
        rd = c.post(f"/api/loans/{lid}/batches/{bid_d}/settle").json()["receipt"]
        print_receipt(rd)
        check("D charge 31", rd["charged_cents"] == 31 and rd["cum_rounded_cents"] == 31,
              f"charged={rd['charged_cents']} exact={rd['batch_exact_cents']}")
        d_issued = rd["issued_at"]

        section("5. 补录 D6 的 16:00 报价 105（同名 SAMPLE.csv 上传，发布时间不重复）")
        b3 = upload_csv(c, "SAMPLE.csv", D6_BACKFILL)
        print("backfill batch:", b3["id"], b3["filename"], b3["record_count"], "record")
        check("backfill accepted as batch #3", b3["id"] == 3)
        q = c.get("/api/quotes").json()
        d6 = [x for x in q if x["trade_date"] == "2026-01-12"]
        print("D6 quotes now:", [(x["publish_time"], x["price"], x["batch_id"]) for x in d6])

        section("6. 重新结 A -> 成功；D6 用补录的 16:00 价 105；累计含 D 后本次收 358 分")
        ra = c.post(f"/api/loans/{lid}/batches/{bid_a}/settle").json()["receipt"]
        print_receipt(ra)
        d6_line = next(l for l in ra["lines"] if l["trade_date"] == "2026-01-12")
        check("A uses backfilled D6 16:00 price 105",
              d6_line["price"] == 105 and d6_line["publish_time"].endswith("T16:00:00+08:00")
              and d6_line["source_batch_id"] == 3, str(d6_line))
        # num_A=500*10*716=3,580,000; cum with D (303,000) = 3,883,000 -> ceil 389;
        # already collected 31 -> A charge 358.
        check("A cumulative ceil charge 358",
              ra["batch_numerator"] == 3_580_000 and ra["cum_numerator"] == 3_883_000
              and ra["cum_rounded_cents"] == 389 and ra["already_collected_cents"] == 31
              and ra["charged_cents"] == 358,
              f"cum_round={ra['cum_rounded_cents']} charge={ra['charged_cents']}")

        section("7. 再补一条 D1 的 16:29 报价 999（用于验证旧回执不改、新批次用新价）")
        b4 = upload_csv(c, "SAMPLE.csv", D1_REVISION)
        check("D1 revision accepted as batch #4", b4["id"] == 4)

        section("8. 并发结费：A/B/C/D 各发 2 个请求（共 8 个并发）")
        targets = [bid_a, bid_d, bid_b, bid_c]
        tasks = [(b, i) for b in targets for i in range(2)]

        def hit(bid: int) -> dict:
            with httpx.Client(base_url=BASE, timeout=30) as cc:
                resp = cc.post(f"/api/loans/{lid}/batches/{bid}/settle")
                return {"bid": bid, "code": resp.status_code, "body": resp.json()}

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(hit, [t[0] for t in tasks]))
        for o in outcomes:
            b = o["body"]
            if b.get("status") == "settled":
                print(f"  batch #{o['bid']}: HTTP {o['code']} settled "
                      f"replayed={b['replayed']} receipt={b['receipt']['receipt_no']} "
                      f"charge={b['receipt']['charged_cents']}")
            else:
                print(f"  batch #{o['bid']}: HTTP {o['code']} {b.get('status')} missing={b.get('missing_days')}")
        check("all concurrent requests HTTP 200", all(o["code"] == 200 for o in outcomes))
        replays = [o for o in outcomes if o["body"].get("replayed") is True]
        fresh = [o for o in outcomes if o["body"].get("replayed") is False]
        # A and D already had receipts -> their 4 calls are replays; B/C pairs -> 2 fresh + 2 replay
        check("exactly 2 fresh settlements (B,C) and 6 replays",
              len(fresh) == 2 and len(replays) == 6,
              f"fresh={len(fresh)} replay={len(replays)}")

        st = c.get(f"/api/loans/{lid}").json()
        print("\n--- final receipts ---")
        for r in st["receipts"]:
            print_receipt(r, verbose=False)
        check("exactly 4 receipts, one per batch", len(st["receipts"]) == 4)
        check("receipt numbers unique", len({r["receipt_no"] for r in st["receipts"]}) == 4)
        # Total numerators: D 303000 + A 3580000 + B(999-based) 3915000 + C 3022000 = 10,820,000
        check("final collected == ceil(total 10,820,000/10000) = 1082 分",
              st["collected_cents"] == 1082, f"collected={st['collected_cents']}")
        check("sum of receipt charges == collected",
              sum(r["charged_cents"] for r in st["receipts"]) == st["collected_cents"] == 1082)
        check("remaining shares still 900", st["remaining_shares"] == 900)

        section("9. 回执不可变：D 的旧回执仍用 D1=100@16:00；重办返回原回执")
        rd2 = c.get(f"/api/loans/{lid}/receipts/{bid_d}").json()
        line1 = rd2["lines"][0]
        check("old D receipt keeps D1 price 100 / 16:00 (not 999/16:29)",
              line1["price"] == 100 and line1["publish_time"].endswith("T16:00:00+08:00"),
              str(line1))
        again = c.post(f"/api/loans/{lid}/batches/{bid_d}/settle").json()
        check("re-settle D returns original receipt (same issued_at)",
              again["replayed"] is True and again["receipt"]["issued_at"] == d_issued
              and again["receipt"]["receipt_no"] == rd["receipt_no"])

        section("10. 清空行情 -> 演练结束；登记/结费被拒；回执仍可查；页面含新面板")
        cleared = c.delete("/api/state").json()
        check("DELETE /api/state reports ended loan", cleared.get("loan_ended") == lid, str(cleared))
        cur = c.get("/api/loans/current").json()
        check("current loan marked ended", cur["status"] == "ended" and "清空" in (cur["ended_reason"] or ""))
        r1 = c.post(f"/api/loans/{lid}/batches", json={"return_date": "2026-01-14", "shares": 1})
        r2 = c.post(f"/api/loans/{lid}/batches/{bid_b}/settle")
        check("register after end -> 409", r1.status_code == 409, f"got {r1.status_code}")
        check("settle after end -> 409", r2.status_code == 409, f"got {r2.status_code}")
        rr = c.get(f"/api/loans/{lid}/receipts/{bid_a}")
        check("receipt still queryable after clear", rr.status_code == 200 and rr.json()["charged_cents"] == 358)
        page = c.get("/").text
        check("served page contains lending panel", "借券分批结费" in page and "btn-settle-all" in page)

    section("SUMMARY")
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    print(f"{passed}/{len(CHECKS)} checks passed")
    if passed != len(CHECKS):
        sys.exit(1)
    print("LIVE E2E TRIAL OK")


def print_receipt(r: dict, verbose: bool = True) -> None:
    print(f"  回执 {r['receipt_no']} 批次#{r['batch_id']} 还券={r['return_date']} "
          f"股数={r['shares']} 费率={r['daily_rate']}/10000")
    if verbose:
        for l in r["lines"]:
            print(f"      {l['trade_date']}  price={l['price']}分  "
                  f"pub={l['publish_time']}  batch=#{l['source_batch_id']} seq=#{l['source_seq']}")
    print(f"      本批精确={r['batch_exact_cents']}分 (num={r['batch_numerator']})  "
          f"累计精确={r['cum_exact_cents']}分 取整={r['cum_rounded_cents']}分  "
          f"已收={r['already_collected_cents']} 本次实收={r['charged_cents']}分 (¥{r['charged_yuan']})")


if __name__ == "__main__":
    main()
