"""FastAPI application: offline moving-average replay + lending fee drill."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import sample
from .csv_import import CsvError, _offset_str, parse_csv
from .engine import run_replay
from .lending import LoanError, LoanService
from .models import BatchOut, QuoteOut, ReplayResult, ReplayResultSummary
from .store import Store

app = FastAPI(title="离线回放工作台（均线回放 + 借券结费演练）", version="2.0.0")
store = Store()
loans = LoanService(store)

# Latest successful replay. A failed replay never overwrites this.
_last_result: dict | None = None

STATIC_DIR = Path(__file__).parent / "static"


# --------------------------------------------------------------------------- #
# Data ingestion
# --------------------------------------------------------------------------- #
@app.post("/api/sample", response_model=list[BatchOut])
def load_builtin_sample() -> list[dict]:
    """Load the two built-in synthetic batches (only on an empty store)."""
    with store.lock:
        if store.list_batches():
            raise HTTPException(
                status_code=409,
                detail="已存在导入批次；请先清空数据再载入内置样例",
            )
        created = []
        for filename, content in (
            (sample.ON_TIME_BATCH_NAME + ".csv", sample.on_time_csv()),
            (sample.REVISION_BATCH_NAME + ".csv", sample.revision_csv()),
        ):
            rows = parse_csv(content.encode("utf-8"))
            created.append(store.add_batch(filename, sample.SYMBOL, rows))
        return created


@app.post("/api/batches", response_model=BatchOut)
async def upload_batch(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传文件为空")
    try:
        rows = parse_csv(content)  # full validation first — atomic on failure
    except CsvError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    filename = file.filename or "uploaded.csv"
    symbol = Path(filename).stem
    with store.lock:
        if store.symbol is not None and symbol != store.symbol:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"批次标的 {symbol!r} 与已导入标的 {store.symbol!r} 不一致；"
                    "本页仅回放同一标的，请清空后重新导入"
                ),
            )
        offset = _offset_str(rows[0].publish_dt)
        if store.timezone is not None and offset != store.timezone:
            raise HTTPException(
                status_code=409,
                detail=f"文件时区 {offset} 与已有数据时区 {store.timezone} 不一致；同一标的必须使用同一时区",
            )
        existing = store.existing_keys()
        duplicates = [
            (d.isoformat(), dt.isoformat()) for (d, dt) in existing.intersection(
                {(r.trade_date, r.publish_dt) for r in rows}
            )
        ]
        if duplicates:
            raise HTTPException(
                status_code=409,
                detail=f"以下（交易日, 发布时间）已存在，重复导入被拒绝：{duplicates}",
            )
        return store.add_batch(filename, symbol, rows)


@app.get("/api/batches", response_model=list[BatchOut])
def list_batches() -> list[dict]:
    with store.lock:
        return store.list_batches()


@app.get("/api/quotes", response_model=list[QuoteOut])
def list_quotes() -> list[dict]:
    with store.lock:
        return store.quotes()


@app.delete("/api/state")
def reset_state() -> dict:
    with store.lock:
        store.reset()
        # 清空行情即结束本次借券演练（回执保留在已结束的演练记录中可查）。
        ended = loans.end_active("已清空全部行情（DELETE /api/state），本次演练结束")
    return {
        "status": "cleared",
        "loan_ended": ended.id if ended is not None else None,
    }


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #
@app.post("/api/replay", response_model=ReplayResult)
def replay(n: int) -> dict:
    global _last_result
    if n <= 0:
        raise HTTPException(status_code=400, detail="N 必须为正整数")
    with store.lock:
        records = store.records_snapshot()
        batch_ids = store.batch_ids()
        batches = store.list_batches()
        symbol = store.symbol
        tz = store.timezone
    if not records:
        raise HTTPException(status_code=400, detail="尚未导入任何报价批次")

    try:
        result = run_replay(records, n=n, batch_ids=batch_ids)
    except Exception as exc:  # keep the previous result untouched
        raise HTTPException(status_code=500, detail=f"回放失败，已保留上次结果：{exc}") from exc

    result["computed_at"] = datetime.now(timezone.utc).isoformat()
    result["symbol"] = symbol
    result["timezone"] = tz
    result["total_records"] = len(records)
    result["batches"] = batches
    _last_result = result
    return result


@app.get("/api/replay/last", response_model=ReplayResult | None)
def last_replay() -> dict | None:
    return _last_result


@app.get("/api/replay/last/summary", response_model=ReplayResultSummary | None)
def last_replay_summary() -> dict | None:
    if _last_result is None:
        return None
    r = _last_result
    return {
        "n": r["n"],
        "batch_ids": r["batch_ids"],
        "computed_at": r["computed_at"],
        "symbol": r["symbol"],
        "timezone": r["timezone"],
        "total_records": r["total_records"],
        "row_count": len(r["rows"]),
        "first_divergence_date": r["first_divergence"]["trade_date"]
        if r["first_divergence"]
        else None,
        "batches": r["batches"],
    }


# --------------------------------------------------------------------------- #
# Securities-lending batch fee drill
# --------------------------------------------------------------------------- #
async def _payload(request: Request) -> dict[str, Any]:
    """Accept a JSON body, or fall back to query/form parameters."""
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("application/json"):
        try:
            data = await request.json()
        except Exception:
            data = None
        if isinstance(data, dict):
            return data
    if ctype.startswith("application/x-www-form-urlencoded"):
        form = await request.form()
        return dict(form)
    # No JSON body (e.g. POST with query string only).
    return dict(request.query_params)


def _as_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise HTTPException(status_code=400, detail=f"{field} 必须为整数")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{field} 必须为整数，收到 {value!r}") from exc


def _loan_error(exc: LoanError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=str(exc))


@app.get("/api/calendar")
def get_calendar() -> dict:
    """Imported trading days available to anchor the fixed loan calendar."""
    return loans.calendar_info()


@app.post("/api/loans")
async def open_loan(request: Request) -> dict:
    """Open one simulated lending loan against a fixed calendar segment."""
    data = await _payload(request)
    start = data.get("calendar_start") or data.get("start_date") or data.get("start")
    end = data.get("calendar_end") or data.get("end_date") or data.get("end")
    shares_raw = data.get("borrow_shares", data.get("shares"))
    rate_raw = data.get("daily_rate", data.get("rate"))
    if shares_raw is None or rate_raw is None:
        raise HTTPException(
            status_code=400,
            detail="缺少必填字段 borrow_shares（借入股数）与 daily_rate（日费率，万分之一单位）",
        )
    explicit = data.get("calendar") or data.get("calendar_days") or data.get("trading_days")
    if isinstance(explicit, str):
        explicit = [d.strip() for d in explicit.split(",") if d.strip()]
    try:
        return loans.open_loan(
            calendar_start=str(start) if start is not None else None,
            calendar_end=str(end) if end is not None else None,
            borrow_shares=_as_int(shares_raw, "borrow_shares"),
            daily_rate=_as_int(rate_raw, "daily_rate"),
            explicit_calendar=explicit,
        )
    except LoanError as exc:
        raise _loan_error(exc) from exc


@app.get("/api/loans")
def list_loans() -> list[dict]:
    return loans.list_loans()


@app.get("/api/loans/current")
def current_loan() -> dict | None:
    return loans.current_dict()


@app.get("/api/loans/{loan_id:int}")
def get_loan(loan_id: int) -> dict:
    try:
        return loans.get_loan_dict(loan_id)
    except LoanError as exc:
        raise _loan_error(exc) from exc


@app.post("/api/loans/{loan_id:int}/batches")
async def register_batch(loan_id: int, request: Request) -> dict:
    """Register one return batch (missing prices are allowed)."""
    data = await _payload(request)
    return_date = data.get("return_date") or data.get("date")
    shares_raw = data.get("shares") or data.get("return_shares")
    if return_date is None or shares_raw is None:
        raise HTTPException(
            status_code=400, detail="缺少必填字段 return_date（还券日）与 shares（股数）"
        )
    try:
        return loans.register_batch(
            loan_id, str(return_date), _as_int(shares_raw, "shares")
        )
    except LoanError as exc:
        raise _loan_error(exc) from exc


@app.post("/api/loans/current/batches")
async def register_current_batch(request: Request) -> dict:
    current = loans.current_dict()
    if current is None:
        raise HTTPException(status_code=404, detail="当前没有借券演练，请先 POST /api/loans 开券")
    return await register_batch(current["id"], request)


@app.post("/api/loans/{loan_id:int}/batches/{batch_id:int}/settle")
def settle_batch(loan_id: int, batch_id: int) -> dict:
    """Settle one batch; concurrent calls are serialised by the service lock."""
    try:
        return loans.settle(loan_id, batch_id)
    except LoanError as exc:
        raise _loan_error(exc) from exc


@app.post("/api/loans/current/batches/{batch_id}/settle")
def settle_current_batch(batch_id: int) -> dict:
    current = loans.current_dict()
    if current is None:
        raise HTTPException(status_code=404, detail="当前没有借券演练，请先开券")
    return settle_batch(current["id"], batch_id)


@app.post("/api/loans/{loan_id:int}/settle")
async def settle_by_body(loan_id: int, request: Request) -> dict:
    """Alternative settlement route: batch id supplied in the payload."""
    data = await _payload(request)
    batch_raw = data.get("batch_id") or data.get("batch")
    if batch_raw is None:
        raise HTTPException(status_code=400, detail="缺少必填字段 batch_id")
    return settle_batch(loan_id, _as_int(batch_raw, "batch_id"))


@app.get("/api/loans/{loan_id:int}/receipts")
def list_receipts(loan_id: int) -> list[dict]:
    try:
        return loans.receipts(loan_id)
    except LoanError as exc:
        raise _loan_error(exc) from exc


@app.get("/api/loans/{loan_id:int}/receipts/{batch_id:int}")
def get_receipt(loan_id: int, batch_id: int) -> dict:
    try:
        return loans.receipt(loan_id, batch_id)
    except LoanError as exc:
        raise _loan_error(exc) from exc


# --------------------------------------------------------------------------- #
# Frontend
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
