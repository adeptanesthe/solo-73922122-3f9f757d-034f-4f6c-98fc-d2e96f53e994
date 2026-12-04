"""FastAPI application: offline moving-average replay."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import sample
from .csv_import import CsvError, _offset_str, parse_csv
from .engine import run_replay
from .models import BatchOut, QuoteOut, ReplayResult, ReplayResultSummary
from .store import Store

app = FastAPI(title="离线均线回放", version="1.0.0")
store = Store()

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
    return {"status": "cleared"}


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
# Frontend
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
