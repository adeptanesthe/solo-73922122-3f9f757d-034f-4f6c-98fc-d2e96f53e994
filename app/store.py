"""Thread-safe in-memory data store."""

from __future__ import annotations

import threading
from datetime import datetime, timezone

from .csv_import import ParsedRow, _offset_str
from .engine import Record


class Store:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: list[Record] = []
        self._batches: dict[int, dict] = {}
        self._next_batch_id = 1
        self._next_seq = 1
        self._symbol: str | None = None
        self._timezone: str | None = None

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def reset(self) -> None:
        with self._lock:
            self._records.clear()
            self._batches.clear()
            self._next_batch_id = 1
            self._next_seq = 1
            self._symbol = None
            self._timezone = None

    @property
    def symbol(self) -> str | None:
        return self._symbol

    @property
    def timezone(self) -> str | None:
        return self._timezone

    def add_batch(self, filename: str, symbol: str, rows: list[ParsedRow]) -> dict:
        """Caller must hold ``self.lock`` and have finished full validation."""
        offset = _offset_str(rows[0].publish_dt)
        if self._symbol is None:
            self._symbol = symbol
            self._timezone = offset
        batch_id = self._next_batch_id
        self._next_batch_id += 1
        for row in rows:
            self._records.append(
                Record(
                    seq=self._next_seq,
                    batch_id=batch_id,
                    trade_date=row.trade_date,
                    publish_dt=row.publish_dt,
                    price=row.price,
                )
            )
            self._next_seq += 1
        batch = {
            "id": batch_id,
            "filename": filename,
            "symbol": symbol,
            "timezone": offset,
            "record_count": len(rows),
            "imported_at": datetime.now(timezone.utc).isoformat(),
        }
        self._batches[batch_id] = batch
        return batch

    def list_batches(self) -> list[dict]:
        return [dict(self._batches[k]) for k in sorted(self._batches)]

    def records_snapshot(self) -> list[Record]:
        return list(self._records)

    def existing_keys(self) -> set[tuple]:
        return {(r.trade_date, r.publish_dt) for r in self._records}

    def batch_ids(self) -> list[int]:
        return sorted(self._batches)

    def get_batch(self, batch_id: int) -> dict | None:
        b = self._batches.get(batch_id)
        return dict(b) if b else None

    def quotes(self) -> list[dict]:
        out = []
        for r in sorted(self._records, key=lambda x: (x.trade_date, x.publish_dt, x.seq)):
            out.append(
                {
                    "seq": r.seq,
                    "batch_id": r.batch_id,
                    "trade_date": r.trade_date.isoformat(),
                    "publish_time": r.publish_dt.isoformat(),
                    "price": r.price,
                }
            )
        return out

    def count_records(self) -> int:
        return len(self._records)
