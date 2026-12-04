"""CSV quote parsing and strict validation.

Expected format (UTF-8, header required)::

    trade_date,publish_time,price
    2026-01-05,2026-01-05T16:00:00+08:00,100

Rules:

* ``trade_date`` is an ISO calendar date;
* ``publish_time`` is an ISO-8601 timestamp carrying the same UTC offset for
  every row of every batch of one symbol (the application keeps one shared
  timezone);
* ``price`` is a non-negative integer;
* duplicate (trade_date, publish_time) pairs — inside one file or against an
  already imported batch — are rejected so tie-breaking never has to pick
  between identical timestamps.

Validation covers the whole file before any state change, so a rejected
upload never creates a partial batch.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date, datetime

EXPECTED_HEADER = ["trade_date", "publish_time", "price"]


@dataclass(frozen=True)
class ParsedRow:
    trade_date: date
    publish_dt: datetime
    price: int


class CsvError(ValueError):
    pass


def parse_csv(content: bytes) -> list[ParsedRow]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CsvError("文件不是有效的 UTF-8 文本") from exc

    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise CsvError("CSV 文件为空") from exc
    if [h.strip().lower() for h in header] != EXPECTED_HEADER:
        raise CsvError(f"表头必须为 {','.join(EXPECTED_HEADER)}，实际为 {','.join(header)}")

    rows: list[ParsedRow] = []
    seen: set[tuple[date, datetime]] = set()
    timezone_offset: str | None = None
    for line_no, raw in enumerate(reader, start=2):
        if not raw or all(not cell.strip() for cell in raw):
            continue  # tolerate blank lines
        if len(raw) != 3:
            raise CsvError(f"第 {line_no} 行字段数不是 3：{raw}")
        date_text, time_text, price_text = (cell.strip() for cell in raw)
        try:
            trade_date = date.fromisoformat(date_text)
        except ValueError as exc:
            raise CsvError(f"第 {line_no} 行交易日格式错误：{date_text!r}，应为 YYYY-MM-DD") from exc
        try:
            publish_dt = datetime.fromisoformat(time_text)
        except ValueError as exc:
            raise CsvError(
                f"第 {line_no} 行发布时间格式错误：{time_text!r}，应为带时区的 ISO-8601 时间"
            ) from exc
        if publish_dt.tzinfo is None or publish_dt.utcoffset() is None:
            raise CsvError(f"第 {line_no} 行发布时间缺少时区信息：{time_text!r}")
        offset = _offset_str(publish_dt)
        if timezone_offset is None:
            timezone_offset = offset
        elif offset != timezone_offset:
            raise CsvError(
                f"第 {line_no} 行时区 {offset} 与文件内其他行 {timezone_offset} 不一致；同一标的必须使用同一时区"
            )
        try:
            price = int(price_text)
        except ValueError as exc:
            raise CsvError(f"第 {line_no} 行价格不是整数：{price_text!r}") from exc
        if price < 0:
            raise CsvError(f"第 {line_no} 行价格为负整数：{price}")
        key = (trade_date, publish_dt)
        if key in seen:
            raise CsvError(
                f"第 {line_no} 行与文件内另一行完全重复（交易日 {trade_date}，发布时间 {publish_dt.isoformat()}）"
            )
        seen.add(key)
        rows.append(ParsedRow(trade_date, publish_dt, price))

    if not rows:
        raise CsvError("CSV 文件没有任何数据行")
    return rows


def _offset_str(dt: datetime) -> str:
    offset = dt.utcoffset()
    assert offset is not None
    total = int(offset.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    return f"{sign}{total // 3600:02d}:{total % 3600 // 60:02d}"
