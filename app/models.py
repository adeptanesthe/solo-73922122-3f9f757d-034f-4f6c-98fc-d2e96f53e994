"""Pydantic response models."""

from __future__ import annotations

from pydantic import BaseModel


class QuoteOut(BaseModel):
    seq: int
    batch_id: int
    trade_date: str
    publish_time: str
    price: int


class BatchOut(BaseModel):
    id: int
    filename: str
    symbol: str
    timezone: str
    record_count: int
    imported_at: str


class ReplayQuoteDetail(BaseModel):
    price: int | None
    publish_time: str | None
    source_batch_id: int | None
    source_seq: int | None


class ReplayWindowPoint(BaseModel):
    trade_date: str
    price: int | None
    source_batch_id: int | None


class DivergenceDetail(BaseModel):
    trade_date: str
    cutoff_position: int
    revised_position: int
    cutoff_quote: ReplayQuoteDetail
    revised_quote: ReplayQuoteDetail
    cutoff_missing_dates: list[str]
    revised_missing_dates: list[str]
    cutoff_window: list[ReplayWindowPoint]
    revised_window: list[ReplayWindowPoint]


class ReplayRow(BaseModel):
    trade_date: str
    cutoff_position: int
    revised_position: int
    cutoff_rule: str
    revised_rule: str
    cutoff_price: int | None
    revised_price: int | None
    cutoff_mean: float | None
    revised_mean: float | None
    cutoff_missing_dates: list[str]
    revised_missing_dates: list[str]
    cutoff_source_batch_id: int | None
    revised_source_batch_id: int | None
    cutoff_publish_time: str | None
    revised_publish_time: str | None


class ReplayResult(BaseModel):
    n: int
    batch_ids: list[int]
    trading_days: list[str]
    rows: list[ReplayRow]
    first_divergence: DivergenceDetail | None
    computed_at: str
    symbol: str
    timezone: str
    total_records: int
    batches: list[BatchOut]


class ReplayResultSummary(BaseModel):
    n: int
    batch_ids: list[int]
    computed_at: str
    symbol: str
    timezone: str
    total_records: int
    row_count: int
    first_divergence_date: str | None
    batches: list[BatchOut]
