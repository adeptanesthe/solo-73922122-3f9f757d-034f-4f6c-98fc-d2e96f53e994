"""Offline moving-average replay engine.

Two target positions are compared for every recorded trading day:

* ``cutoff``  — latest quote already published by 16:30 of that trading day.
* ``revised`` — final revised price known from the full data set.

Rule for either side: hold (position = 1) when the closing price used by
that side is strictly greater than the mean closing price of the previous
``N`` trading days (as seen by that side); otherwise stay flat (0).  When the
current day or any day inside the N-day window lacks a price, the position
of the previous trading day is carried over; the initial position is flat.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Sequence

CUTOFF_TIME = time(16, 30)


@dataclass(frozen=True)
class Record:
    """One imported quote row."""

    seq: int
    batch_id: int
    trade_date: date
    publish_dt: datetime  # tz-aware, single shared timezone across the data set
    price: int


@dataclass(frozen=True)
class PriceView:
    """Price selected for one trading day by one side."""

    price: int | None
    publish_dt: datetime | None
    source_batch_id: int | None
    source_seq: int | None
    # trade dates inside the selected day's N-day window that have no price
    missing_dates: tuple[date, ...]


def _select_prices(
    records: Sequence[Record],
    trading_days: Sequence[date],
    cutoff: bool,
) -> dict[date, PriceView]:
    selected: dict[date, PriceView] = {}
    for day in trading_days:
        if cutoff:
            deadline = datetime.combine(day, CUTOFF_TIME, tzinfo=records[0].publish_dt.tzinfo)
            candidates = [
                r for r in records
                if r.trade_date == day and r.publish_dt <= deadline
            ]
        else:
            candidates = [r for r in records if r.trade_date == day]
        if candidates:
            chosen = max(candidates, key=lambda r: (r.publish_dt, r.seq))
            view = PriceView(
                price=chosen.price,
                publish_dt=chosen.publish_dt,
                source_batch_id=chosen.batch_id,
                source_seq=chosen.seq,
                missing_dates=(),
            )
        else:
            view = PriceView(None, None, None, None, ())
        selected[day] = view
    return selected


def _window_missing(
    target: date,
    n: int,
    trading_days: Sequence[date],
    views: dict[date, PriceView],
) -> tuple[date, ...]:
    idx = trading_days.index(target)
    window = trading_days[max(0, idx - n):idx]
    missing = [d for d in window if views[d].price is None]
    if views[target].price is None:
        missing = [target] + missing
    return tuple(missing)


def _simulate_side(
    trading_days: Sequence[date],
    views: dict[date, PriceView],
    n: int,
) -> dict[date, dict]:
    positions: dict[date, int] = {}
    rules: dict[date, str] = {}
    means: dict[date, float | None] = {}
    prev = 0  # initial position is flat
    for idx, day in enumerate(trading_days):
        view = views[day]
        window = trading_days[max(0, idx - n):idx]
        window_views = [views[d] for d in window]
        missing = _window_missing(day, n, trading_days, views)
        enough_history = len(window) == n
        window_prices = [v.price for v in window_views]
        if view.price is None or not enough_history or any(p is None for p in window_prices):
            # Carry the previous trading day's position (flat on day one).
            position, rule, mean = prev, "carry", None
        else:
            mean = sum(window_prices) / n  # type: ignore[arg-type]
            if view.price > mean:
                position, rule = 1, "signal"
            else:
                position, rule = 0, "signal"
        positions[day] = position
        rules[day] = rule
        means[day] = mean
        views[day] = PriceView(
            price=view.price,
            publish_dt=view.publish_dt,
            source_batch_id=view.source_batch_id,
            source_seq=view.source_seq,
            missing_dates=missing,
        )
        prev = position
    return {"positions": positions, "rules": rules, "means": means}


def run_replay(
    records: Sequence[Record],
    n: int,
    batch_ids: Sequence[int],
) -> dict:
    """Replay both sides over the given record snapshot.

    ``records`` must already be filtered to the batches that existed when the
    replay was started, so later imports can never change an old result.
    """
    if not records:
        raise ValueError("no records")
    trading_days = sorted({r.trade_date for r in records})

    cutoff_views = _select_prices(records, trading_days, cutoff=True)
    revised_views = _select_prices(records, trading_days, cutoff=False)

    cutoff_sim = _simulate_side(trading_days, cutoff_views, n)
    revised_sim = _simulate_side(trading_days, revised_views, n)

    rows: list[dict] = []
    first_divergence: dict | None = None
    for day in trading_days:
        cp = cutoff_views[day]
        rv = revised_views[day]
        row = {
            "trade_date": day.isoformat(),
            "cutoff_position": cutoff_sim["positions"][day],
            "revised_position": revised_sim["positions"][day],
            "cutoff_rule": cutoff_sim["rules"][day],
            "revised_rule": revised_sim["rules"][day],
            "cutoff_price": cp.price,
            "revised_price": rv.price,
            "cutoff_mean": cutoff_sim["means"][day],
            "revised_mean": revised_sim["means"][day],
            "cutoff_missing_dates": [d.isoformat() for d in cp.missing_dates],
            "revised_missing_dates": [d.isoformat() for d in rv.missing_dates],
            "cutoff_source_batch_id": cp.source_batch_id,
            "revised_source_batch_id": rv.source_batch_id,
            "cutoff_publish_time": cp.publish_dt.isoformat() if cp.publish_dt else None,
            "revised_publish_time": rv.publish_dt.isoformat() if rv.publish_dt else None,
        }
        rows.append(row)
        if first_divergence is None and row["cutoff_position"] != row["revised_position"]:
            first_divergence = {
                "trade_date": day.isoformat(),
                "cutoff_position": row["cutoff_position"],
                "revised_position": row["revised_position"],
                "cutoff_quote": _quote_detail(cp),
                "revised_quote": _quote_detail(rv),
                "cutoff_missing_dates": row["cutoff_missing_dates"],
                "revised_missing_dates": row["revised_missing_dates"],
                "cutoff_window": _window_detail(day, n, trading_days, cutoff_views),
                "revised_window": _window_detail(day, n, trading_days, revised_views),
            }

    return {
        "n": n,
        "batch_ids": list(batch_ids),
        "trading_days": [d.isoformat() for d in trading_days],
        "rows": rows,
        "first_divergence": first_divergence,
    }


def _quote_detail(view: PriceView) -> dict:
    return {
        "price": view.price,
        "publish_time": view.publish_dt.isoformat() if view.publish_dt else None,
        "source_batch_id": view.source_batch_id,
        "source_seq": view.source_seq,
    }


def _window_detail(
    target: date,
    n: int,
    trading_days: Sequence[date],
    views: dict[date, PriceView],
) -> list[dict]:
    idx = trading_days.index(target)
    window = trading_days[max(0, idx - n):idx]
    return [
        {
            "trade_date": d.isoformat(),
            "price": views[d].price,
            "source_batch_id": views[d].source_batch_id,
        }
        for d in window
    ]
