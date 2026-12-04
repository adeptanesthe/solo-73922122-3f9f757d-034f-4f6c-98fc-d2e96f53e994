"""Simulated securities-lending drill: batch returns and per-batch fee settlement.

Domain rules (see task spec / README):

* A loan is opened against a **fixed calendar** that is a contiguous segment
  of the trading days already imported into :class:`~app.store.Store`.  The
  first calendar day is the borrow day; ``borrow_shares`` (positive int) are
  borrowed on that day.
* The daily fee rate ``daily_rate`` is a non-negative integer measured in units
  of ``1/10000`` (万分之一), i.e. the true rate is ``daily_rate / 10000``.
* Prices are integer **cents (分)**.  For every accrual day the used close is
  the last quote published **at or before 16:30** of that trading day
  (16:30 inclusive) — the same cutoff selection as the moving-average replay.
* A return batch registered on calendar day ``R`` with ``S`` shares accrues
  over calendar days ``[borrow_day, R)`` (borrow day included, return day
  excluded)::

      exact_batch_fee_cents = S * daily_rate * sum(close_prices) / 10000

  The division is rational; all intermediate sums stay integer.
* Returns may be registered even when prices are missing.  At settlement time
  every accrual day must have a cutoff quote; otherwise the batch stays
  ``pending`` and the missing days are reported.
* Settlement is cumulative and rounds the **aggregate exact fee of this batch
  together with all previously settled batches** *up* to the whole cent::

      charge_now = ceil(sum_of_settled_batch_numerators / 10000)
                   - collected_cents_so_far

  ``charge_now`` is always a non-negative integer and may be zero.  The charge
  and an immutable receipt are committed together; re-settling the same batch
  returns the original receipt.  Quotes back-filled later never mutate an
  issued receipt.
* Clearing the imported quotes (``DELETE /api/state``) ends the active drill.

All state mutations go through :class:`LoanService`, which shares the single
re-entrant :attr:`Store.lock` with quote ingestion, so concurrent settlement
requests are serialised by one lock and the accounting is atomic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Sequence

from .engine import CUTOFF_TIME, Record
from .store import Store

RATE_DENOMINATOR = 10_000  # daily rate unit: 万分之一


class LoanError(Exception):
    """Business validation / state error for the lending drill."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


# --------------------------------------------------------------------------- #
# Pure pricing / accounting helpers
# --------------------------------------------------------------------------- #
def cutoff_quote(records: Sequence[Record], day: date) -> Record | None:
    """Last quote for ``day`` published at or before 16:30 (inclusive).

    Tie-break by ``(publish_dt, seq)`` exactly like the replay engine.
    """
    if not records:
        return None
    tzinfo = records[0].publish_dt.tzinfo
    deadline = datetime.combine(day, CUTOFF_TIME, tzinfo=tzinfo)
    candidates = [
        r for r in records if r.trade_date == day and r.publish_dt <= deadline
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda r: (r.publish_dt, r.seq))


def ceil_div(numerator: int, denominator: int) -> int:
    """Ceiling of ``numerator / denominator`` for non-negative integers."""
    if numerator < 0:
        raise ValueError("ceil_div expects a non-negative numerator")
    return (numerator + denominator - 1) // denominator


def exact_decimal(numerator: int, denominator: int = RATE_DENOMINATOR) -> str:
    """Render an exact rational fee (in cents) as a decimal string."""
    whole, rem = divmod(numerator, denominator)
    if rem == 0:
        return str(whole)
    digits = len(str(denominator)) - 1
    return f"{whole}.{rem:0{digits}d}".rstrip("0")


def yuan(cents: int) -> str:
    """Format integer cents as a yuan string with two decimals."""
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}{cents // 100}.{cents % 100:02d}"


# --------------------------------------------------------------------------- #
# Domain objects
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DayUse:
    trade_date: str
    price: int
    publish_time: str
    source_batch_id: int
    source_seq: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_date": self.trade_date,
            "price": self.price,
            "publish_time": self.publish_time,
            "source_batch_id": self.source_batch_id,
            "source_seq": self.source_seq,
        }


@dataclass
class ReturnBatch:
    id: int
    return_date: str
    shares: int
    created_at: str


@dataclass
class Receipt:
    """Immutable settlement receipt for one return batch."""

    receipt_no: str
    loan_id: int
    batch_id: int
    issued_at: str
    borrow_date: str
    return_date: str
    window_dates: list[str]
    shares: int
    daily_rate: int
    lines: list[DayUse]
    batch_numerator: int          # shares * rate * sum(prices); fee = /10000 分
    denominator: int
    cum_numerator: int            # sum over this + all earlier settled batches
    cum_rounded_cents: int       # ceil(cum_numerator / 10000)
    already_collected_cents: int
    charged_cents: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_no": self.receipt_no,
            "loan_id": self.loan_id,
            "batch_id": self.batch_id,
            "issued_at": self.issued_at,
            "borrow_date": self.borrow_date,
            "return_date": self.return_date,
            "window_dates": list(self.window_dates),
            "shares": self.shares,
            "daily_rate": self.daily_rate,
            "rate_unit": "1/10000",
            "lines": [line.to_dict() for line in self.lines],
            "line_count": len(self.lines),
            "price_sum_cents": sum(line.price for line in self.lines),
            "batch_numerator": self.batch_numerator,
            "denominator": self.denominator,
            "batch_exact_cents": exact_decimal(self.batch_numerator, self.denominator),
            "cum_numerator": self.cum_numerator,
            "cum_exact_cents": exact_decimal(self.cum_numerator, self.denominator),
            "cum_rounded_cents": self.cum_rounded_cents,
            "already_collected_cents": self.already_collected_cents,
            "charged_cents": self.charged_cents,
            "charged_yuan": yuan(self.charged_cents),
            "cum_rounded_yuan": yuan(self.cum_rounded_cents),
        }


@dataclass
class Loan:
    id: int
    symbol: str | None
    timezone: str | None
    calendar: list[str]
    borrow_date: str
    borrow_shares: int
    daily_rate: int
    opened_at: str
    status: str = "open"  # "open" | "ended"
    ended_reason: str | None = None
    ended_at: str | None = None
    batches: list[ReturnBatch] = field(default_factory=list)
    receipts: dict[int, Receipt] = field(default_factory=dict)
    receipt_order: list[int] = field(default_factory=list)
    collected_cents: int = 0
    next_batch_id: int = 1

    @property
    def returned_shares(self) -> int:
        return sum(b.shares for b in self.batches)

    @property
    def remaining_shares(self) -> int:
        return self.borrow_shares - self.returned_shares


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #
class LoanService:
    """Manages at most one active drill; finished drills are archived."""

    def __init__(self, store: Store) -> None:
        self._store = store
        self._current: Loan | None = None
        self._history: list[Loan] = []
        self._next_loan_id = 1

    # -- lifecycle --------------------------------------------------------- #
    def reset(self) -> None:
        """Forget all loans (test fixture / full process reset)."""
        with self._store.lock:
            self._current = None
            self._history = []
            self._next_loan_id = 1

    def end_active(self, reason: str) -> Loan | None:
        """End the current drill (called when market quotes are cleared)."""
        with self._store.lock:
            loan = self._current
            if loan is not None and loan.status == "open":
                loan.status = "ended"
                loan.ended_reason = reason
                loan.ended_at = datetime.now(timezone.utc).isoformat()
            return loan

    def list_loans(self) -> list[dict[str, Any]]:
        with self._store.lock:
            loans = ([self._current] if self._current else []) + self._history
            return [self.loan_dict(l) for l in loans]

    def current_dict(self) -> dict[str, Any] | None:
        with self._store.lock:
            return self.loan_dict(self._current) if self._current else None

    def get_loan(self, loan_id: int) -> Loan:
        with self._store.lock:
            loan = self._find_locked(loan_id)
            if loan is None:
                raise LoanError(f"借券演练 #{loan_id} 不存在", status_code=404)
            return loan

    def get_loan_dict(self, loan_id: int) -> dict[str, Any]:
        with self._store.lock:
            loan = self._find_locked(loan_id)
            if loan is None:
                raise LoanError(f"借券演练 #{loan_id} 不存在", status_code=404)
            return self.loan_dict(loan)

    def _find_locked(self, loan_id: int) -> Loan | None:
        if self._current is not None and self._current.id == loan_id:
            return self._current
        for loan in self._history:
            if loan.id == loan_id:
                return loan
        return None

    # -- calendar ---------------------------------------------------------- #
    def trading_days(self) -> list[str]:
        with self._store.lock:
            records = self._store.records_snapshot()
            return sorted({r.trade_date.isoformat() for r in records})

    def calendar_info(self) -> dict[str, Any]:
        with self._store.lock:
            records = self._store.records_snapshot()
            days = sorted({r.trade_date.isoformat() for r in records})
            return {
                "symbol": self._store.symbol,
                "timezone": self._store.timezone,
                "trading_days": days,
            }

    # -- open -------------------------------------------------------------- #
    def open_loan(
        self,
        calendar_start: str | None,
        calendar_end: str | None,
        borrow_shares: int,
        daily_rate: int,
        explicit_calendar: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        with self._store.lock:
            records = self._store.records_snapshot()
            days = sorted({r.trade_date.isoformat() for r in records})
            if not days:
                raise LoanError("尚未导入任何报价交易日，无法选择固定日历；请先导入 CSV 或载入内置样例")

            calendar = self._resolve_calendar_locked(
                days, calendar_start, calendar_end, explicit_calendar
            )

            if isinstance(borrow_shares, bool) or not isinstance(borrow_shares, int):
                raise LoanError("借入股数必须为正整数")
            if borrow_shares <= 0:
                raise LoanError("借入股数必须为正整数")
            if isinstance(daily_rate, bool) or not isinstance(daily_rate, int):
                raise LoanError("日费率必须为非负整数（单位：万分之一）")
            if daily_rate < 0:
                raise LoanError("日费率必须为非负整数（单位：万分之一）")

            if self._current is not None and self._current.status == "open":
                raise LoanError(
                    f"已有进行中的借券演练 #{self._current.id}；"
                    "清空行情结束本次演练后才能新开一笔",
                    status_code=409,
                )

            if self._current is not None and self._current.status == "ended":
                self._history.append(self._current)
                self._current = None

            loan = Loan(
                id=self._next_loan_id,
                symbol=self._store.symbol,
                timezone=self._store.timezone,
                calendar=calendar,
                borrow_date=calendar[0],
                borrow_shares=borrow_shares,
                daily_rate=daily_rate,
                opened_at=datetime.now(timezone.utc).isoformat(),
            )
            self._next_loan_id += 1
            self._current = loan
            return self.loan_dict(loan)

    @staticmethod
    def _parse_day(text: str, field: str) -> date:
        try:
            return date.fromisoformat(text.strip())
        except (AttributeError, ValueError) as exc:
            raise LoanError(f"{field}日期格式错误：{text!r}，应为 YYYY-MM-DD") from exc

    def _resolve_calendar_locked(
        self,
        days: list[str],
        start: str | None,
        end: str | None,
        explicit: Sequence[str] | None,
    ) -> list[str]:
        if explicit:
            cal = [str(d).strip() for d in explicit]
            if not cal:
                raise LoanError("固定日历不能为空")
            parsed = [self._parse_day(d, "日历") for d in cal]
            if cal != sorted(cal):
                raise LoanError("固定日历必须按交易日升序排列")
            day_set = set(days)
            missing = [d for d in cal if d not in day_set]
            if missing:
                raise LoanError(
                    f"日历包含未导入报价的交易日：{missing}；只能选择已导入的交易日"
                )
            # Must be one contiguous segment of the imported trading-day list.
            indices = [days.index(d) for d in cal]
            if indices != list(range(indices[0], indices[0] + len(cal))):
                raise LoanError("固定日历必须是已导入交易日中连续的一段")
            return cal

        if not start or not end:
            raise LoanError("请选择日历起止日期（calendar_start / calendar_end）")
        start_d = self._parse_day(start, "日历起始")
        end_d = self._parse_day(end, "日历截止")
        if start_d > end_d:
            raise LoanError("日历起始日期不能晚于截止日期")
        start_s, end_s = start_d.isoformat(), end_d.isoformat()
        if start_s not in days or end_s not in days:
            raise LoanError(
                f"日历起止日必须是已导入的交易日：可选范围 {days[0]} ~ {days[-1]}"
            )
        i, j = days.index(start_s), days.index(end_s)
        return days[i : j + 1]

    # -- register return batches ------------------------------------------ #
    def register_batch(self, loan_id: int, return_date: str, shares: int) -> dict[str, Any]:
        with self._store.lock:
            loan = self._find_locked(loan_id)
            if loan is None:
                raise LoanError(f"借券演练 #{loan_id} 不存在", status_code=404)
            self._require_open_locked(loan)

            try:
                rd = self._parse_day(return_date, "还券日")
            except LoanError:
                raise
            return_s = rd.isoformat()
            if return_s not in loan.calendar:
                raise LoanError(
                    f"还券日 {return_s} 不在固定日历 {loan.calendar[0]} ~ {loan.calendar[-1]} 内"
                )
            if isinstance(shares, bool) or not isinstance(shares, int):
                raise LoanError("还券股数必须为正整数")
            if shares <= 0:
                raise LoanError("还券股数必须为正整数")
            if loan.returned_shares + shares > loan.borrow_shares:
                raise LoanError(
                    f"累计还券 {loan.returned_shares + shares} 股超过借入量 "
                    f"{loan.borrow_shares} 股；当前余券 {loan.remaining_shares} 股，"
                    f"本批最多登记 {loan.remaining_shares} 股",
                    status_code=409,
                )

            batch = ReturnBatch(
                id=loan.next_batch_id,
                return_date=return_s,
                shares=shares,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            loan.next_batch_id += 1
            loan.batches.append(batch)
            return self.loan_dict(loan)

    # -- settlement -------------------------------------------------------- #
    def settle(self, loan_id: int, batch_id: int) -> dict[str, Any]:
        """Settle one batch.

        Returns ``{"status": "settled", "replayed": bool, "receipt": ...,
        "loan": ...}`` or ``{"status": "pending", "missing_days": [...],
        "batch_id": ..., "loan": ...}``.
        """
        with self._store.lock:
            loan = self._find_locked(loan_id)
            if loan is None:
                raise LoanError(f"借券演练 #{loan_id} 不存在", status_code=404)
            self._require_open_locked(loan)

            batch = next((b for b in loan.batches if b.id == batch_id), None)
            if batch is None:
                raise LoanError(
                    f"演练 #{loan_id} 没有批次 #{batch_id}", status_code=404
                )

            existing = loan.receipts.get(batch.id)
            if existing is not None:
                # Same batch re-submitted -> the original receipt, no new charge.
                return {
                    "status": "settled",
                    "replayed": True,
                    "receipt": existing.to_dict(),
                    "loan": self.loan_dict(loan),
                }

            records = self._store.records_snapshot()
            window = self._window_dates(loan, batch)
            lines: list[DayUse] = []
            missing: list[str] = []
            for day_s in window:
                quote = cutoff_quote(records, date.fromisoformat(day_s))
                if quote is None:
                    missing.append(day_s)
                else:
                    lines.append(
                        DayUse(
                            trade_date=day_s,
                            price=quote.price,
                            publish_time=quote.publish_dt.isoformat(),
                            source_batch_id=quote.batch_id,
                            source_seq=quote.seq,
                        )
                    )

            if missing:
                # Keep the batch pending; no receipt, no charge.
                return {
                    "status": "pending",
                    "replayed": False,
                    "batch_id": batch.id,
                    "return_date": batch.return_date,
                    "missing_days": missing,
                    "message": (
                        f"批次 #{batch.id} 计息区间内 {len(missing)} 个交易日缺 "
                        "16:30 截时报价：" + "，".join(missing)
                        + "；补录行情后可重新结费，批次保留待结"
                    ),
                    "loan": self.loan_dict(loan, records=records),
                }

            return self._commit_receipt_locked(loan, batch, lines)

    def receipt(self, loan_id: int, batch_id: int) -> dict[str, Any]:
        with self._store.lock:
            loan = self._find_locked(loan_id)
            if loan is None:
                raise LoanError(f"借券演练 #{loan_id} 不存在", status_code=404)
            receipt = loan.receipts.get(batch_id)
            if receipt is None:
                raise LoanError(
                    f"批次 #{batch_id} 尚无回执（可能仍待结）", status_code=404
                )
            return receipt.to_dict()

    def receipts(self, loan_id: int) -> list[dict[str, Any]]:
        with self._store.lock:
            loan = self._find_locked(loan_id)
            if loan is None:
                raise LoanError(f"借券演练 #{loan_id} 不存在", status_code=404)
            return [loan.receipts[b].to_dict() for b in loan.receipt_order]

    # -- internals --------------------------------------------------------- #
    @staticmethod
    def _require_open_locked(loan: Loan) -> None:
        if loan.status != "open":
            raise LoanError(
                f"借券演练 #{loan.id} 已结束（{loan.ended_reason or '行情已清空'}），"
                "不能再登记还券或结费；回执仍可查询，可另开一笔新演练",
                status_code=409,
            )

    @staticmethod
    def _window_dates(loan: Loan, batch: ReturnBatch) -> list[str]:
        """Calendar days in [borrow day, return day) — indices [0, r_idx)."""
        r_idx = loan.calendar.index(batch.return_date)
        return list(loan.calendar[:r_idx])

    def _commit_receipt_locked(
        self, loan: Loan, batch: ReturnBatch, lines: list[DayUse]
    ) -> dict[str, Any]:
        price_sum = sum(line.price for line in lines)
        batch_numerator = batch.shares * loan.daily_rate * price_sum
        cum_numerator = (
            sum(r.batch_numerator for r in loan.receipts.values()) + batch_numerator
        )
        cum_rounded = ceil_div(cum_numerator, RATE_DENOMINATOR)
        charge = cum_rounded - loan.collected_cents
        if charge < 0:  # invariant: cumulative exact is monotone non-decreasing
            raise LoanError(
                f"计费内部错误：累计取整 {cum_rounded} 分小于已收 "
                f"{loan.collected_cents} 分",
                status_code=500,
            )

        receipt = Receipt(
            receipt_no=f"JQ-{loan.id:03d}-B{batch.id:02d}",
            loan_id=loan.id,
            batch_id=batch.id,
            issued_at=datetime.now(timezone.utc).isoformat(),
            borrow_date=loan.borrow_date,
            return_date=batch.return_date,
            window_dates=[line.trade_date for line in lines],
            shares=batch.shares,
            daily_rate=loan.daily_rate,
            lines=lines,
            batch_numerator=batch_numerator,
            denominator=RATE_DENOMINATOR,
            cum_numerator=cum_numerator,
            cum_rounded_cents=cum_rounded,
            already_collected_cents=loan.collected_cents,
            charged_cents=charge,
        )
        loan.receipts[batch.id] = receipt
        loan.receipt_order.append(batch.id)
        loan.collected_cents += charge
        return {
            "status": "settled",
            "replayed": False,
            "receipt": receipt.to_dict(),
            "loan": self.loan_dict(loan),
        }

    def loan_dict(self, loan: Loan | None, records: Sequence[Record] | None = None) -> dict[str, Any] | None:
        if loan is None:
            return None
        with self._store.lock:  # RLock: safe when called from within a locked method
            if records is None:
                records = self._store.records_snapshot()
            pending_missing: dict[int, list[str]] = {}
            for batch in loan.batches:
                if batch.id in loan.receipts:
                    continue
                missing = []
                for day_s in self._window_dates(loan, batch):
                    if cutoff_quote(records, date.fromisoformat(day_s)) is None:
                        missing.append(day_s)
                if missing:
                    pending_missing[batch.id] = missing

            batches_out = []
            for batch in loan.batches:
                receipt = loan.receipts.get(batch.id)
                batches_out.append(
                    {
                        "id": batch.id,
                        "return_date": batch.return_date,
                        "shares": batch.shares,
                        "created_at": batch.created_at,
                        "status": "settled" if receipt else "pending",
                        "missing_days": pending_missing.get(batch.id, []),
                        "receipt_no": receipt.receipt_no if receipt else None,
                        "charged_cents": receipt.charged_cents if receipt else None,
                    }
                )
            return {
                "id": loan.id,
                "status": loan.status,
                "ended_reason": loan.ended_reason,
                "ended_at": loan.ended_at,
                "symbol": loan.symbol,
                "timezone": loan.timezone,
                "calendar": list(loan.calendar),
                "borrow_date": loan.borrow_date,
                "calendar_last_date": loan.calendar[-1],
                "borrow_shares": loan.borrow_shares,
                "daily_rate": loan.daily_rate,
                "rate_unit": "1/10000",
                "opened_at": loan.opened_at,
                "batches": batches_out,
                "receipts": [loan.receipts[b].to_dict() for b in loan.receipt_order],
                "batch_count": len(loan.batches),
                "settled_count": len(loan.receipt_order),
                "returned_shares": loan.returned_shares,
                "remaining_shares": loan.remaining_shares,
                "collected_cents": loan.collected_cents,
                "collected_yuan": yuan(loan.collected_cents),
            }
