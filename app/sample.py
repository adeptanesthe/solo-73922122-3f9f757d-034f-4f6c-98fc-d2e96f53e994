"""Built-in synthetic sample data.

Two batches for the same symbol ``SAMPLE`` (timezone +08:00), twelve trading
days (2026-01-05 .. 2026-01-20, weekdays only):

* ``builtin-sample-on-time``  — quotes published at 16:00, except day D6
  (2026-01-12) which has no on-time quote at all.
* ``builtin-sample-revisions`` — two late quotes published at 17:00:
  a downward revision for D5 (2026-01-09) and the only available quote for
  D6 (2026-01-12).

With N = 3 the two sides first diverge in *position* on D6 (2026-01-12):
the 16:30 cutoff has no quote at all (carry flat) while the late 17:00 print
gives the revised side a hold signal.  On D5 (2026-01-09) the sides already
use different quotes (101 on-time vs 102 revised) but both stay flat because
the revised print equals (not exceeds) the 102 mean — see README for the
full walkthrough.
"""

from __future__ import annotations

SYMBOL = "SAMPLE"
TIMEZONE = "+08:00"

# trade_date -> on-time price (D6 intentionally absent)
ON_TIME_PRICES = {
    "2026-01-05": 100,
    "2026-01-06": 101,
    "2026-01-07": 102,
    "2026-01-08": 103,
    "2026-01-09": 101,
    # 2026-01-12: no quote published by 16:30
    "2026-01-13": 104,
    "2026-01-14": 105,
    "2026-01-15": 104,
    "2026-01-16": 103,
    "2026-01-19": 102,
    "2026-01-20": 101,
}

# Late/revised quotes: (trade_date, publish time, price)
REVISIONS = [
    ("2026-01-09", "17:00", 102),  # downward revision of the 16:00 print 101
    ("2026-01-12", "17:00", 106),  # only quote for D6, invisible at 16:30
]

ON_TIME_BATCH_NAME = "builtin-sample-on-time"
REVISION_BATCH_NAME = "builtin-sample-revisions"


def _csv_rows(rows: list[tuple[str, str, int]]) -> str:
    lines = ["trade_date,publish_time,price"]
    for trade_date, hhmm, price in rows:
        lines.append(f"{trade_date},{trade_date}T{hhmm}:00{TIMEZONE},{price}")
    return "\n".join(lines) + "\n"


def on_time_csv() -> str:
    rows = [(day, "16:00", price) for day, price in sorted(ON_TIME_PRICES.items())]
    return _csv_rows(rows)


def revision_csv() -> str:
    return _csv_rows(list(REVISIONS))
