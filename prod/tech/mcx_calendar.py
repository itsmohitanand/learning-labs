"""MCX ELECDMBL trading calendar: verified non-normal days only.

Source: our own front-month tick data 2025-07-10 -> 2026-12-23 (a weekday with no ticks = closed; first tick at 17:00 =
morning session closed) plus the live trader's log (2026-12-25 closed). Not the generic INDIA_HOLIDAYS list in
prod/quant/features.py, which marks several days MCX traded (2025-10-20 and 2026-03-04 were full normal days).

Dates are verified; the holiday names are best guesses (check against the circular).

NEEDS UPDATING every year from MCX's holiday circular (published around December). COVERED_UNTIL says how far the
calendar is known; beyond it the dashboard shows "calendar not loaded".
"""

from __future__ import annotations

import datetime as dt

COVERED_UNTIL = dt.date(2026, 12, 31)

CLOSED: dict[dt.date, str] = {  # no trading at all
    dt.date(2025, 8, 15): "Independence Day",
    dt.date(2025, 10, 2): "Gandhi Jayanti / Dussehra",
    dt.date(2025, 12, 25): "Christmas",
    dt.date(2026, 1, 26): "Republic Day",
    dt.date(2026, 4, 3): "Good Friday",
    dt.date(2026, 10, 2): "Gandhi Jayanti",
    dt.date(2026, 12, 25): "Christmas",
}

EVENING_ONLY: dict[dt.date, str] = {  # morning session closed, trading from 17:00
    dt.date(2025, 8, 27): "Ganesh Chaturthi",
    dt.date(2025, 10, 22): "Diwali Balipratipada",
    dt.date(2025, 11, 5): "Guru Nanak Jayanti",
    dt.date(2026, 1, 15): "holiday (morning closed)",
    dt.date(2026, 3, 3): "Holi",
    dt.date(2026, 3, 26): "Ram Navami",
    dt.date(2026, 3, 31): "Mahavir Jayanti",
    dt.date(2026, 4, 14): "Ambedkar Jayanti",
    dt.date(2026, 5, 1): "Maharashtra Day",
    dt.date(2026, 5, 28): "Bakri Id",
    dt.date(2026, 6, 26): "Muharram",
    dt.date(2026, 9, 14): "Ganesh Chaturthi",
    dt.date(2026, 10, 20): "Dussehra",
    dt.date(2026, 11, 10): "Diwali Balipratipada",
    dt.date(2026, 11, 24): "Guru Nanak Jayanti",
}

SPECIAL: dict[dt.date, str] = {  # short special sessions
    dt.date(2025, 10, 21): "Diwali Muhurat session (13:45-14:45)",
    dt.date(2026, 11, 8): "Diwali Muhurat session (Sunday afternoon)",
}


def holidays_ahead(today: dt.date, days: int = 7) -> dict:
    """Non-normal weekdays in (today, today + days], and whether the calendar covers that whole window."""
    out = []
    for i in range(1, days + 1):
        d = today + dt.timedelta(days=i)
        for table, kind in ((CLOSED, "closed"), (EVENING_ONLY, "from 17:00"), (SPECIAL, "special session")):
            if d in table:
                out.append({"date": d.isoformat(), "weekday": d.strftime("%a"), "kind": kind, "name": table[d]})
    end = today + dt.timedelta(days=days)
    return {"days": days, "holidays": out, "covered": end <= COVERED_UNTIL, "covered_until": COVERED_UNTIL.isoformat()}
