"""The Dhan broker wrapper and the order loop."""

from __future__ import annotations

import datetime as dt
import time

from prod.tech.autotrade.rules import limit_price
from prod.tech.autotrade.state import log
from prod.tech.excom import DhanExCom

CROSS_MIN = 5   # last minutes before the deadline: cross the spread
POLL_S = 20


class Broker:
    """Real orders through DhanExCom (which re-checks kill switch, lots, spread and price band on every order)."""

    def __init__(self) -> None:
        self.ex = DhanExCom()

    def quote(self, sid):
        return self.ex.get_quote(sid)

    def traded_today(self, sid, day):
        return self.ex.traded_today(sid, day)

    def net_lots(self) -> int:
        return sum(int(p.get("netQty", 0)) for p in self.ex.get_positions())

    def order(self, tag: str) -> dict | None:
        return next((o for o in self.ex.get_orders() if o.get("correlationId") == tag), None)

    def place(self, sid, side, lots, px, tag) -> None:
        self.ex.place_order(security_id=sid, side=side, lots=lots, limit_px=px, tag=tag, dry_run=False, confirm="LIVE")

    def modify(self, order_id, lots, px) -> None:
        self.ex.modify_order(order_id, lots=lots, limit_px=px, dry_run=False, confirm="LIVE")

    def cancel(self, order_id) -> None:
        self.ex.cancel_order(order_id, dry_run=False, confirm="LIVE")


def work_order(broker, sid: str, side: str, lots: int, tag: str, deadline: dt.datetime) -> float | None:
    """Get `side` filled before `deadline`; returns the fill price, or None if it did not fill (order cancelled)."""
    cross_at = deadline - dt.timedelta(minutes=CROSS_MIN)
    while True:
        o = broker.order(tag)
        status = (o or {}).get("orderStatus", "")
        if status == "TRADED":
            return float(o["averageTradedPrice"])
        if status in ("REJECTED", "CANCELLED", "EXPIRED"):
            log("ORDER_DEAD", tag=tag, status=status, detail=(o or {}).get("omsErrorDescription"))
            return None
        now = dt.datetime.now()
        if now >= deadline:
            if o:
                broker.cancel(o["orderId"])
                o = broker.order(tag)  # it may have filled just before the cancel
                if (o or {}).get("orderStatus") == "TRADED":
                    return float(o["averageTradedPrice"])
            log("NOT_FILLED", tag=tag)
            return None
        try:
            q = broker.quote(sid)
            px = limit_price(side, q.bid, q.ask, cross=now >= cross_at)
            if o is None:
                broker.place(sid, side, lots, px, tag)
                log("PLACED", tag=tag, side=side, px=px, bid=q.bid, ask=q.ask)
            elif float(o.get("price", 0)) != px and status in ("PENDING", "TRANSIT", "PART_TRADED"):
                broker.modify(o["orderId"], lots, px)
                log("REPRICED", tag=tag, px=px, bid=q.bid, ask=q.ask)
        except Exception as exc:  # noqa: BLE001  (a bad quote or a guard: keep trying until the deadline)
            log("ORDER_RETRY", tag=tag, error=str(exc))
        time.sleep(POLL_S)
