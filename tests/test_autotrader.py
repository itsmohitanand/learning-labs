"""Auto-trader rules and order loop, with a fake broker (never touches Dhan).

  uv run python -m tests.test_autotrader
"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

from prod.tech.autotrade import orders
from prod.tech.autotrade import rules as at

D = dt.date(2026, 12, 21)  # a Monday
SHORT_SIG = {"status": "OK", "mu_rs_mwh": -748.0, "sd_rs_mwh": 300.0, "p_win": 0.988, "in_delivery_month": True,
             "model_month": "2026-12", "signal_reason": "ENTRY SHORT"}
LONG_SIG = {**SHORT_SIG, "mu_rs_mwh": 748.0, "signal_reason": "ENTRY LONG"}
WEAK_SIG = {**SHORT_SIG, "mu_rs_mwh": -100.0, "signal_reason": "NO TRADE"}
CONTRACT = {"security_id": "584325", "trading_symbol": "ELECDMBL-30Dec2026-FUT", "expiry_date": dt.date(2026, 12, 30)}


def pos(hold_through=D, side=-1, overdue=False):
    return at.Position(side=side, lots=1, security_id="584325", symbol="X", expiry="2026-12-30",
                       entry_date=str(hold_through), entry_px=6000.0, hold_through=str(hold_through), exit_overdue=overdue)


def test_rules() -> None:
    nxt = D + dt.timedelta(days=1)
    assert at.morning_action(None, D, SHORT_SIG, CONTRACT)[0] == "ENTER_SELL"
    assert at.morning_action(None, D, LONG_SIG, CONTRACT)[0] == "ENTER_BUY"
    assert at.morning_action(None, D, WEAK_SIG, CONTRACT)[0] == "NONE"
    assert at.morning_action(None, D, None, CONTRACT)[0] == "NONE"
    assert at.morning_action(None, D, {**SHORT_SIG, "in_delivery_month": False}, CONTRACT)[0] == "NONE"
    assert at.morning_action(None, D, {**SHORT_SIG, "model_month": "2026-11"}, CONTRACT)[0] == "ENTER_SELL"  # old model OK
    assert at.morning_action(None, D, SHORT_SIG, None)[0] == "NONE"                      # expiry day: no contract
    assert at.morning_action(pos(), D, SHORT_SIG, CONTRACT)[0] == "HOLD"                  # entry day rerun
    assert at.morning_action(pos(), nxt, SHORT_SIG, CONTRACT)[0] == "EXTEND"              # same side again
    assert at.morning_action(pos(), nxt, LONG_SIG, CONTRACT)[0] == "EXIT"                 # opposite side
    assert at.morning_action(pos(), nxt, WEAK_SIG, CONTRACT)[0] == "HOLD"                 # exit at the close
    assert at.morning_action(pos(), nxt, None, CONTRACT)[0] == "HOLD"                     # no signal: exit at close
    assert at.morning_action(pos(overdue=True), nxt, SHORT_SIG, CONTRACT)[0] == "EXIT"    # missed exit
    assert at.morning_action(pos(), dt.date(2026, 12, 30), LONG_SIG, CONTRACT)[0] == "SETTLE"
    assert at.evening_action(pos(), D)[0] == "NONE"                                       # entry day
    assert at.evening_action(pos(), nxt)[0] == "EXIT"
    assert at.evening_action(pos(), D + dt.timedelta(days=4))[0] == "EXIT"                # after a long weekend
    assert at.evening_action(pos(), dt.date(2026, 12, 30))[0] == "NONE"                   # expiry: settles
    assert at.evening_action(None, nxt)[0] == "NONE"


def test_oj_rules() -> None:
    oj = lambda **k: at.Position(**{**pos().__dict__, "strategy": "OJ", "side": 1, **k})
    nxt = D + dt.timedelta(days=1)
    sig = {"status": "OK", "signal_side": -1, "pred_rs_mwh": -22.0, "threshold_rs_mwh": 15.0}
    assert at.oj_action(None, sig)[0] == "ENTER_SELL"
    assert at.oj_action(None, {**sig, "signal_side": 0, "pred_rs_mwh": 9.0})[0] == "NONE"
    assert at.oj_action(None, None)[0] == "NONE"
    assert at.oj_action(pos(), sig)[0] == "NONE"                                          # MP holds: no OJ
    assert at.morning_action(oj(), nxt, LONG_SIG, CONTRACT)[0] == "CONVERT"               # MP agrees: keep the lot
    assert at.morning_action(oj(), nxt, SHORT_SIG, CONTRACT)[0] == "EXIT_OJ"              # MP opposite: exit, then MP
    assert at.morning_action(oj(), nxt, WEAK_SIG, CONTRACT)[0] == "EXIT_OJ"
    assert at.morning_action(oj(), nxt, LONG_SIG, {**CONTRACT, "security_id": "999"})[0] == "EXIT_OJ"  # other contract
    assert at.morning_action(oj(), dt.date(2026, 12, 30), LONG_SIG, None)[0] == "EXIT_OJ"  # expiry day: exit, not settle
    assert at.evening_action(oj(entry_date=str(D)), D)[0] == "NONE"                       # entered tonight
    assert at.evening_action(oj(entry_date=str(D)), nxt)[0] == "EXIT"                     # morning exit failed


def test_dam15_rules() -> None:
    d15 = lambda side=-1, entry=D, overdue=False: at.Position(side=side, lots=1, security_id="584325", symbol="X",
        expiry="2026-12-30", entry_date=str(entry), entry_px=6000.0, hold_through=str(entry), exit_overdue=overdue, strategy="D15")
    nxt = D + dt.timedelta(days=1)
    a = lambda p, d0, d1, day=D, c=CONTRACT: at.dam15_action(p, day, d0, d1, c)[0]
    assert a(None, 6000, 5400) == "ENTER_SELL"                       # -600
    assert a(None, 6000, 6550) == "ENTER_BUY"                        # +550
    assert a(None, 6000, 6300) == "NONE"                             # too small
    assert a(None, 6000, None) == "NONE"                             # not published
    assert a(pos(), 6000, 5400) == "NONE"                            # MorningPulse holds the lot
    assert a(None, 6000, 5400, day=dt.date(2026, 12, 28)) == "NONE"  # expiry 30th: no room to exit
    assert a(d15(entry=D), 6000, 5400, day=nxt) == "EXTEND"          # same side next day: hold
    assert a(d15(entry=D), 6000, 6600, day=nxt) == "EXIT"            # opposite
    assert a(d15(entry=D), 6000, 6100, day=nxt) == "EXIT"            # weak
    assert a(d15(entry=D), 6000, None, day=nxt) == "EXIT"            # DAM late: exit on time
    # morning: MorningPulse takes the lot
    assert at.morning_action(d15(), nxt, SHORT_SIG, CONTRACT)[0] == "CONVERT"
    assert at.morning_action(d15(), nxt, LONG_SIG, CONTRACT)[0] == "EXIT_D15"
    assert at.morning_action(d15(), nxt, WEAK_SIG, CONTRACT)[0] == "HOLD"
    # evening: hold overnight, unless the 15:30 exit failed
    assert at.evening_action(d15(), D)[0] == "NONE"
    assert at.evening_action(d15(overdue=True), nxt)[0] == "EXIT"
    assert at.oj_action(d15(), {"status": "OK", "signal_side": -1, "pred_rs_mwh": -20, "threshold_rs_mwh": 15})[0] == "NONE"


def test_handover() -> None:
    oj = lambda side, sid="584325": {"status": "OK", "signal_side": side, "pred_rs_mwh": 20.0 * side, "threshold_rs_mwh": 15, "security_id": sid}
    assert at.hand_to_oj(pos(side=-1), oj(-1))                 # MP short exit due, OJ short: keep the lot
    assert not at.hand_to_oj(pos(side=-1), oj(1))              # opposite: exit, then OJ enters
    assert not at.hand_to_oj(pos(side=-1), oj(0))              # no OJ: exit
    assert not at.hand_to_oj(pos(side=-1), oj(-1, sid="999"))  # other contract: exit
    assert not at.hand_to_oj(pos(side=-1), None)
    assert not at.hand_to_oj(None, oj(-1))


def test_prices() -> None:
    assert at.limit_price("SELL", 5951, 5955, cross=False) == 5954
    assert at.limit_price("BUY", 5951, 5955, cross=False) == 5952
    assert at.limit_price("SELL", 5951, 5952, cross=False) == 5952   # one-tick spread: join the best
    assert at.limit_price("SELL", 5951, 5955, cross=True) == 5951
    assert at.limit_price("BUY", 5951, 5955, cross=True) == 5955


class FakeBroker:
    def __init__(self, quotes, fill_when=None, existing=None):
        self.quotes, self.fill_when, self.orders, self.placed = list(quotes), fill_when, dict(existing or {}), 0

    def quote(self, sid):
        q = self.quotes.pop(0) if len(self.quotes) > 1 else self.quotes[0]
        return SimpleNamespace(bid=q[0], ask=q[1], last_trade_time="")

    def order(self, tag):
        o = self.orders.get(tag)
        if o and o["orderStatus"] == "PENDING" and self.fill_when and self.fill_when(o):
            o.update(orderStatus="TRADED", averageTradedPrice=o["price"])
        return o

    def place(self, sid, side, lots, px, tag):
        self.placed += 1
        self.orders[tag] = {"orderId": tag, "transactionType": side, "price": px, "orderStatus": "PENDING"}

    def modify(self, oid, lots, px):
        self.orders[oid]["price"] = px

    def cancel(self, oid):
        self.orders[oid]["orderStatus"] = "CANCELLED"


def test_order_loop() -> None:
    orders.POLL_S, orders.CROSS_MIN = 0, 0
    orders.log = lambda *a, **k: None
    soon = dt.datetime.now() + dt.timedelta(seconds=2)
    # passive sell rests at ask-1 = 5954, is re-priced to 5955 when the book moves up, then fills there
    checks = []
    b = FakeBroker([(5951, 5955), (5951, 5955), (5954, 5956)], fill_when=lambda o: checks.append(1) or len(checks) > 3)
    assert orders.work_order(b, "1", "SELL", 1, "T1", soon) == 5955 and b.placed == 1
    # inside the cross window it takes the bid straight away
    orders.CROSS_MIN = 5
    b = FakeBroker([(5951, 5955)], fill_when=lambda o: True)
    assert orders.work_order(b, "1", "SELL", 1, "T5", soon) == 5951
    orders.CROSS_MIN = 0
    # an already-filled order is found by its tag: nothing is placed again
    b = FakeBroker([(5951, 5955)], existing={"T2": {"orderId": "T2", "price": 5950, "orderStatus": "TRADED", "averageTradedPrice": 5950}})
    assert orders.work_order(b, "1", "SELL", 1, "T2", soon) == 5950 and b.placed == 0
    # never fills: cancelled at the deadline, placed only once
    b = FakeBroker([(5951, 5955)])
    assert orders.work_order(b, "1", "SELL", 1, "T3", dt.datetime.now() + dt.timedelta(milliseconds=50)) is None
    assert b.placed == 1 and b.orders["T3"]["orderStatus"] == "CANCELLED"
    # a cancelled order from an earlier run is not re-sent
    b = FakeBroker([(5951, 5955)], existing={"T4": {"orderId": "T4", "price": 5954, "orderStatus": "CANCELLED"}})
    assert orders.work_order(b, "1", "SELL", 1, "T4", soon) is None and b.placed == 0


def test_market_open_with_quote_outage() -> None:
    from prod.tech.autotrade import daily
    daily.log = lambda *a, **k: None
    real_sleep, daily.time.sleep = daily.time.sleep, (lambda s: None)
    today = dt.date(2026, 12, 25)
    past = (dt.datetime.now() - dt.timedelta(minutes=1)).time()

    class B:
        def __init__(self, quote, traded):
            self._q, self._t = quote, traded

        def quote(self, sid):
            if isinstance(self._q, Exception):
                raise self._q
            return self._q

        def traded_today(self, sid, day):
            return self._t

    down = RuntimeError("502 Bad Gateway")
    assert daily.market_open_today(B(down, True), "1", today, past) is True        # quotes down, candles say open
    assert daily.market_open_today(B(down, False), "1", today, past) is False      # quotes down on a holiday: closed
    assert daily.market_open_today(B(down, None), "1", today, past) is None        # both down: unknown, no guess
    rest = SimpleNamespace(last_trade_time="25/12/2026 09:31:02", source="dhan")
    assert daily.market_open_today(B(rest, None), "1", today, past) is True
    feed = SimpleNamespace(last_trade_time="", source="feed")                       # the feed's book carries no date
    assert daily.market_open_today(B(feed, False), "1", today, past) is False
    daily.time.sleep = real_sleep


def test_feed_quote() -> None:
    import json
    import tempfile
    from pathlib import Path
    from prod.tech import excom

    tmp = Path(tempfile.mkdtemp()) / "book.json"
    excom.FEED_BOOK_PATH = tmp
    now = dt.datetime.now()
    def iso(t):
        return t.isoformat(timespec="seconds")

    book = {"1": {"bid": 5950, "ask": 5956, "ltp": 5952, "ltt": "10:01:00", "volume": 5, "prev_close": 5900,
                  "recv_ts": iso(now - dt.timedelta(minutes=40))}}
    def write(**kw):
        tmp.write_text(json.dumps({"updated": iso(now), "connected_since": iso(now - dt.timedelta(hours=1)),
                                   "last_error": None, "book": book, **kw}))
    write()  # quiet market: the book is 40 min old but came on the live connection -> valid
    q, why = excom.feed_quote("1")
    assert q and q.mid == 5953 and q.source == "feed" and q.last_trade_time == "", why
    write(connected_since=None, last_error="502")  # socket down
    assert excom.feed_quote("1")[0] is None
    write(updated=iso(now - dt.timedelta(minutes=2)))  # feed process stopped writing
    assert excom.feed_quote("1")[0] is None
    write(connected_since=iso(now - dt.timedelta(minutes=5)))  # book from an older connection
    assert excom.feed_quote("1")[0] is None
    assert excom.feed_quote("2")[0] is None  # no book for that contract


def test_quote_falls_back_to_feed() -> None:
    from prod.tech import excom

    ex = excom.DhanExCom.__new__(excom.DhanExCom)
    ex._last_quote_ts = ex._rest_down_until = 0.0
    ex.last_quote_error = None
    ex._validate_security = lambda sid: {"trading_symbol": "X"}
    ex._audit = lambda *a, **k: None
    calls = []
    ex._client = SimpleNamespace(quote_data=lambda **k: calls.append(1) or {"status": "failure", "remarks": "502", "data": ""})
    excom.QUOTE_RETRY_S = (0.0, 0.0)
    fake = excom.LiveQuote("1", "X", 1, 10, 12, 2, 11, 0, 0, 0, "", source="feed")
    excom.feed_quote = lambda sid, sym="": (fake, "ok")
    assert ex.get_quote("1").source == "feed" and len(calls) == 3
    assert ex.get_quote("1").source == "feed" and len(calls) == 3  # REST known down: straight to the feed
    excom.feed_quote = lambda sid, sym="": (None, "feed disconnected")
    try:
        ex.get_quote("1")
        raise AssertionError("expected ExComError")
    except excom.ExComError as exc:
        assert "feed disconnected" in str(exc)


def test_afternoon_schedule() -> None:
    """DAM15 trades only on a DAM that is out by 16:00; 18:00 re-fetches for the record only."""
    from prod.tech.autotrade import daily

    logs, entered = [], []
    saved = {k: getattr(daily, k) for k in ("wait_until", "wait_for_dam", "fetch_dam", "front_contract", "market_open_today",
                                            "reconcile", "_enter", "log", "notify")}
    daily.wait_until = lambda t: logs.append(("WAIT", t.strftime("%H:%M")))
    daily.front_contract = lambda today: CONTRACT
    daily.market_open_today = lambda *a, **k: True
    daily.reconcile = lambda broker, pos, today: pos
    daily._enter = lambda broker, action, *a: entered.append(action) or action
    daily.log = lambda ev, **k: logs.append((ev, k.get("dam_tomorrow"), k.get("note")))
    daily.notify = lambda msg: None
    try:
        def run(pos, by_1559, at_1800):
            logs.clear(), entered.clear()
            daily.wait_for_dam = lambda today, until, every=60: (6000.0, by_1559, "15:56" if by_1559 else None)
            daily.fetch_dam = lambda today: (6000.0, at_1800)
            return daily._afternoon(None, pos, D)

        out = run(None, 5400.0, 5400.0)  # out by 16:00, -600: sell at 16:00
        waits = [e[1] for e in logs if e[0] == "WAIT"]
        assert entered == ["ENTER_SELL"] and waits[0] == "15:55" and waits[1] >= "16:00", (out, logs)
        assert logs[-1] == ("DAM15_SIGNAL", 5400.0, "18:00 check, record only"), logs
        out = run(None, None, 5400.0)  # published after 16:00: no trade, but 18:00 records it
        assert entered == [] and "not out by 16:00" in out and logs[-1][1] == 5400.0, (out, logs)
        out = run(pos(), 5400.0, 5400.0)  # MorningPulse holds the lot: numbers recorded, no trade
        assert entered == [] and "holding a MP position" in out
        assert [e for e in logs if e[0] == "DAM15_SIGNAL"] == [("DAM15_SIGNAL", 5400.0, None),
                                                                ("DAM15_SIGNAL", 5400.0, "18:00 check, record only")]
    finally:
        for k, v in saved.items():
            setattr(daily, k, v)


if __name__ == "__main__":
    test_afternoon_schedule()
    test_market_open_with_quote_outage()
    test_feed_quote()
    test_quote_falls_back_to_feed()
    test_rules()
    test_oj_rules()
    test_dam15_rules()
    test_handover()
    test_prices()
    test_order_loop()
    print("all auto-trader tests passed")
