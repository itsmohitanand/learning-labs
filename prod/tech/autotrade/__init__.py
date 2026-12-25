"""Auto-trader (package): turns the MorningPulse, DAM15 and OvernightJump signals into Dhan orders. One lot, one position at a time.

DAM15: when flat, fetch tomorrow's IEX DAM at 15:55 (must be out by 16:00); if |DAM(tomorrow) - DAM(today)| >= ₹500, enter that way on the
front contract and exit at the next trading day's 15:30 (hold one more day if that day's DAM15 is on the same side).
If MorningPulse fires in between, the lot goes to MorningPulse (kept if same side and contract, else exited at 09:30).

OvernightJump (OJ): when flat after the evening run, enter at ~23:20 if the 23:05 OJ signal fires (|forecast| >= ₹15);
exit at the next trading day's 09:30 — or keep the lot as that day's MorningPulse trade if MorningPulse fires the same way.

No needless round trips: whenever one strategy's exit is due at the moment another wants the same side on the same contract,
the lot is handed over instead of sold and bought back (morning: OJ/DAM15 -> MP; afternoon: DAM15 -> next day's DAM15;
evening: MP/DAM15/OJ exit -> tonight's OJ).

MorningPulse rules (the same as prod/quant/backtest.py, which is what was validated):
  * Flat + strong signal (|μ|·P >= 190) + delivery-month contract, not its expiry day  -> enter at 09:30.
  * Exit at the close of the first trading day after entry. Weekends and holidays need no calendar: the
    evening job only acts on a day the market is open, so the exit simply moves to the next open day.
  * At that exit day's 09:30 signal: strong same side -> hold one more trading day; strong opposite -> exit now.
  * Still holding on the contract's expiry day -> no order; the exchange cash-settles at the DDR.

Orders: a limit at (or one tick inside) the best price, re-priced every POLL_S seconds, switching to the opposite
best price for the last CROSS_MIN minutes, cancelled at the deadline. Every order carries a fixed tag such as
MP261228EN and is looked up by it first, so a retry or a second run can never send it twice.

Live: it sends real orders. To stop it, create data/prod_runs/KILL_SWITCH (or set EXCOM_KILL_SWITCH=1 in .env).
State: data/prod_runs/autotrade_state.json. Dhan's position is the truth: if it disagrees with the state file,
trading stops and an alert asks for a manual check (or `job_autotrade adopt`).

Modules: rules.py (what to do, pure) · state.py (state file, log) · orders.py (brokers, order loop)
· daily.py (checks and the morning/afternoon/evening runs). Entry point: prod/jobs/local/job_autotrade.py.
"""
