"""Hourly Solana bars bot: momentum rotation plus a capitulation-dip sleeve.

Protocol: agent-fun/bars-replay/v1. The harness sends one hello line, then a
batch per hourly bar, then done. Each batch is answered with exactly one reply
line echoing its seq, carrying orders that fill at the next bar open.

Strategy, in one breath: rank the seven assets by blended 6/12/24-bar momentum
with a small volatility penalty, hold the top four trend-eligible names near
the 25 percent weight cap, let a washed-out asset (deep drawdown from its
trailing high, low RSI, first green bar) jump the queue, cut positions on a
trailing stop, and brake exposure as portfolio drawdown grows. Cash is a
position too: in a broad selloff only dips and the majors may be bought.
Deterministic, standard library only, no clock, no network, no randomness.
"""

import json
import sys

TARGET_BPS = 2400          # per-name target, buffer under the 2500 cap
MAX_NAMES = 4
SLIP_BPS = 400             # reject fills that gap further than this
IMPACT_CAP_BPS = 100       # shrink buys whose pool impact would exceed this
TRAIL_STOP = 0.05          # exit 5% below the best close since entry
HARD_STOP = 0.08           # exit 8% below cost
DD_HALVE = 0.12            # halve exposure past 12% portfolio drawdown
DD_FLAT = 0.18             # go flat past 18%, cool off, then re-enter trend only
COOLDOWN_BARS = 6
MAJORS = {"SOL", "JITOSOL", "WETH"}


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.closes = {name: [] for name in self.symbols}
        self.depth = {}
        self.peak_close = {}       # best close seen while holding, per symbol
        self.equity_peak = int(hello["capital"]["quote_units"])
        self.cooldown_until = -1
        self.flat_armed = True
        self.orders_sent = 0
        self.trades = 0
        self.traded_bars = 0
        self.counter = 0

    # -- market helpers -----------------------------------------------------
    def price(self, symbol, raw):
        return int(raw) / 10 ** self.symbols[symbol]["price_scale"]

    def ret(self, symbol, bars):
        hist = self.closes[symbol]
        if len(hist) <= bars or hist[-1 - bars] <= 0:
            return None
        return hist[-1] / hist[-1 - bars] - 1.0

    def ema(self, symbol, span):
        hist = self.closes[symbol]
        if not hist:
            return None
        k = 2.0 / (span + 1)
        value = hist[0]
        for close in hist[1:]:
            value = close * k + value * (1.0 - k)
        return value

    def rsi(self, symbol, span=14):
        hist = self.closes[symbol]
        if len(hist) < 3:
            return 50.0
        gains = losses = 0.0
        window = hist[-(span + 1):]
        for prev, cur in zip(window, window[1:]):
            diff = cur - prev
            if diff > 0:
                gains += diff
            else:
                losses -= diff
        if losses == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + gains / losses)

    def volatility(self, symbol, span=12):
        hist = self.closes[symbol][-(span + 1):]
        if len(hist) < 3:
            return 0.0
        moves = [abs(b / a - 1.0) for a, b in zip(hist, hist[1:]) if a > 0]
        return sum(moves) / len(moves) if moves else 0.0

    def score(self, symbol):
        parts = []
        for bars, weight in ((6, 0.5), (12, 0.3), (24, 0.2)):
            move = self.ret(symbol, bars)
            if move is not None:
                parts.append((move, weight))
        if not parts:
            move = self.ret(symbol, 1)
            return move if move is not None else -9.0
        total = sum(w for _, w in parts)
        blended = sum(m * w for m, w in parts) / total
        return blended - 0.35 * self.volatility(symbol)

    def is_washout(self, symbol):
        hist = self.closes[symbol]
        if len(hist) < 8:
            return False
        high = max(hist[-24:])
        if high <= 0 or hist[-1] / high - 1.0 > -0.08:
            return False
        green = hist[-1] > hist[-2]
        return green and self.rsi(symbol) < 38.0

    def trend_ok(self, symbol):
        hist = self.closes[symbol]
        if len(hist) < 3:
            return False
        slow = self.ema(symbol, 12)
        move6 = self.ret(symbol, 6)
        if move6 is None:
            move6 = self.ret(symbol, 2) or 0.0
        return hist[-1] > slow and move6 > 0.002

    def impact_capped(self, symbol, amount_units):
        """Shrink a buy so estimated pool impact stays under the cap."""
        depth = self.depth.get(symbol)
        if not depth:
            return amount_units
        inv = 0.0
        for leg in depth:
            leg_usdc = int(leg) / 1_000_000.0
            if leg_usdc > 0:
                inv += 1.0 / leg_usdc
        if inv <= 0:
            return amount_units
        max_usdc = (IMPACT_CAP_BPS / 10_000.0) / inv
        cap_units = int(max_usdc * 10 ** self.quote_scale)
        return min(amount_units, cap_units)

    # -- order plumbing -----------------------------------------------------
    def order(self, side, symbol, amount):
        self.counter += 1
        self.orders_sent += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {"side": side, "client_id": f"t{self.counter}", "symbol": symbol,
                key: str(int(amount)), "max_slippage_bps": SLIP_BPS}

    def decide(self, batch):
        seq = batch["seq"]
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        held = {p["symbol"]: p for p in account["positions"]}
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.trades += 1
        if seq < self.warmup or equity <= 0:
            return []
        self.traded_bars += 1
        self.equity_peak = max(self.equity_peak, equity)
        drawdown = 1.0 - equity / self.equity_peak if self.equity_peak else 0.0

        values = {}
        for symbol, pos in held.items():
            hist = self.closes[symbol]
            if hist:
                self.peak_close[symbol] = max(self.peak_close.get(symbol, hist[-1]), hist[-1])
            scale = self.symbols[symbol]
            raw_close = int(round(hist[-1] * 10 ** scale["price_scale"])) if hist else 0
            values[symbol] = (int(pos["qty"]) * raw_close * 10 ** self.quote_scale
                              // 10 ** (scale["qty_scale"] + scale["price_scale"]))

        # Regime: broad selloff when the median 12-bar move is deeply negative.
        moves12 = sorted(m for m in (self.ret(s, 12) for s in self.symbols) if m is not None)
        median12 = moves12[len(moves12) // 2] if moves12 else 0.0
        risk_off = median12 < -0.02

        ranked = []
        for symbol in self.symbols:
            if len(self.closes[symbol]) < 3:
                continue
            washout = self.is_washout(symbol)
            trend = self.trend_ok(symbol)
            if risk_off and symbol not in MAJORS and not washout:
                continue
            if not trend and not washout:
                continue
            ranked.append((self.score(symbol) + (0.03 if washout else 0.0), symbol))
        ranked.sort(reverse=True)

        if drawdown >= DD_FLAT and self.flat_armed:
            self.cooldown_until = seq + COOLDOWN_BARS
            self.flat_armed = False
        cooling = seq <= self.cooldown_until
        if not cooling and not self.flat_armed and drawdown >= DD_HALVE:
            # Cooldown served: reset the brake baseline to current equity so
            # the bot can re-enter instead of locking itself out for good.
            self.equity_peak = equity
            self.flat_armed = True
            drawdown = 0.0
        if cooling:
            targets = {}
        elif drawdown >= DD_HALVE:
            targets = {s: TARGET_BPS // 2 for _, s in ranked[:MAX_NAMES]}
        else:
            targets = {s: TARGET_BPS for _, s in ranked[:MAX_NAMES]}
        if risk_off:
            # Dip entries in a broad selloff start half-size; a second green
            # bar lifts the name into the trend set and tops it up next reply.
            for symbol in list(targets):
                if symbol not in MAJORS and self.is_washout(symbol) \
                        and not self.trend_ok(symbol):
                    targets[symbol] //= 2

        # The pacer's name is exempt from the dropped-target exit while the
        # trade floor is still at risk, or the bot would sell it every bar.
        pacer_best = max(self.symbols, key=lambda s: self.score(s)) \
            if max(self.trades, self.orders_sent) < 10 and self.traded_bars >= 30 else None

        orders = []
        # Exits first: stops, dropped targets, cooldown. Sell proceeds do not
        # fund buys in the same reply, so buys below spend only current cash;
        # rotation completes next bar when the cash has landed.
        for symbol, pos in held.items():
            hist = self.closes[symbol]
            cost = int(pos["cost_quote_units"])
            stop = False
            if hist and symbol in self.peak_close and self.peak_close[symbol] > 0:
                stop = hist[-1] < self.peak_close[symbol] * (1.0 - TRAIL_STOP)
            if cost > 0 and values.get(symbol, 0) < cost * (1.0 - HARD_STOP):
                stop = True
            if stop or (symbol not in targets and symbol != pacer_best):
                orders.append(self.order("sell", symbol, int(pos["qty"])))
                self.peak_close.pop(symbol, None)
            elif symbol in targets:
                # Trim drift above target (and above the 25% cap in
                # particular); this is also how the drawdown brake actually
                # reduces exposure already on the book.
                cap_value = equity * targets[symbol] // 10_000
                excess = values.get(symbol, 0) - cap_value
                overweight = values.get(symbol, 0) > equity * 0.25
                if (overweight or excess > equity * 0.01) \
                        and excess > 0 and values.get(symbol, 0) > 0:
                    qty = int(pos["qty"]) * excess // values[symbol]
                    if qty > 0:
                        orders.append(self.order("sell", symbol, qty))
        sold = {o["symbol"] for o in orders}

        # Trade-floor pacer: from bar 30, if filled plus sent orders project
        # under the 8-trade guardrail, place one small order every 3 bars —
        # a 2.5% buy of the best-scoring name when cash allows, else a
        # partial sell of the weakest holding. Works in flat and falling
        # markets where nothing is trend-eligible, not just in rotations.
        budget = int(cash * 0.995)
        projected = max(self.trades, self.orders_sent)
        if projected < 10 and self.traded_bars >= 30 and self.traded_bars % 3 == 0 \
                and not cooling and len(orders) < 16:
            best = max(self.symbols, key=lambda s: self.score(s))
            amount = int(equity * 0.025)
            if budget > amount and best not in sold \
                    and values.get(best, 0) + amount <= equity * 0.24:
                orders.append(self.order("buy", best, amount))
                budget -= amount
                values[best] = values.get(best, 0) + amount
            elif held:
                weakest = min((s for s in held if s not in sold),
                              key=lambda s: self.score(s), default=None)
                if weakest:
                    qty = max(1, int(held[weakest]["qty"]) // 3)
                    orders.append(self.order("sell", weakest, qty))
                    sold.add(weakest)

        for symbol, bps in targets.items():
            if symbol in sold or budget <= 0 or len(orders) >= 16:
                continue
            want = equity * bps // 10_000 - values.get(symbol, 0)
            if want <= equity * 0.02:      # ignore small drift, save the fees
                continue
            amount = self.impact_capped(symbol, min(want, budget))
            if amount < 1_000_000:         # below the 1 USDC minimum notional
                continue
            orders.append(self.order("buy", symbol, amount))
            budget -= amount
        return orders[:16]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            for bar in msg["bars"]:
                symbol = bar["symbol"]
                if symbol in bot.symbols:
                    bot.closes[symbol].append(bot.price(symbol, bar["c"]))
                    bot.depth[symbol] = bar.get("c_depth") or []
            reply = {"type": "reply", "seq": msg["seq"], "orders": bot.decide(msg)}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
