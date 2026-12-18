import sqlite3
import json
import logging
import math
import threading
import time
from datetime import datetime, date, time as dt_time, timedelta
from math import erf, inf, isfinite, log, sqrt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from kiteconnect import KiteTicker
from auth import get_kite_client
from nifty_strategy_scanner import (
    ScannerConfig, KiteNiftyDataFeed, StrategyLibrary, StrategyEvaluator,
    RegimeDetector, _pick_atm_iv, black_scholes_price
)

# --- CONFIG ---
IST = ZoneInfo("Asia/Kolkata")
DB_PATH = "paper_trading.db"
DB_TIMEOUT = 30.0

PROFIT_TARGET_PCT = 0.75
MAX_HOLD_DAYS = 3
EXPIRY_BUFFER_DAYS = 1
DEBIT_STOP_LOSS_PCT = 0.50
STALE_TICK_SECONDS = 15.0
STALE_ALERT_INTERVAL_SECONDS = 120.0
RISK_FREE_RATE = 0.06

ENTRY_SLIPPAGE_POINTS = 0.50
EXIT_SLIPPAGE_POINTS = 0.75

SCAN_START_TIME = dt_time(9, 30)
SCAN_END_TIME = dt_time(14, 30)
SCAN_INTERVAL_SECONDS = 60
SCAN_COOLDOWN_MINUTES = 45
MAX_TRADES_PER_DAY = 3

MIN_IV_RV_FOR_SHORT_VOL = 0.02
MAX_CANDIDATE_LOG = 15

# Fees
BROKERAGE_PER_ORDER = 20.0
EXCHANGE_TXN_CHARGE_RATE = 0.0003503
STT_RATE_SELL = 0.0015                # post-Apr-2026 Budget rate
GST_RATE = 0.18
SEBI_CHARGE_RATE = 0.000001
STAMP_DUTY_BUY_RATE = 0.00003

# NSE holidays 2026
NSE_HOLIDAYS = {
    "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31", "2026-04-03",
    "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26", "2026-09-14",
    "2026-10-02", "2026-10-20", "2026-11-24", "2026-12-25",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("WSTrader")


# --- MATH ---
def _norm_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))

def _bs_price(spot, strike, t_years, rate, vol, opt_type):
    if t_years <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        return max(0.0, spot - strike) if opt_type.upper() == "CE" else max(0.0, strike - spot)
    d1 = (log(spot / strike) + (rate + 0.5 * vol * vol) * t_years) / (vol * sqrt(t_years))
    d2 = d1 - vol * sqrt(t_years)
    if opt_type.upper() == "CE":
        return spot * _norm_cdf(d1) - strike * math.exp(-rate * t_years) * _norm_cdf(d2)
    return strike * math.exp(-rate * t_years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)

def implied_vol_bs(price, spot, strike, t_years, rate, opt_type, default_iv=0.16):
    intrinsic = max(0.0, spot - strike) if opt_type.upper() == "CE" else max(0.0, strike - spot)
    if price <= intrinsic + 1e-6 or t_years <= 0:
        return default_iv
    lo, hi = 0.03, 2.50
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _bs_price(spot, strike, t_years, rate, mid, opt_type) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# --- DB ---
def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=DB_TIMEOUT)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn

def _migrate_positions(conn):
    cols = {r[1] for r in conn.execute("PRAGMA table_info(positions)")}
    for col, decl in [
        ("entry_fees", "REAL DEFAULT 0.0"),
        ("pnl_gross", "REAL"),
        ("net_cashflow", "REAL"),
    ]:
        if col not in cols:
            logger.info(f"Migrating DB: adding positions.{col}")
            conn.execute(f"ALTER TABLE positions ADD COLUMN {col} {decl}")


class AsyncSQLiteWriter:
    """Non-blocking SQLite writer so tick thread never stalls on disk I/O."""
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self._q = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="sqlite-writer", daemon=True)
        self._thread.start()

    def _connect(self):
        c = sqlite3.connect(self.db_path, timeout=DB_TIMEOUT)
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA synchronous=NORMAL;")
        return c

    def enqueue(self, sql, params=()):
        with self._lock:
            self._q.append((sql, params))

    def _run(self):
        conn = self._connect()
        while not self._stop.is_set():
            with self._lock:
                batch = self._q[:]
                self._q.clear()
            if batch:
                try:
                    with conn:
                        for sql, params in batch:
                            conn.execute(sql, params)
                except Exception as exc:
                    logger.error(f"[SQLiteWriter] batch error: {exc}")
            time.sleep(0.25)
        conn.close()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5.0)


def init_db():
    with get_db_connection() as conn:
        c = conn.cursor()
        c.execute("""CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT, strategy_name TEXT, category TEXT, spot_at_entry REAL,
            expiry TEXT, legs_json TEXT, net_cashflow REAL, max_profit_pred REAL,
            max_loss_pred REAL, breakevens_json TEXT, days_held INTEGER,
            settled INTEGER, settle_time TEXT, pnl_net REAL, pnl_gross REAL,
            exit_reason TEXT, margin REAL, entry_fees REAL DEFAULT 0.0)""")
        _migrate_positions(conn)

        c.execute("""CREATE TABLE IF NOT EXISTS live_log (
            timestamp TEXT, position_id INTEGER, pnl_gross REAL, pnl_net REAL,
            spot REAL, exact_pop REAL, opt_prices TEXT)""")
        try:
            c.execute("SELECT pnl_gross FROM live_log LIMIT 1")
        except sqlite3.OperationalError:
            c.execute("ALTER TABLE live_log ADD COLUMN pnl_gross REAL")

        c.execute("""CREATE TABLE IF NOT EXISTS scan_candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, spot REAL, atm_iv REAL, rv_20d REAL, iv_rv_spread REAL,
            trend_ret_5d REAL, regime_label TEXT, strategy_name TEXT, category TEXT,
            raw_score REAL, adj_score REAL, est_fees REAL, max_profit REAL, max_loss REAL,
            selected INTEGER, reject_reason TEXT)""")
        conn.commit()


def _safe_float(val):
    if val is None:
        return None
    f = float(val)
    return f if isfinite(f) else None


def log_scan_candidates(rows: list):
    if not rows:
        return
    sql = """INSERT INTO scan_candidates (
        timestamp, spot, atm_iv, rv_20d, iv_rv_spread, trend_ret_5d, regime_label,
        strategy_name, category, raw_score, adj_score, est_fees, max_profit, max_loss,
        selected, reject_reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"""
    payload = [(
        r["timestamp"], _safe_float(r.get("spot")), _safe_float(r.get("atm_iv")),
        _safe_float(r.get("rv_20d")), _safe_float(r.get("iv_rv_spread")),
        _safe_float(r.get("trend_ret_5d")), r.get("regime_label"),
        r["strategy_name"], r.get("category"), _safe_float(r.get("raw_score")),
        _safe_float(r.get("adj_score")), _safe_float(r.get("est_fees")),
        _safe_float(r.get("max_profit")), _safe_float(r.get("max_loss")),
        1 if r.get("selected") else 0, r.get("reject_reason"),
    ) for r in rows]
    with get_db_connection() as conn:
        conn.executemany(sql, payload)
        conn.commit()


# --- PAYOFF ---
def _exact_payoff_analysis(legs, spot, atm_iv, days_to_expiry):
    expiries = set(l.get("expiry", "") for l in legs)
    if len(expiries) > 1:
        return {"max_profit": 0.0, "max_loss": 0.0, "pop": 0.0, "breakevens": [], "error": "multi_expiry"}
    if days_to_expiry <= 0 or atm_iv <= 0 or spot is None or spot <= 0:
        return {"max_profit": 0.0, "max_loss": 0.0, "pop": 0.0, "breakevens": []}

    parsed = [{"strike": l["strike"], "premium": l["entry_price"], "side": l["side"],
               "kind": l["opt_type"], "qty": l["qty"]} for l in legs]

    def payoff(s):
        return sum(l["side"] * l["qty"] * (
            max(0.0, s - l["strike"] if l["kind"] == "CE" else l["strike"] - s) - l["premium"]
        ) for l in parsed)

    points = sorted({0.0, *(l["strike"] for l in parsed)})
    values = [payoff(s) for s in points]
    slope_right = sum(l["side"] * l["qty"] for l in parsed if l["kind"] == "CE")
    max_profit = inf if slope_right > 0 else max(values)
    max_loss = -inf if slope_right < 0 else min(values)

    roots = set()
    for s, v in zip(points, values):
        if abs(v) < 1e-9:
            roots.add(s)
    for a, b, p, q in zip(points, points[1:], values, values[1:]):
        if p * q < 0 and abs(p) >= 1e-9 and abs(q) >= 1e-9:
            roots.add(a - p * (b - a) / (q - p))
    last, value = points[-1], values[-1]
    if slope_right != 0 and -value / slope_right > 1e-9:
        roots.add(last - value / slope_right)

    boundaries = sorted(list(set(points) | roots))
    intervals = [(a, b) for a, b in zip(boundaries, boundaries[1:]) if payoff((a + b) / 2) > 1e-9]
    if payoff(boundaries[-1] + 1) > 1e-9:
        intervals.append((boundaries[-1], inf))

    T = days_to_expiry / 365.0
    def cdf(x):
        if x <= 0: return 0.0
        if x == inf: return 1.0
        if atm_iv <= 0 or T <= 0: return 0.5
        d2 = (log(x / spot) - 0.5 * (atm_iv ** 2) * T) / (atm_iv * sqrt(T))
        return _norm_cdf(d2)

    pop = sum(cdf(b) - cdf(a) for a, b in intervals)
    return {"max_profit": max_profit, "max_loss": max_loss, "pop": pop,
            "breakevens": sorted(list(roots))}


# --- FEES ---
def calculate_fees(legs, exit_values):
    total = 0.0
    for leg, exit_val in zip(legs, exit_values):
        qty = leg["qty"]
        entry = leg["entry_price"]
        entry_side = "BUY" if leg["side"] > 0 else "SELL"
        prem = entry * qty
        total += BROKERAGE_PER_ORDER + prem * EXCHANGE_TXN_CHARGE_RATE + prem * SEBI_CHARGE_RATE
        total += (BROKERAGE_PER_ORDER + prem * EXCHANGE_TXN_CHARGE_RATE) * GST_RATE
        if entry_side == "SELL":
            total += prem * STT_RATE_SELL
        if entry_side == "BUY":
            total += prem * STAMP_DUTY_BUY_RATE

        exit_side = "SELL" if leg["side"] > 0 else "BUY"
        prem = exit_val * qty
        total += BROKERAGE_PER_ORDER + prem * EXCHANGE_TXN_CHARGE_RATE + prem * SEBI_CHARGE_RATE
        total += (BROKERAGE_PER_ORDER + prem * EXCHANGE_TXN_CHARGE_RATE) * GST_RATE
        if exit_side == "SELL":
            total += prem * STT_RATE_SELL
        if exit_side == "BUY":
            total += prem * STAMP_DUTY_BUY_RATE
    return total


# --- TRADING DAYS ---
def is_market_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d.isoformat() not in NSE_HOLIDAYS

def get_trading_days(start_date: date, end_date: date) -> int:
    days = 0
    cur = start_date
    while cur < end_date:
        if is_market_trading_day(cur):
            days += 1
        cur += timedelta(days=1)
    return days


# --- TICKER ENGINE ---
class RealTimePaperTrader:
    def __init__(self, kite):
        self.kite = kite
        self.kws = KiteTicker(kite.api_key, kite.access_token)
        self.kws.on_ticks = self.on_ticks
        self.kws.on_connect = self.on_connect
        self.kws.on_error = self.on_ws_error
        self.kws.on_close = self.on_ws_close

        self.db = AsyncSQLiteWriter(DB_PATH)

        self.active_positions = []            # list of dicts
        self.option_tokens = {}               # {pos_id: {token: leg_index}}
        self.latest_prices = {}               # {token: price}
        self.last_tick_times = {}             # {token: ts}
        self.latest_spot = None

        self.last_log_time = time.time()
        self.lock = threading.RLock()
        self._last_stale_alert_ts = 0.0

    # ---- WS hooks ----
    def on_ws_error(self, ws, code=None, reason=None):
        logger.error(f"WS error code={code} reason={reason}")

    def on_ws_close(self, ws, code=None, reason=None):
        logger.warning(f"WS closed code={code} reason={reason}")

    def _emit_stale_alert(self, keys):
        now_ts = time.time()
        if now_ts - self._last_stale_alert_ts >= STALE_ALERT_INTERVAL_SECONDS:
            self._last_stale_alert_ts = now_ts
            logger.warning(f"Stale/missing option ticks: {', '.join(map(str, keys))}")

    # ---- resume ----
    def load_active_position(self):
        """Loads ALL unsettled positions (multi-position support)."""
        with self.lock:
            with get_db_connection() as conn:
                df = pd.read_sql_query(
                    "SELECT * FROM positions WHERE settled = 0 ORDER BY id ASC", conn)
            self.active_positions = []
            self.option_tokens.clear()
            self.latest_prices.clear()
            self.last_tick_times.clear()
            for _, row in df.iterrows():
                pos = row.to_dict()
                pos["legs"] = json.loads(pos["legs_json"])
                self.active_positions.append(pos)
            if self.active_positions:
                self._resolve_all_tokens()
                logger.info(f"Loaded {len(self.active_positions)} active position(s): "
                            f"{[p['id'] for p in self.active_positions]}")

    def _resolve_all_tokens(self):
        instruments = self.kite.instruments("NFO")
        df = pd.DataFrame(instruments)
        for pos in self.active_positions:
            tok_map = {}
            for i, leg in enumerate(pos["legs"]):
                m = df[df["tradingsymbol"] == leg["symbol"]]
                if not m.empty:
                    tok_map[int(m.iloc[0]["instrument_token"])] = i
            self.option_tokens[pos["id"]] = tok_map

    def subscribe_active_tokens(self):
        with self.lock:
            all_tokens = [256265]
            for tm in self.option_tokens.values():
                all_tokens.extend(tm.keys())
        try:
            self.kws.subscribe(all_tokens)
            self.kws.set_mode(self.kws.MODE_FULL, all_tokens)
            logger.info(f"Subscribed NIFTY + {len(all_tokens) - 1} option tokens.")
        except Exception as exc:
            logger.warning(f"Deferred subscribe: {exc}")

    def on_connect(self, ws, response):
        self.subscribe_active_tokens()

    # ---- tick handler ----
    def on_ticks(self, ws, ticks):
        with self.lock:
            if not self.active_positions:
                return
            now_ts = time.time()
            for tick in ticks:
                token = tick["instrument_token"]
                if token == 256265:
                    self.latest_spot = tick["last_price"]
                elif any(token in tm for tm in self.option_tokens.values()):
                    self.latest_prices[token] = tick["last_price"]
                    self.last_tick_times[token] = now_ts

            for pos in list(self.active_positions):
                self.evaluate_position(pos)

            if now_ts - self.last_log_time >= 10:
                self.log_to_db()
                self.last_log_time = now_ts

    # ---- MTM ----
    def _compute_mark_to_market(self, pos, allow_stale_fallback=True):
        gross = 0.0
        exit_values = []
        stale_keys = []
        now_ts = time.time()
        tok_map = self.option_tokens.get(pos["id"], {})

        for i, leg in enumerate(pos["legs"]):
            token = next((k for k, v in tok_map.items() if v == i), None)
            if token is None or token not in self.latest_prices:
                stale_keys.append(f"{leg['strike']}_{leg['opt_type']}")
                if not allow_stale_fallback:
                    return 0.0, 0.0, 0.0, [], stale_keys
                current_price = float(leg["entry_price"])
            else:
                if now_ts - self.last_tick_times.get(token, 0.0) > STALE_TICK_SECONDS:
                    stale_keys.append(f"{leg['strike']}_{leg['opt_type']}")
                    if not allow_stale_fallback:
                        return 0.0, 0.0, 0.0, [], stale_keys
                current_price = float(self.latest_prices[token])

            exit_price = (max(0.0, current_price - EXIT_SLIPPAGE_POINTS)
                          if leg["side"] > 0
                          else current_price + EXIT_SLIPPAGE_POINTS)
            exit_values.append(exit_price)
            gross += leg["side"] * leg["qty"] * (exit_price - leg["entry_price"])

        fees = calculate_fees(pos["legs"], exit_values)
        net = gross - fees
        return gross, net, fees, exit_values, stale_keys

    # ---- evaluate ----
    def evaluate_position(self, pos):
        now = datetime.now(IST)
        if now.time() < dt_time(9, 15) or now.time() > dt_time(15, 30):
            return

        exp_date = date.fromisoformat(pos["expiry"])
        exp_dt = datetime.combine(exp_date, dt_time(15, 30), tzinfo=IST)
        days_left = max(0.0, (exp_dt - now).total_seconds() / 86400.0)

        gross, net, fees, _, stale_keys = self._compute_mark_to_market(pos, allow_stale_fallback=True)

        # Stale-tick alert (throttled) — but keep evaluating using fallback prices so exit checks still run
        if stale_keys:
            self._emit_stale_alert(stale_keys)

        active_iv = self._estimate_active_iv(pos, days_left)
        exact = _exact_payoff_analysis(pos["legs"], self.latest_spot or pos["spot_at_entry"],
                                       active_iv, days_left)

        exit_triggered = False
        reason = ""

        # Debit stop
        nc = pos.get("net_cashflow") or 0.0
        if nc < 0 and net <= -(abs(nc) * DEBIT_STOP_LOSS_PCT):
            exit_triggered, reason = True, "debit_stop_loss"

        # Credit / short-vol stop: finite or unbounded
        if not exit_triggered and nc >= 0:
            ml = exact["max_loss"]
            if isfinite(ml) and ml < 0 and net <= ml:
                exit_triggered, reason = True, "max_loss_stop"
            elif not isfinite(ml):
                margin = float(pos.get("margin") or 0.0)
                if margin > 0 and net <= -0.15 * margin:
                    exit_triggered, reason = True, "unbounded_risk_stop"

        # Net profit target (fixes gross/net mismatch)
        if not exit_triggered and isfinite(exact["max_profit"]) and exact["max_profit"] > 0:
            if net >= PROFIT_TARGET_PCT * exact["max_profit"]:
                exit_triggered, reason = True, "net_profit_target"

        if not exit_triggered and days_left <= EXPIRY_BUFFER_DAYS:
            exit_triggered, reason = True, "expiry_buffer"

        entry_date = date.fromisoformat(pos["date"])
        days_held = get_trading_days(entry_date, now.date())
        if not exit_triggered and days_held >= MAX_HOLD_DAYS:
            exit_triggered, reason = True, "max_hold_days"

        if exit_triggered:
            logger.info(f"EXIT [{pos['id']}] {reason} | gross={gross:.2f} net={net:.2f} "
                        f"fees={fees:.2f} days={days_held}")
            self.db.enqueue(
                "UPDATE positions SET settled=1, settle_time=?, pnl_net=?, pnl_gross=?, "
                "exit_reason=?, days_held=? WHERE id=? AND settled=0",
                (now.isoformat(), net, gross, reason, days_held, pos["id"]),
            )
            with self.lock:
                self.active_positions = [p for p in self.active_positions if p["id"] != pos["id"]]
                self.option_tokens.pop(pos["id"], None)

    # ---- IV ----
    def _estimate_active_iv(self, pos, days_left):
        t_years = max(days_left, 0.0) / 365.0
        fallback = float(pos["legs"][0].get("iv_at_entry") or 0.16)
        if not self.latest_spot or t_years <= 0:
            return fallback
        tok_map = self.option_tokens.get(pos["id"], {})
        ivs = []
        for i, leg in enumerate(pos["legs"]):
            token = next((k for k, v in tok_map.items() if v == i), None)
            px = self.latest_prices.get(token) if token else None
            if px is None or px <= 0:
                continue
            ivs.append(implied_vol_bs(float(px), self.latest_spot, float(leg["strike"]),
                                      t_years, RISK_FREE_RATE, leg["opt_type"],
                                      default_iv=fallback))
        return sum(ivs) / len(ivs) if ivs else fallback

    # ---- logging ----
    def log_to_db(self):
        if not self.active_positions or not self.latest_spot:
            return
        now = datetime.now(IST)
        ts = now.isoformat()
        for pos in list(self.active_positions):
            exp_date = date.fromisoformat(pos["expiry"])
            exp_dt = datetime.combine(exp_date, dt_time(15, 30), tzinfo=IST)
            days_left = max(0.0, (exp_dt - now).total_seconds() / 86400.0)

            tok_map = self.option_tokens.get(pos["id"], {})
            opt_prices = {}
            for i, leg in enumerate(pos["legs"]):
                token = next((k for k, v in tok_map.items() if v == i), None)
                if token in self.latest_prices:
                    # collision-safe key
                    opt_prices[f"{leg['strike']}_{leg['opt_type'].upper()}"] = \
                        float(self.latest_prices[token])

            gross, net, _, _, _ = self._compute_mark_to_market(pos, allow_stale_fallback=True)
            active_iv = self._estimate_active_iv(pos, days_left)
            exact = _exact_payoff_analysis(pos["legs"], self.latest_spot, active_iv, days_left)

            self.db.enqueue(
                "INSERT INTO live_log (timestamp, position_id, pnl_gross, pnl_net, spot, "
                "exact_pop, opt_prices) VALUES (?,?,?,?,?,?,?)",
                (ts, pos["id"], gross, net, self.latest_spot, exact["pop"],
                 json.dumps(opt_prices)),
            )

    def start(self):
        self.load_active_position()
        self.kws.connect(threaded=True)


# --- REGIME / SCORING ---
def compute_nifty_vol_and_trend(kite, spot, now):
    from_dt = (now - timedelta(days=45)).strftime("%Y-%m-%d 09:15:00")
    to_dt = now.strftime("%Y-%m-%d %H:%M:00")
    try:
        candles = kite.historical_data(256265, from_dt, to_dt, "day")
        closes = np.array([c["close"] for c in candles if c.get("close")], dtype=float)
    except Exception as exc:
        logger.warning(f"RV fetch failed: {exc}")
        return {"rv_20d": None, "ret_5d": 0.0, "trend_state": "UNKNOWN"}

    if len(closes) < 21:
        return {"rv_20d": None, "ret_5d": 0.0, "trend_state": "UNKNOWN"}

    rets = np.diff(np.log(closes))
    rv_20d = float(np.std(rets[-20:], ddof=1) * math.sqrt(252))
    ret_5d = float(closes[-1] / closes[-6] - 1.0) if len(closes) >= 6 else 0.0
    trend_state = "TREND_UP" if ret_5d >= 0.025 else "TREND_DOWN" if ret_5d <= -0.025 else "RANGE"
    return {"rv_20d": rv_20d, "ret_5d": ret_5d, "trend_state": trend_state}


def select_regime_label(atm_iv, ctx):
    rv = ctx.get("rv_20d")
    trend = ctx.get("trend_state", "UNKNOWN")
    if rv is None or rv <= 0:
        return f"IV_ONLY_{trend}"
    spread = atm_iv - rv
    if spread >= MIN_IV_RV_FOR_SHORT_VOL and trend == "RANGE":
        return "VRP_RICH_RANGE"
    if spread >= MIN_IV_RV_FOR_SHORT_VOL:
        return "VRP_RICH_TREND"
    if spread <= -0.02:
        return "VRP_CHEAP_VOL"
    return f"NEUTRAL_{trend}"


def estimate_roundtrip_fee_drag(rep):
    legs_proxy = [{"qty": l.abs_qty, "side": l.side, "entry_price": float(l.exec_price)}
                  for l in rep.legs]
    return calculate_fees(legs_proxy, [float(l.exec_price) for l in rep.legs])


def score_candidate_net(rep, regime_label, atm_iv, rv_20d):
    est_fees = estimate_roundtrip_fee_drag(rep)
    max_profit = float(rep.max_profit or 0.0)
    max_loss = abs(float(rep.max_loss or 0.0))
    if math.isfinite(max_profit) and max_profit > 0 and est_fees > 0.35 * max_profit:
        return float(rep.composite_score), est_fees, "fee_drag_too_high"
    cat = (rep.category or "").lower()
    if any(k in cat for k in ("credit", "condor", "strangle", "short", "iron")) \
            and regime_label.startswith("VRP_CHEAP"):
        return float(rep.composite_score), est_fees, "vrp_unfavorable_for_short_vol"
    fee_penalty = min(0.5, est_fees / max(max_profit, 1.0)) \
        if math.isfinite(max_profit) and max_profit > 0 else 0.15
    tail_penalty = 0.0
    if math.isfinite(max_loss) and max_profit > 0 and math.isfinite(max_profit):
        rr = max_loss / max_profit
        if rr > 6.0:
            tail_penalty = min(0.35, (rr - 6.0) * 0.03)
    adj_score = float(rep.composite_score) * (1.0 - fee_penalty - tail_penalty)
    return adj_score, est_fees, None


# --- SCAN ---
def _select_valid_expiries(expiries, now):
    valid = []
    for exp in expiries:
        exp_dt = datetime.combine(exp, dt_time(15, 30), tzinfo=IST)
        days_left = (exp_dt - now).total_seconds() / 86400.0
        if days_left > EXPIRY_BUFFER_DAYS and get_trading_days(now.date(), exp) >= 1:
            valid.append(exp)
    return valid


def _trades_opened_today(today_str):
    with get_db_connection() as conn:
        df = pd.read_sql_query("SELECT COUNT(*) AS cnt FROM positions WHERE date = ?",
                               conn, params=(today_str,))
    return int(df.iloc[0]["cnt"]) if not df.empty else 0


def _in_exit_cooldown(now):
    with get_db_connection() as conn:
        df = pd.read_sql_query(
            "SELECT settle_time FROM positions WHERE settled = 1 AND settle_time IS NOT NULL "
            "ORDER BY settle_time DESC LIMIT 1", conn)
    if df.empty or not df.iloc[0]["settle_time"]:
        return False
    try:
        last = datetime.fromisoformat(str(df.iloc[0]["settle_time"]))
        if last.tzinfo is None:
            last = last.replace(tzinfo=IST)
        return (now - last).total_seconds() < SCAN_COOLDOWN_MINUTES * 60
    except Exception:
        return False


def run_morning_scan():
    logger.info("Running multi-factor strategy scan...")
    now = datetime.now(IST)
    kite = get_kite_client()
    cfg = ScannerConfig(max_capital_budget=800_000, max_allowed_loss=100_000, default_lots=5)
    feed = KiteNiftyDataFeed(kite, cfg)

    spot = feed.get_spot_price()
    raw_expiries, chain = feed.load_nifty_option_chain(spot)
    expiries = _select_valid_expiries(raw_expiries, now)
    if not expiries:
        logger.warning("No valid expiries found outside EXPIRY_BUFFER_DAYS.")
        return False

    atm = int(round(spot / 50.0) * 50)
    atm_iv = _pick_atm_iv(chain[expiries[0]], atm)
    ctx = compute_nifty_vol_and_trend(kite, spot, now)
    regime_label = select_regime_label(atm_iv, ctx)
    rv_20d = ctx.get("rv_20d")
    iv_rv_spread = (atm_iv - rv_20d) if (rv_20d is not None and atm_iv is not None) else None
    regime = RegimeDetector(kite, cfg).detect(atm_iv)

    logger.info(f"Context | Spot={spot:.2f} ATM_IV={atm_iv:.4f} RV20d={rv_20d} "
                f"Spread={iv_rv_spread} 5dRet={ctx['ret_5d']:.4f} Label={regime_label}")

    library = StrategyLibrary(expiries, chain, spot, 5, 50000, 10000, 0.03, 0.08, 0.75)
    candidates = library.generate_all(regime)
    evaluator = StrategyEvaluator(feed, cfg, spot, atm_iv)

    scored = []
    for name, cat, legs, multi in candidates:
        rep = evaluator.evaluate(name, cat, legs, multi, regime)
        if rep:
            adj_score, est_fees, reject_reason = score_candidate_net(rep, regime_label, atm_iv, rv_20d)
            scored.append((rep, adj_score, est_fees, reject_reason))

    scored.sort(key=lambda x: (x[3] is None, x[1]), reverse=True)
    winner = scored[0][0] if scored and scored[0][3] is None else None

    scan_ts = now.isoformat()
    log_rows = []
    for rep, adj_score, est_fees, reject_reason in scored[:MAX_CANDIDATE_LOG]:
        log_rows.append({
            "timestamp": scan_ts, "spot": spot, "atm_iv": atm_iv, "rv_20d": rv_20d,
            "iv_rv_spread": iv_rv_spread, "trend_ret_5d": ctx["ret_5d"],
            "regime_label": regime_label, "strategy_name": rep.name, "category": rep.category,
            "raw_score": rep.composite_score, "adj_score": adj_score, "est_fees": est_fees,
            "max_profit": rep.max_profit, "max_loss": rep.max_loss,
            "selected": winner is not None and rep is winner,
            "reject_reason": reject_reason if not (winner is not None and rep is winner) else None,
        })
    log_scan_candidates(log_rows)

    if winner is None:
        logger.info(f"No eligible candidate passed filters (evaluated {len(scored)}).")
        return False

    # Apply entry slippage to each leg BEFORE persisting
    slipped_legs = []
    for l in winner.legs:
        base_px = float(l.exec_price)
        slip_px = (max(0.05, base_px + ENTRY_SLIPPAGE_POINTS) if l.side > 0
                   else max(0.05, base_px - ENTRY_SLIPPAGE_POINTS))
        slipped_legs.append({
            "symbol": l.contract.tradingsymbol,
            "strike": l.contract.strike,
            "side": l.side,
            "qty": l.abs_qty,
            "opt_type": l.contract.opt_type,
            "entry_price": slip_px,
            "iv_at_entry": l.contract.iv,
            "expiry": l.contract.expiry.isoformat(),
        })

    with get_db_connection() as conn:
        conn.execute(
            """INSERT INTO positions (date, strategy_name, category, spot_at_entry, expiry,
                legs_json, net_cashflow, max_profit_pred, max_loss_pred, breakevens_json,
                days_held, settled, margin) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (str(now.date()), winner.name, winner.category, spot, expiries[0].isoformat(),
             json.dumps(slipped_legs), winner.net_cashflow, winner.max_profit,
             winner.max_loss, json.dumps(winner.breakevens), 0, 0, winner.required_margin),
        )
        conn.commit()
    logger.info(f"Trade entered: {winner.name} | Regime={regime_label} | Expiry={expiries[0].isoformat()}")
    return True


def scheduler_thread(trader):
    last_scan_ts = 0.0
    while True:
        now = datetime.now(IST)
        in_session = is_market_trading_day(now.date()) \
            and SCAN_START_TIME <= now.time() <= SCAN_END_TIME

        if in_session:
            with trader.lock:
                has_active = len(trader.active_positions) > 0
            if not has_active and (time.time() - last_scan_ts) >= SCAN_INTERVAL_SECONDS:
                if _in_exit_cooldown(now):
                    logger.info("In post-exit cooldown; skipping scan.")
                    last_scan_ts = time.time()
                else:
                    today_str = str(now.date())
                    if _trades_opened_today(today_str) < MAX_TRADES_PER_DAY:
                        last_scan_ts = time.time()
                        if run_morning_scan():
                            trader.load_active_position()
                            if trader.active_positions:
                                trader.subscribe_active_tokens()
        time.sleep(15)


if __name__ == "__main__":
    init_db()
    kite = get_kite_client()
    trader = RealTimePaperTrader(kite)
    trader.start()
    threading.Thread(target=scheduler_thread, args=(trader,), daemon=True).start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        trader.db.close()