"""
Execution Engine
- Paper trading mode (default, safe)
- Live MT5 order placement when LIVE_TRADING = True
- Position management (move SL to breakeven)
- Daily risk limits (max trades, max drawdown)
- Max concurrent positions / per-symbol limits
- Correlation filter (don't double-up correlated exposure)
- News blackout filter
- All orders logged to SQLite
"""
import sqlite3
import logging
import json
import os
from datetime import datetime, timezone, timedelta, date as date_type
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

UTC = timezone.utc

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


# ── Database ──────────────────────────────────────────────────

def _init_db(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp     TEXT,
            symbol        TEXT,
            direction     TEXT,
            entry_price   REAL,
            sl_price      REAL,
            tp_price      REAL,
            lot_size      REAL,
            sl_pips       REAL,
            tp_pips       REAL,
            risk_reward   REAL,
            win_rate      REAL,
            strategy_name TEXT,
            confluence    TEXT,
            signal_strength TEXT,
            status        TEXT DEFAULT 'open',
            close_price   REAL,
            close_time    TEXT,
            pnl_pips      REAL,
            pnl_r         REAL,
            mt5_ticket    INTEGER,
            is_paper      INTEGER DEFAULT 1
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_stats (
            trade_date    TEXT PRIMARY KEY,
            trades_count  INTEGER DEFAULT 0,
            daily_pnl_r   REAL DEFAULT 0,
            daily_pnl_usd REAL DEFAULT 0
        )
    """)
    conn.commit()
    return conn


# ── News Calendar ─────────────────────────────────────────────

class NewsFilter:
    """
    Blocks trading within blackout_minutes before/after high-impact events.
    Checks both hardcoded recurring events and an optional CSV file.
    """

    def __init__(self, blackout_minutes: int = 30, csv_path: str | None = None):
        self.blackout     = timedelta(minutes=blackout_minutes)
        self._csv_events  = []
        if csv_path and os.path.exists(csv_path):
            self._load_csv(csv_path)

    def _load_csv(self, path: str):
        import csv
        try:
            with open(path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        dt = datetime.strptime(
                            f"{row['date']} {row['time_utc']}", "%Y-%m-%d %H:%M"
                        ).replace(tzinfo=UTC)
                        self._csv_events.append(dt)
                    except Exception:
                        pass
            logger.info(f"Loaded {len(self._csv_events)} news events from {path}")
        except Exception as e:
            logger.warning(f"Could not load news CSV: {e}")

    def _recurring_events_today(self, now: datetime) -> list[datetime]:
        """Generate event datetimes for today based on recurring patterns."""
        events = []
        yr, mo, day = now.year, now.month, now.day
        dow = now.weekday()

        # NFP: first Friday of month at 13:30 UTC
        if dow == 4:  # Friday
            first_fri = date_type(yr, mo, 1)
            while first_fri.weekday() != 4:
                first_fri = date_type(yr, mo, first_fri.day + 1)
            if first_fri.day == day:
                events.append(datetime(yr, mo, day, 13, 30, tzinfo=UTC))

        # Weekly initial jobless claims: every Thursday 13:30 UTC
        if dow == 3:
            events.append(datetime(yr, mo, day, 13, 30, tzinfo=UTC))

        return events

    def is_blocked(self, now: datetime | None = None) -> tuple[bool, str]:
        """
        Returns (is_blocked, reason).
        is_blocked=True means do NOT open new positions.
        """
        if now is None:
            now = datetime.now(UTC)

        # Check CSV events
        for event_dt in self._csv_events:
            if abs((event_dt - now).total_seconds()) < self.blackout.total_seconds():
                return True, f"Near scheduled event at {event_dt.strftime('%H:%M UTC')}"

        # Check recurring
        for event_dt in self._recurring_events_today(now):
            if abs((event_dt - now).total_seconds()) < self.blackout.total_seconds():
                diff_min = (event_dt - now).total_seconds() / 60
                label = "before" if diff_min > 0 else "after"
                return True, f"News blackout ({abs(diff_min):.0f}min {label} recurring event)"

        return False, ""


# ── Correlation Filter ────────────────────────────────────────

class CorrelationFilter:
    """
    Prevent opening correlated positions simultaneously.
    If two symbols have correlation > threshold, treat as same exposure.
    """
    # Hardcoded high-correlation pairs (update from live correlation data)
    KNOWN_CORRELATED = {
        frozenset({"EURUSD", "GBPUSD"}): 0.85,
        frozenset({"EURUSD", "AUDUSD"}): 0.75,
        frozenset({"EURUSD", "NZDUSD"}): 0.72,
        frozenset({"GBPUSD", "AUDUSD"}): 0.70,
        frozenset({"USDJPY", "USDCHF"}): 0.80,
        frozenset({"NAS100", "SP500"}):  0.95,
        frozenset({"NAS100", "US30"}):   0.88,
        frozenset({"SP500", "US30"}):    0.90,
        frozenset({"XAUUSD", "XAGUSD"}): 0.85,
    }

    def __init__(self, threshold: float = 0.70,
                 live_corr_matrix: dict | None = None):
        self.threshold = threshold
        self.live_corr = live_corr_matrix or {}

    def is_correlated(self, symbol: str, open_positions: list[dict]) -> tuple[bool, str]:
        """
        Returns (correlated, reason).
        True = don't open new position due to correlation risk.
        """
        new_dir = None
        for pos in open_positions:
            pair = frozenset({symbol, pos["symbol"]})
            corr = self.live_corr.get(symbol, {}).get(pos["symbol"])
            if corr is None:
                corr = self.KNOWN_CORRELATED.get(pair, 0.0)
            if abs(corr) >= self.threshold:
                new_dir = new_dir  # direction not yet known here
                return True, (
                    f"Correlation with {pos['symbol']} is {corr:.2f} (≥{self.threshold}). "
                    f"Already {pos['direction']} {pos['symbol']}."
                )
        return False, ""


# ── Executor ─────────────────────────────────────────────────

class Executor:
    """
    Handles order lifecycle:
    - Risk checks (limits, correlation, news)
    - Paper logging OR live MT5 execution
    - Position monitoring (breakeven, trailing stop)
    - Daily stats tracking
    """

    def __init__(self, config: dict, db_path: str = "output/paper_trades.db",
                 live_trading: bool = False,
                 mt5_connection=None):
        self.live       = live_trading
        self.mt5        = mt5_connection  # MT5Connection instance (from data_fetcher)
        self.db         = _init_db(db_path)
        self.news_filter = NewsFilter(
            blackout_minutes=config.get("news_blackout_minutes", 30),
            csv_path=config.get("news_csv_file"),
        )
        self.corr_filter = CorrelationFilter(
            threshold=config.get("correlation_limit", 0.70),
        )
        self.max_daily_trades     = config.get("max_daily_trades", 5)
        self.max_daily_loss_pct   = config.get("max_daily_loss_pct", 3.0)
        self.max_open_positions   = config.get("max_open_positions", 4)
        self.max_per_symbol       = config.get("max_positions_per_symbol", 1)
        self.breakeven_trigger_r  = config.get("breakeven_trigger_r", 1.5)
        self.account_balance      = config.get("account_balance", 10000.0)

        # In-memory daily counters (reset at midnight)
        self._today          = datetime.now(UTC).date()
        self._daily_trades   = 0
        self._daily_pnl_r    = 0.0

    # ── Risk Checks ───────────────────────────────────────────

    def _check_daily_limits(self) -> tuple[bool, str]:
        today = datetime.now(UTC).date()
        if today != self._today:
            self._reset_daily_counters()

        if self._daily_trades >= self.max_daily_trades:
            return False, f"Max daily trades reached ({self._daily_trades}/{self.max_daily_trades})"

        daily_loss_r = -self._daily_pnl_r
        loss_pct     = daily_loss_r / max(self.account_balance / 100, 1)
        if loss_pct >= self.max_daily_loss_pct:
            return False, f"Max daily loss reached ({loss_pct:.1f}% ≥ {self.max_daily_loss_pct}%)"

        return True, ""

    def _check_position_limits(self, symbol: str) -> tuple[bool, str]:
        open_pos = self._get_open_positions()
        if len(open_pos) >= self.max_open_positions:
            return False, f"Max open positions reached ({len(open_pos)}/{self.max_open_positions})"
        symbol_pos = [p for p in open_pos if p["symbol"] == symbol]
        if len(symbol_pos) >= self.max_per_symbol:
            return False, f"Max positions for {symbol} reached ({len(symbol_pos)}/{self.max_per_symbol})"
        return True, ""

    def check_all_filters(self, signal: dict) -> tuple[bool, str]:
        """
        Run all pre-trade filters. Returns (can_trade, reason).
        """
        # News blackout
        blocked, reason = self.news_filter.is_blocked()
        if blocked:
            return False, f"NEWS FILTER: {reason}"

        # Daily limits
        ok, reason = self._check_daily_limits()
        if not ok:
            return False, f"DAILY LIMIT: {reason}"

        # Position limits
        ok, reason = self._check_position_limits(signal["symbol"])
        if not ok:
            return False, f"POSITION LIMIT: {reason}"

        # Correlation filter
        open_pos = self._get_open_positions()
        correlated, reason = self.corr_filter.is_correlated(signal["symbol"], open_pos)
        if correlated:
            return False, f"CORRELATION: {reason}"

        return True, ""

    # ── Order Execution ───────────────────────────────────────

    def execute_signal(self, signal: dict) -> dict:
        """
        Main entry point: check filters and place/log the order.
        Returns a result dict with status and ticket/log_id.
        """
        can_trade, reason = self.check_all_filters(signal)
        if not can_trade:
            logger.info(f"Signal blocked for {signal['symbol']}: {reason}")
            return {"status": "blocked", "reason": reason}

        if self.live and MT5_AVAILABLE and self.mt5:
            return self._place_live_order(signal)
        else:
            return self._log_paper_trade(signal)

    def _log_paper_trade(self, signal: dict) -> dict:
        """Log a paper trade to the database."""
        try:
            cursor = self.db.execute("""
                INSERT INTO trades
                  (timestamp, symbol, direction, entry_price, sl_price, tp_price,
                   lot_size, sl_pips, tp_pips, risk_reward, win_rate,
                   strategy_name, confluence, signal_strength, is_paper)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)
            """, (
                signal.get("timestamp"),
                signal.get("symbol"),
                signal.get("direction"),
                signal.get("entry_price"),
                signal.get("sl_price"),
                signal.get("tp_price"),
                signal.get("lot_size"),
                signal.get("sl_pips"),
                signal.get("tp_pips"),
                signal.get("risk_reward"),
                signal.get("historical_win_rate"),
                signal.get("strategy_name", "signal_generator"),
                json.dumps(signal.get("confluence_factors", [])),
                signal.get("signal_strength"),
            ))
            self.db.commit()
            log_id = cursor.lastrowid
            self._daily_trades += 1
            logger.info(
                f"[PAPER] {signal['direction']} {signal['symbol']} @ {signal['entry_price']} "
                f"SL={signal['sl_price']} TP={signal['tp_price']} "
                f"Lots={signal['lot_size']} | DB id={log_id}"
            )
            return {"status": "paper_logged", "log_id": log_id}
        except Exception as e:
            logger.error(f"Paper log failed: {e}")
            return {"status": "error", "reason": str(e)}

    def _place_live_order(self, signal: dict) -> dict:
        """
        Place a real MT5 order. Only called when LIVE_TRADING=True.
        Always includes SL and TP in the order.
        """
        if not MT5_AVAILABLE:
            logger.error("MT5 not available — cannot place live order")
            return {"status": "error", "reason": "MT5_not_available"}

        symbol    = signal["symbol"]
        direction = signal["direction"]
        lot_size  = signal.get("lot_size", 0.01)
        sl_price  = signal.get("sl_price")
        tp_price  = signal.get("tp_price")

        order_type = mt5.ORDER_TYPE_BUY if direction == "LONG" else mt5.ORDER_TYPE_SELL

        # Get current price
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return {"status": "error", "reason": f"Could not get tick for {symbol}"}
        price = tick.ask if direction == "LONG" else tick.bid

        request = {
            "action":    mt5.TRADE_ACTION_DEAL,
            "symbol":    symbol,
            "volume":    lot_size,
            "type":      order_type,
            "price":     price,
            "sl":        sl_price,
            "tp":        tp_price,
            "deviation": 20,
            "magic":     20250321,
            "comment":   f"stat_agent|{signal.get('signal_strength','?')}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            err = result.comment if result else mt5.last_error()
            logger.error(f"Order failed for {symbol}: {err}")
            return {"status": "error", "reason": str(err)}

        ticket = result.order
        self._daily_trades += 1
        # Log to DB as live trade
        try:
            self.db.execute("""
                INSERT INTO trades
                  (timestamp, symbol, direction, entry_price, sl_price, tp_price,
                   lot_size, sl_pips, tp_pips, risk_reward, win_rate,
                   strategy_name, confluence, signal_strength, is_paper, mt5_ticket)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?)
            """, (
                signal.get("timestamp"),
                symbol, direction, price, sl_price, tp_price,
                lot_size, signal.get("sl_pips"), signal.get("tp_pips"),
                signal.get("risk_reward"), signal.get("historical_win_rate"),
                signal.get("strategy_name", "signal_generator"),
                json.dumps(signal.get("confluence_factors", [])),
                signal.get("signal_strength"), ticket,
            ))
            self.db.commit()
        except Exception as e:
            logger.warning(f"DB log for live order failed: {e}")

        logger.info(f"[LIVE] {direction} {symbol} @ {price} SL={sl_price} TP={tp_price} Ticket={ticket}")
        return {"status": "live_placed", "ticket": ticket, "price": price}

    # ── Position Management ───────────────────────────────────

    def manage_positions(self, current_prices: dict[str, float] | None = None):
        """
        Check open positions and move SL to breakeven when triggered.
        current_prices: {symbol: current_price} — fetched from MT5 or passed in.
        """
        open_pos = self._get_open_positions()
        for pos in open_pos:
            try:
                self._check_breakeven(pos, current_prices)
            except Exception as e:
                logger.warning(f"manage_positions error for {pos.get('symbol')}: {e}")

    def _check_breakeven(self, pos: dict, current_prices: dict | None):
        """Move SL to entry price (breakeven) when triggered."""
        symbol     = pos["symbol"]
        entry      = pos["entry_price"]
        sl         = pos["sl_price"]
        direction  = pos["direction"]
        be_trigger = self.breakeven_trigger_r

        current = None
        if current_prices:
            current = current_prices.get(symbol)
        elif MT5_AVAILABLE and self.mt5:
            tick = mt5.symbol_info_tick(symbol)
            current = tick.bid if direction == "LONG" else tick.ask if tick else None

        if current is None:
            return

        sl_dist = abs(entry - sl)
        if sl_dist <= 0:
            return
        move_in_r = abs(current - entry) / sl_dist

        if move_in_r >= be_trigger:
            # SL should be at entry
            if direction == "LONG" and sl < entry:
                self._move_sl(pos, entry)
            elif direction == "SHORT" and sl > entry:
                self._move_sl(pos, entry)

    def _move_sl(self, pos: dict, new_sl: float):
        """Move SL to new_sl. In live mode: MT5 SLTP modify; in paper: DB update."""
        symbol = pos["symbol"]
        if self.live and MT5_AVAILABLE:
            ticket = pos.get("mt5_ticket")
            if ticket is None:
                return
            request = {
                "action":   mt5.TRADE_ACTION_SLTP,
                "symbol":   symbol,
                "sl":       new_sl,
                "tp":       pos.get("tp_price"),
                "position": ticket,
            }
            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.info(f"[LIVE] SL moved to breakeven for {symbol} ticket={ticket}")
            else:
                logger.warning(f"SL move failed for {symbol}: {mt5.last_error()}")
        else:
            self.db.execute(
                "UPDATE trades SET sl_price=? WHERE id=?",
                (new_sl, pos["id"])
            )
            self.db.commit()
            logger.info(f"[PAPER] SL moved to breakeven ({new_sl}) for {symbol} id={pos['id']}")

    # ── Daily Stats ───────────────────────────────────────────

    def reset_daily_counters(self):
        self._reset_daily_counters()
        logger.info("Daily counters reset")

    def _reset_daily_counters(self):
        self._today        = datetime.now(UTC).date()
        self._daily_trades = 0
        self._daily_pnl_r  = 0.0

    def update_daily_pnl(self, pnl_r: float):
        self._daily_pnl_r += pnl_r

    def get_daily_summary(self) -> dict:
        open_pos = self._get_open_positions()
        return {
            "date":           self._today.isoformat(),
            "trades_today":   self._daily_trades,
            "max_trades":     self.max_daily_trades,
            "daily_pnl_r":    round(self._daily_pnl_r, 3),
            "open_positions": len(open_pos),
            "max_positions":  self.max_open_positions,
            "mode":           "LIVE" if self.live else "PAPER",
        }

    # ── Query Helpers ─────────────────────────────────────────

    def _get_open_positions(self) -> list[dict]:
        """Return open paper trades from DB (not yet closed)."""
        try:
            cursor = self.db.execute(
                "SELECT id, symbol, direction, entry_price, sl_price, tp_price, "
                "lot_size, mt5_ticket FROM trades WHERE status='open'"
            )
            cols = [d[0] for d in cursor.description]
            return [dict(zip(cols, row)) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"_get_open_positions error: {e}")
            return []

    def close_position(self, trade_id: int, close_price: float,
                       close_time: str | None = None,
                       mt5_ticket: int | None = None):
        """Record a position close and update PnL."""
        if close_time is None:
            close_time = datetime.now(UTC).isoformat()
        cursor = self.db.execute(
            "SELECT direction, entry_price, sl_price FROM trades WHERE id=?",
            (trade_id,)
        )
        row = cursor.fetchone()
        if not row:
            return
        direction, entry, sl = row
        sl_dist = abs(entry - sl)
        pnl_r   = 0.0
        if sl_dist > 0:
            diff  = (close_price - entry) if direction == "LONG" else (entry - close_price)
            pnl_r = diff / sl_dist

        self.db.execute("""
            UPDATE trades SET status='closed', close_price=?, close_time=?, pnl_r=?
            WHERE id=?
        """, (close_price, close_time, round(pnl_r, 4), trade_id))
        self.db.commit()
        self.update_daily_pnl(pnl_r)
        logger.info(f"Position {trade_id} closed @ {close_price} | PnL: {pnl_r:+.2f}R")

    def get_trade_history(self, limit: int = 100) -> list[dict]:
        try:
            cursor = self.db.execute(
                "SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)
            )
            cols = [d[0] for d in cursor.description]
            return [dict(zip(cols, row)) for row in cursor.fetchall()]
        except Exception:
            return []
