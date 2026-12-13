"""
Reporter & Dashboard Data Generator
- Portfolio summary (open positions, daily P&L, equity curve)
- Strategy performance (rolling 30/90/180 day windows)
- Signal history (last 100 signals with outcomes)
- Weekly outlook per instrument
- Optional Telegram notifications
"""
import json
import logging
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)

UTC = timezone.utc

# ── Telegram ──────────────────────────────────────────────────

class TelegramNotifier:
    """
    Send Telegram messages when configured.
    Requires python-telegram-bot: pip install python-telegram-bot
    """

    def __init__(self, token: str, chat_id: str, enabled: bool = True,
                 live_mode: bool = False):
        self.enabled   = enabled and bool(token) and bool(chat_id)
        self.token     = token
        self.chat_id   = chat_id
        self.live_mode = live_mode
        self._bot      = None
        if self.enabled:
            self._init_bot()

    def _init_bot(self):
        try:
            from telegram import Bot
            self._bot = Bot(token=self.token)
            logger.info("Telegram bot initialised")
        except ImportError:
            logger.warning("python-telegram-bot not installed. pip install python-telegram-bot")
            self.enabled = False
        except Exception as e:
            logger.warning(f"Telegram init failed: {e}")
            self.enabled = False

    def send(self, message: str):
        if not self.enabled or self._bot is None:
            return
        try:
            import asyncio
            asyncio.run(self._bot.send_message(chat_id=self.chat_id, text=message,
                                               parse_mode="Markdown"))
        except Exception as e:
            logger.warning(f"Telegram send failed: {e}")

    def notify_signal(self, signal: dict):
        if not self.enabled:
            return

        sym       = signal.get("symbol", "?")
        direction = signal.get("direction", "?")
        strength  = signal.get("signal_strength", "?")

        arrow = "LONG" if direction == "LONG" else "SHORT"
        bar   = "=" * 28

        # ── Trade levels ──────────────────────────────────────────
        entry  = signal.get("entry_price")
        sl     = signal.get("sl_price")
        tp     = signal.get("tp_price")
        sl_pip = signal.get("sl_pips")
        tp_pip = signal.get("tp_pips")
        rr     = signal.get("risk_reward")
        lots   = signal.get("lot_size")
        risk   = signal.get("risk_usd")

        # ── Win rate block ────────────────────────────────────────
        wr          = signal.get("historical_win_rate")
        wr_source   = signal.get("win_rate_source", "averaged_individual")
        wr_sample   = signal.get("win_rate_sample")
        wr_pvalue   = signal.get("win_rate_p_value")
        wr_measured = wr_source != "averaged_individual"

        if wr is None:
            wr_label = "n/a"
        elif wr_measured:
            wr_label = f"{wr}%  (n={wr_sample}"
            if wr_pvalue is not None:
                wr_label += f", p={wr_pvalue:.3f}"
            wr_label += ")  [MEASURED JOINT]"
        else:
            wr_label = f"{wr}%  [avg of individual conditions]"

        # Expectancy at 1:1 R:R
        if wr is not None:
            exp = round((wr / 100) * 1.0 - (1 - wr / 100) * 1.0, 2)
            exp_str = f"+{exp:.2f}R" if exp >= 0 else f"{exp:.2f}R"
        else:
            exp_str = "n/a"

        # ── Individual conditions ─────────────────────────────────
        raw_factors = signal.get("_factors", [])
        cond_lines  = []
        for f in raw_factors:
            name  = f.get("factor", "?")
            f_wr  = f.get("win_rate")
            f_n   = f.get("sample_size")
            f_pv  = f.get("p_value")
            parts = [f"  - {name}"]
            if f_wr is not None:
                stat = f"  WR={f_wr:.1f}%"
                if f_n:
                    stat += f" (n={f_n}"
                    if f_pv is not None:
                        stat += f", p={f_pv:.3f}"
                    stat += ")"
                parts.append(stat)
            cond_lines.append("\n".join(parts))

        # Fallback to plain factor list if _factors not attached
        if not cond_lines:
            cond_lines = [f"  - {f}" for f in signal.get("confluence_factors", [])]

        # ── Regime ────────────────────────────────────────────────
        regime     = signal.get("regime")
        vol_regime = signal.get("vol_regime")
        adx        = signal.get("adx")
        regime_str = ""
        if regime or vol_regime:
            parts = []
            if regime:
                parts.append(regime)
            if adx is not None:
                parts.append(f"ADX={adx:.1f}")
            if vol_regime:
                parts.append(vol_regime)
            regime_str = f"\n*Regime:* {' | '.join(parts)}"

        # ── Structure context ─────────────────────────────────────
        struct_str = ""
        bos = signal.get("recent_bos")
        if bos:
            struct_str = f"\n*Structure:* {bos.replace('_', ' ')}"

        # ── Assemble message ──────────────────────────────────────
        n_conds = len(raw_factors) or len(signal.get("confluence_factors", []))

        msg = (
            f"`{bar}`\n"
            f"*{arrow} {sym}*  [{strength}  {n_conds} conditions]\n"
            f"`{bar}`\n"
            f"\n"
            f"*Entry:*  `{entry}`\n"
            f"*SL:*     `{sl}`  (-{sl_pip} pips)\n"
            f"*TP:*     `{tp}`  (+{tp_pip} pips)\n"
            f"*R:R:*    {rr}   |   Lots: {lots}   |   Risk: ${(risk or 0):.0f}\n"
            f"\n"
            f"*Historical Win Rate:*  {wr_label}\n"
            f"*Expectancy (1:1 RR):* {exp_str} per trade\n"
            f"\n"
            f"*Conditions ({n_conds}):*\n"
            + "\n".join(cond_lines)
            + regime_str
            + struct_str
            + f"\n\n_{signal.get('timestamp', '')}  |  {'LIVE' if self.live_mode else 'PAPER'}_"
        )
        self.send(msg)

    def notify_trade_open(self, trade: dict, mode: str = "PAPER"):
        if not self.enabled:
            return
        msg = (
            f"*[{mode}] TRADE OPENED*\n"
            f"`{trade.get('symbol')}` {trade.get('direction')}\n"
            f"@ {trade.get('entry_price')} | Lots: {trade.get('lot_size')}\n"
            f"SL: {trade.get('sl_price')} | TP: {trade.get('tp_price')}"
        )
        self.send(msg)

    def notify_trade_close(self, trade: dict, pnl_r: float, mode: str = "PAPER"):
        if not self.enabled:
            return
        emoji = "+" if pnl_r >= 0 else ""
        msg = (
            f"*[{mode}] TRADE CLOSED*\n"
            f"`{trade.get('symbol')}` {trade.get('direction')}\n"
            f"P&L: {emoji}{pnl_r:.2f}R @ {trade.get('close_price')}"
        )
        self.send(msg)

    def notify_daily_summary(self, summary: dict):
        if not self.enabled:
            return
        pnl  = summary.get("daily_pnl_r", 0)
        sign = "+" if pnl >= 0 else ""
        msg  = (
            f"*DAILY SUMMARY — {summary.get('date')}*\n"
            f"Trades: {summary.get('trades_today')}/{summary.get('max_trades')}\n"
            f"Daily P&L: {sign}{pnl:.2f}R\n"
            f"Open positions: {summary.get('open_positions')}\n"
            f"Mode: {summary.get('mode')}"
        )
        self.send(msg)

    def notify_risk_limit(self, reason: str):
        if not self.enabled:
            return
        self.send(f"*RISK LIMIT HIT*\n{reason}")


# ── Reporter ──────────────────────────────────────────────────

class Reporter:
    """
    Generates JSON reports and optionally sends Telegram notifications.
    """

    def __init__(self, output_dir: str = "output",
                 telegram_config: dict | None = None,
                 live_mode: bool = False):
        self.output_dir  = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.live_mode   = live_mode

        tg = telegram_config or {}
        self.telegram = TelegramNotifier(
            token=tg.get("token", ""),
            chat_id=tg.get("chat_id", ""),
            enabled=tg.get("enabled", False),
            live_mode=live_mode,
        )

    # ── Signal Events ─────────────────────────────────────────

    def on_signal(self, signal: dict):
        """Called when a new signal is generated."""
        self.telegram.notify_signal(signal)
        self._append_signal_history(signal)

    def on_trade_open(self, trade: dict):
        """Called when a trade is opened (paper or live)."""
        mode = "LIVE" if self.live_mode else "PAPER"
        self.telegram.notify_trade_open(trade, mode)

    def on_trade_close(self, trade: dict, pnl_r: float):
        """Called when a trade closes."""
        mode = "LIVE" if self.live_mode else "PAPER"
        self.telegram.notify_trade_close(trade, pnl_r, mode)

    def on_daily_summary(self, summary: dict):
        """Called at end of day."""
        self.telegram.notify_daily_summary(summary)

    def on_risk_limit(self, reason: str):
        """Called when a risk limit is hit."""
        self.telegram.notify_risk_limit(reason)

    # ── Report Generation ─────────────────────────────────────

    def portfolio_summary(self, executor, data_dict: dict | None = None) -> dict:
        """
        Generate a portfolio summary: open positions, daily P&L, equity curve.
        executor: Executor instance for trade history access.
        """
        daily     = executor.get_daily_summary()
        history   = executor.get_trade_history(200)
        open_pos  = [t for t in history if t.get("status") == "open"]
        closed    = [t for t in history if t.get("status") == "closed"]

        equity_curve = self._build_equity_curve(closed)
        total_r      = sum(t.get("pnl_r", 0) for t in closed if t.get("pnl_r") is not None)
        wins         = [t for t in closed if (t.get("pnl_r") or 0) > 0]
        losses       = [t for t in closed if (t.get("pnl_r") or 0) < 0]

        return {
            "generated_at":      datetime.now(UTC).isoformat(),
            "mode":              "LIVE" if self.live_mode else "PAPER",
            "daily":             daily,
            "open_positions":    open_pos,
            "closed_trades":     len(closed),
            "total_return_r":    round(total_r, 3),
            "win_rate":          round(len(wins) / max(len(closed), 1) * 100, 1),
            "profit_factor":     self._profit_factor(closed),
            "equity_curve":      equity_curve[-50:],   # last 50 points
        }

    def strategy_performance(self, executor, windows: list[int] = None) -> dict:
        """
        Per-strategy rolling performance over 30/90/180 day windows.
        """
        if windows is None:
            windows = [30, 90, 180]
        history = executor.get_trade_history(500)
        closed  = [t for t in history if t.get("status") == "closed" and t.get("close_time")]

        results = {}
        for window in windows:
            cutoff = (datetime.now(UTC) - timedelta(days=window)).isoformat()
            recent = [t for t in closed if t.get("close_time", "") >= cutoff]
            # Group by strategy
            by_strat = {}
            for trade in recent:
                name = trade.get("strategy_name", "unknown")
                by_strat.setdefault(name, []).append(trade)

            window_results = {}
            for strat, trades in by_strat.items():
                r_vals  = [t.get("pnl_r", 0) for t in trades if t.get("pnl_r") is not None]
                wins    = sum(1 for r in r_vals if r > 0)
                total   = len(r_vals)
                exp     = np.mean(r_vals) if r_vals else 0
                pf      = self._profit_factor_from_r(r_vals)
                sharpe  = self._sharpe(r_vals)
                window_results[strat] = {
                    "trades":          total,
                    "win_rate":        round(wins / max(total, 1) * 100, 1),
                    "expectancy_r":    round(float(exp), 4),
                    "profit_factor":   pf,
                    "sharpe_ratio":    sharpe,
                    "total_return_r":  round(sum(r_vals), 3),
                }
            results[f"{window}d"] = window_results

        return results

    def signal_history(self, limit: int = 100) -> list[dict]:
        """Return last N signals from signal history file."""
        path = self.output_dir / "signal_history.json"
        if not path.exists():
            return []
        try:
            with open(path) as f:
                data = json.load(f)
            return data[-limit:]
        except Exception:
            return []

    def weekly_outlook(self, analysis_dict: dict[str, dict]) -> dict:
        """
        Per-instrument summary of what strategies are active and what
        the agent is looking for in the coming week.
        """
        outlook = {}
        for symbol, analysis in analysis_dict.items():
            strategies = analysis.get("strategies", [])
            top_strats = strategies[:5] if strategies else []

            # Summarise biases
            weekly_hl = analysis.get("time_structure", {}).get("weekly_hl", {})
            dow_rets   = analysis.get("time_structure", {}).get("day_of_week_returns", {})
            vol        = analysis.get("volatility", {})

            range_p50 = vol.get("range_percentiles", {}).get("p50", None)
            atr_data  = vol.get("atr_exhaustion", {})

            outlook[symbol] = {
                "top_strategies": [
                    {
                        "name":     s.get("name"),
                        "edge":     s.get("edge", s.get("edge_pct")),
                        "win_rate": s.get("win_rate"),
                        "type":     s.get("type"),
                        "action":   s.get("action"),
                    }
                    for s in top_strats
                ],
                "most_common_high_day": weekly_hl.get("most_common_high_day", "N/A"),
                "most_common_low_day":  weekly_hl.get("most_common_low_day", "N/A"),
                "avg_daily_range_pct":  range_p50,
                "day_biases": {
                    day: {"bullish_pct": info.get("bullish_pct"), "avg_range_pct": info.get("avg_range_pct")}
                    for day, info in (dow_rets or {}).items()
                },
                "volatility_note": self._vol_note(atr_data),
            }
        return outlook

    def save_full_analysis(self, analysis_dict: dict):
        """Save the full analysis results to JSON (for dashboard consumption)."""
        path = self.output_dir / "analysis_results.json"
        try:
            with open(path, "w") as f:
                json.dump(self._clean(analysis_dict), f, indent=2, default=str)
            logger.info(f"Analysis saved to {path}")
        except Exception as e:
            logger.error(f"Failed to save analysis: {e}")

    def save_report(self, report: dict, filename: str):
        """Save any report dict to output directory."""
        path = self.output_dir / filename
        try:
            with open(path, "w") as f:
                json.dump(self._clean(report), f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Failed to save report {filename}: {e}")

    # ── Helpers ───────────────────────────────────────────────

    def _append_signal_history(self, signal: dict):
        path = self.output_dir / "signal_history.json"
        try:
            if path.exists():
                with open(path) as f:
                    history = json.load(f)
            else:
                history = []
            # Strip internal fields
            record = {k: v for k, v in signal.items() if not k.startswith("_")}
            history.append(record)
            # Keep last 500
            history = history[-500:]
            with open(path, "w") as f:
                json.dump(history, f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"Signal history append failed: {e}")

    def _build_equity_curve(self, closed_trades: list[dict]) -> list[dict]:
        if not closed_trades:
            return []
        sorted_trades = sorted(closed_trades, key=lambda t: t.get("close_time", ""))
        equity = 0.0
        curve  = []
        for t in sorted_trades:
            equity += t.get("pnl_r", 0) or 0
            curve.append({
                "time":     t.get("close_time"),
                "equity_r": round(equity, 3),
            })
        return curve

    def _profit_factor(self, closed_trades: list[dict]) -> float:
        r_vals = [t.get("pnl_r", 0) for t in closed_trades if t.get("pnl_r") is not None]
        return self._profit_factor_from_r(r_vals)

    @staticmethod
    def _profit_factor_from_r(r_vals: list[float]) -> float:
        gains  = sum(r for r in r_vals if r > 0)
        losses = sum(abs(r) for r in r_vals if r < 0)
        if losses == 0:
            return round(float("inf") if gains > 0 else 1.0, 3)
        return round(gains / losses, 3)

    @staticmethod
    def _sharpe(r_vals: list[float]) -> float:
        if len(r_vals) < 2:
            return 0.0
        arr = np.array(r_vals, dtype=float)
        std = np.std(arr, ddof=1)
        return round(float(np.mean(arr) / std) if std > 0 else 0.0, 3)

    @staticmethod
    def _vol_note(atr_data: dict) -> str:
        if not atr_data:
            return "Insufficient ATR data"
        key_100 = atr_data.get("100pct")
        if key_100:
            rev = key_100.get("reversal_rate", 50)
            return f"After full ATR used, reversal rate = {rev:.1f}%"
        return "ATR exhaustion data available"

    # ── Strategy Weights ──────────────────────────────────────

    def compute_strategy_weights(self, executor,
                                  lookback_days: int = 30,
                                  min_trades: int = 10) -> dict[str, float]:
        """
        Compute a weight (0.5–2.0) for each strategy based on rolling win rate.
        Strategies performing above expectation get up-weighted; below get down-weighted.

        Weights are used by SignalGenerator to scale win_rate contributions.
        A weight of 1.0 is neutral (no adjustment). Range: [0.5, 2.0].

        Returns: {strategy_factor_keyword: weight_multiplier}
        """
        history = executor.get_trade_history(500)
        closed  = [t for t in history
                   if t.get("status") == "closed" and t.get("close_time")]

        cutoff = (datetime.now(UTC) - timedelta(days=lookback_days)).isoformat()
        recent = [t for t in closed if t.get("close_time", "") >= cutoff]

        if len(recent) < min_trades:
            return {}   # Not enough data — no weight adjustments

        # Group by the first confluence factor (acts as strategy identifier)
        by_factor: dict[str, list] = {}
        for trade in recent:
            factors = trade.get("confluence_factors", [])
            if not factors:
                continue
            # Extract keyword from first factor string
            key = factors[0].split(":")[0].strip() if factors else "unknown"
            pnl_r = trade.get("pnl_r")
            if pnl_r is not None:
                by_factor.setdefault(key, []).append(pnl_r)

        weights = {}
        for factor_key, r_vals in by_factor.items():
            if len(r_vals) < 5:
                continue
            wins  = sum(1 for r in r_vals if r > 0)
            n     = len(r_vals)
            live_wr = wins / n * 100
            # Compare to the neutral 50% baseline
            # +10% above neutral → weight 1.2; -10% → weight 0.8
            delta  = (live_wr - 50) / 50   # -1 to +1 range
            weight = 1.0 + delta * 0.5     # range: 0.5 to 1.5
            weight = round(max(0.5, min(2.0, weight)), 3)
            weights[factor_key] = weight
            logger.info(
                f"Strategy weight [{factor_key}]: {weight:.2f} "
                f"(live WR {live_wr:.1f}% over {n} trades)"
            )

        return weights

    def save_strategy_weights(self, weights: dict[str, float]):
        """Persist strategy weights to JSON for use across sessions."""
        self.save_report({"weights": weights,
                          "computed_at": datetime.now(UTC).isoformat()},
                         "strategy_weights.json")

    def load_strategy_weights(self) -> dict[str, float]:
        """Load persisted strategy weights. Returns empty dict if not found."""
        path = self.output_dir / "strategy_weights.json"
        if not path.exists():
            return {}
        try:
            with open(path) as f:
                data = json.load(f)
            return data.get("weights", {})
        except Exception:
            return {}

    @staticmethod
    def _clean(obj):
        if isinstance(obj, dict):
            return {str(k): Reporter._clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [Reporter._clean(v) for v in obj]
        if isinstance(obj, float):
            if obj != obj or abs(obj) == float("inf"):
                return None
            return obj
        if hasattr(obj, "item"):   # numpy scalar
            return obj.item()
        return obj
