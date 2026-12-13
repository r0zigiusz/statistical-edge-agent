"""
Signal Generator
Scans all instruments every H1 candle close.
Detects active setups, scores confluence, and produces actionable signals
with exact entry/SL/TP prices and position sizing.
"""
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from stats_utils import binomial_test
from analyzers.regime import RegimeDetector
from analyzers.setup_templates import SetupTemplateScanner
from analyzers.candle_patterns import CandlePatternAnalyzer
from analyzers.price_structure import current_structure_state
from analyzers.multi_condition import MultiConditionBacktester

logger = logging.getLogger(__name__)

UTC = timezone.utc

# ── Confluence Thresholds ────────────────────────────────────
_WEAK_THRESHOLD     = 1
_MODERATE_THRESHOLD = 2
_STRONG_THRESHOLD   = 3


def _signal_strength(n_factors: int) -> str:
    if n_factors >= _STRONG_THRESHOLD:
        return "STRONG"
    if n_factors >= _MODERATE_THRESHOLD:
        return "MODERATE"
    return "WEAK"


def _rolling_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = np.maximum(
        df["High"] - df["Low"],
        np.maximum(
            abs(df["High"] - df["Close"].shift(1)),
            abs(df["Low"]  - df["Close"].shift(1)),
        )
    )
    return tr.rolling(period).mean()


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta    = close.diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta).clip(lower=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


# ── Individual Signal Detectors ───────────────────────────────

class SignalDetector:
    """
    Each method returns either None (no signal) or a dict:
        {direction: 'long'|'short', factor: str, win_rate: float, sample_size: int}
    """

    @staticmethod
    def weekly_high_low_day(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """Is today a statistically high/low probability day for weekly extreme?"""
        weekly_hl = analysis.get("time_structure", {}).get("weekly_hl", {})
        high_dist = weekly_hl.get("high_day_distribution", {})
        low_dist  = weekly_hl.get("low_day_distribution", {})
        if not high_dist:
            return None
        today = datetime.now(UTC).strftime("%A")
        total_weeks = weekly_hl.get("total_weeks", 0)

        # Check if today is a notably high/low day (>30% — well above random 20%)
        high_pct = high_dist.get(today, {}).get("pct", 0)
        low_pct  = low_dist.get(today, {}).get("pct", 0)

        if high_pct >= 30 and total_weeks >= 30:
            pvalue = binomial_test(int(high_pct / 100 * total_weeks), total_weeks)
            if pvalue < 0.10:
                return {
                    "direction":   "short",
                    "factor":      f"Weekly High Day — {today} ({high_pct:.1f}%)",
                    "win_rate":    high_pct,
                    "sample_size": total_weeks,
                    "p_value":     round(pvalue, 4),
                }
        if low_pct >= 30 and total_weeks >= 30:
            pvalue = binomial_test(int(low_pct / 100 * total_weeks), total_weeks)
            if pvalue < 0.10:
                return {
                    "direction":   "long",
                    "factor":      f"Weekly Low Day — {today} ({low_pct:.1f}%)",
                    "win_rate":    low_pct,
                    "sample_size": total_weeks,
                    "p_value":     round(pvalue, 4),
                }
        return None

    @staticmethod
    def session_continuation(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """Is the current session known to continue or correct the prior session?"""
        session_beh = analysis.get("time_structure", {}).get("session_behavior", {})
        current_hour = datetime.now(UTC).hour
        sessions = {
            "Asian":   (0, 8),
            "London":  (7, 16),
            "NewYork": (13, 22),
        }
        active_session = None
        for name, (start, end) in sessions.items():
            if start <= current_hour < end:
                active_session = name
                break
        if not active_session or active_session not in session_beh:
            return None

        data = session_beh[active_session]
        if "continuation_rate" not in data:
            return None
        cont_rate = data["continuation_rate"]
        corr_rate = data["correction_rate"]
        total     = data.get("total_days", 0)
        if total < 30:
            return None

        # Determine direction from prior session price action
        if len(df_h1) < 20:
            return None
        prior_return = (df_h1["Close"].iloc[-1] - df_h1["Open"].iloc[-20]) / df_h1["Open"].iloc[-20]

        if cont_rate >= 60:
            direction = "long" if prior_return > 0 else "short"
            return {
                "direction":   direction,
                "factor":      f"{active_session} Session Continuation ({cont_rate:.1f}%)",
                "win_rate":    cont_rate,
                "sample_size": total,
                "p_value":     binomial_test(int(cont_rate / 100 * total), total),
            }
        if corr_rate >= 60:
            direction = "short" if prior_return > 0 else "long"
            return {
                "direction":   direction,
                "factor":      f"{active_session} Session Correction ({corr_rate:.1f}%)",
                "win_rate":    corr_rate,
                "sample_size": total,
                "p_value":     binomial_test(int(corr_rate / 100 * total), total),
            }
        return None

    @staticmethod
    def rsi_extreme(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """Is RSI currently at an extreme level with historical reversal edge?"""
        rsi_data = analysis.get("mean_reversion", {}).get("rsi_extremes", {})
        if not rsi_data:
            return None
        if len(df_h1) < 20:
            return None
        rsi = _compute_rsi(df_h1["Close"]).iloc[-1]
        if pd.isna(rsi):
            return None

        # Check each level from most extreme to least
        for level in [20, 25, 30]:
            key = f"RSI_below_{level}"
            if key in rsi_data and rsi <= level:
                data = rsi_data[key]
                if data.get("reversal_rate", 0) >= 55 and data.get("occurrences", 0) >= 30:
                    return {
                        "direction":   "long",
                        "factor":      f"RSI Oversold ({rsi:.1f} ≤ {level}), reversal {data['reversal_rate']:.1f}%",
                        "win_rate":    data["reversal_rate"],
                        "sample_size": data["occurrences"],
                        "p_value":     binomial_test(int(data["reversal_rate"] / 100 * data["occurrences"]), data["occurrences"]),
                    }
        for level in [80, 75, 70]:
            key = f"RSI_above_{level}"
            if key in rsi_data and rsi >= level:
                data = rsi_data[key]
                if data.get("reversal_rate", 0) >= 55 and data.get("occurrences", 0) >= 30:
                    return {
                        "direction":   "short",
                        "factor":      f"RSI Overbought ({rsi:.1f} ≥ {level}), reversal {data['reversal_rate']:.1f}%",
                        "win_rate":    data["reversal_rate"],
                        "sample_size": data["occurrences"],
                        "p_value":     binomial_test(int(data["reversal_rate"] / 100 * data["occurrences"]), data["occurrences"]),
                    }
        return None

    @staticmethod
    def ema_bounce(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """Is price currently touching a key EMA with a history of bouncing?"""
        ema_data = analysis.get("mean_reversion", {}).get("ema_bounce", {})
        if not ema_data:
            return None
        if len(df_h1) < 210:
            return None

        last_close = df_h1["Close"].iloc[-1]
        last_3     = df_h1["Close"].iloc[-4:-1]

        for period in [50, 100, 200]:
            key  = f"EMA{period}"
            data = ema_data.get(key)
            if not data or data.get("insufficient_data"):
                continue
            if data.get("bounce_rate", 0) < 55 or data.get("total_touches", 0) < 30:
                continue

            ema_val = _ema(df_h1["Close"], period).iloc[-1]
            if pd.isna(ema_val):
                continue
            dist_pct = abs(last_close - ema_val) / ema_val * 100

            if dist_pct > 0.15:
                continue

            # Was price approaching from above or below?
            above_before = (last_3 > _ema(df_h1["Close"].iloc[-4:], period)).all()
            below_before = (last_3 < _ema(df_h1["Close"].iloc[-4:], period)).all()

            if above_before:
                direction = "long"
            elif below_before:
                direction = "short"
            else:
                continue

            trend_bias = data.get("trend_bias", 50)
            # Only take longs if price has been above EMA > 60% of time (uptrend)
            if direction == "long" and trend_bias < 55:
                continue
            if direction == "short" and trend_bias > 45:
                continue

            return {
                "direction":   direction,
                "factor":      f"EMA{period} Bounce ({data['bounce_rate']:.1f}% hit rate)",
                "win_rate":    data["bounce_rate"],
                "sample_size": data["total_touches"],
                "ema_period":  period,
                "ema_value":   round(float(ema_val), 5),
                "p_value":     binomial_test(int(data["bounce_rate"] / 100 * data["total_touches"]), data["total_touches"]),
            }
        return None

    @staticmethod
    def candle_streak_reversal(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """Is there a long bullish/bearish streak that historically reverses?"""
        streaks_data = analysis.get("time_structure", {}).get("candle_streaks", {})
        if not streaks_data:
            return None
        if len(df_h1) < 15:
            return None

        # Count current streak
        directions = np.sign(df_h1["Close"].values - df_h1["Open"].values)
        streak_len = 0
        streak_dir = directions[-1]
        if streak_dir == 0:
            return None
        for i in range(len(directions) - 1, -1, -1):
            if directions[i] == streak_dir:
                streak_len += 1
            else:
                break

        if streak_len < 5:
            return None

        direction_label = "bullish" if streak_dir > 0 else "bearish"
        dir_data        = streaks_data.get(direction_label, {})
        streak_stats    = dir_data.get(streak_len) or dir_data.get(str(streak_len))

        if not streak_stats:
            # Try the closest available length
            available = [k for k in dir_data if int(k) <= streak_len]
            if not available:
                return None
            streak_stats = dir_data[max(available, key=int)]

        rev_rate   = streak_stats.get("reversal_rate", streak_stats.get("reversal_pct", 0))
        occ        = streak_stats.get("occurrences", streak_stats.get("count", 0))

        if rev_rate < 55 or occ < 10:
            return None

        signal_dir = "short" if streak_dir > 0 else "long"
        return {
            "direction":   signal_dir,
            "factor":      f"{streak_len}-candle {direction_label} streak reversal ({rev_rate:.1f}%)",
            "win_rate":    rev_rate,
            "sample_size": occ,
            "streak_length": streak_len,
            "p_value":     binomial_test(int(rev_rate / 100 * occ), occ),
        }

    @staticmethod
    def deviation_from_ema(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """Is price extended > 2σ from EMA50, historically reverts?"""
        dev_data = analysis.get("mean_reversion", {}).get("mean_reversion_by_deviation", {})
        if not dev_data:
            return None
        if len(df_h1) < 60:
            return None

        ema50 = _ema(df_h1["Close"], 50)
        std50 = df_h1["Close"].rolling(50).std()
        z     = (df_h1["Close"] - ema50) / std50.replace(0, np.nan)
        current_z = float(z.iloc[-1]) if not pd.isna(z.iloc[-1]) else 0.0

        for threshold in [2.5, 2.0, 1.5]:
            if current_z >= threshold:
                key = f"extended_above_{threshold}sd"
                data = dev_data.get(key, {})
                if data.get("reversion_rate", 0) >= 55 and data.get("occurrences", 0) >= 15:
                    return {
                        "direction":    "short",
                        "factor":       f"Price +{current_z:.1f}σ from EMA50 (reversion {data['reversion_rate']:.1f}%)",
                        "win_rate":     data["reversion_rate"],
                        "sample_size":  data["occurrences"],
                        "z_score":      round(current_z, 2),
                        "p_value":      binomial_test(int(data["reversion_rate"] / 100 * data["occurrences"]), data["occurrences"]),
                    }
            elif current_z <= -threshold:
                key = f"extended_below_{threshold}sd"
                data = dev_data.get(key, {})
                if data.get("reversion_rate", 0) >= 55 and data.get("occurrences", 0) >= 15:
                    return {
                        "direction":    "long",
                        "factor":       f"Price {current_z:.1f}σ from EMA50 (reversion {data['reversion_rate']:.1f}%)",
                        "win_rate":     data["reversion_rate"],
                        "sample_size":  data["occurrences"],
                        "z_score":      round(current_z, 2),
                        "p_value":      binomial_test(int(data["reversion_rate"] / 100 * data["occurrences"]), data["occurrences"]),
                    }
        return None

    # ── Liquidity Sweep Detectors ─────────────────────────────

    @staticmethod
    def asian_session_sweep(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """
        Asian session high/low sweep and reversal.
        Price raids the Asian range (00:00–08:00 UTC) with a wick, then
        closes back through the swept level — a classic liquidity grab.
        """
        sweep_data = analysis.get("liquidity_sweep", {}).get("asian_session_sweep", {})
        if not sweep_data:
            return None
        if len(df_h1) < 50:
            return None

        df = df_h1.copy()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

        today = datetime.now(UTC).date()
        # Must be past Asian session close (08:00 UTC)
        if datetime.now(UTC).hour < 8:
            return None

        today_bars  = df[df.index.date == today]
        asian_bars  = today_bars[today_bars.index.hour < 8]
        if len(asian_bars) < 2:
            return None

        a_high  = float(asian_bars["High"].max())
        a_low   = float(asian_bars["Low"].min())
        a_range = a_high - a_low
        if a_range <= 0:
            return None

        buffer     = a_range * 0.10
        last_high  = float(df["High"].iloc[-1])
        last_low   = float(df["Low"].iloc[-1])
        last_close = float(df["Close"].iloc[-1])

        # Wick above Asian high, closed back below it
        if last_high > (a_high + buffer) and last_close < a_high:
            data = sweep_data.get("sweep_above_asian_high", {})
            wr   = data.get("reversal_rate", 0)
            n    = data.get("occurrences", 0)
            if wr >= 55 and n >= 20:
                return {
                    "direction":   "short",
                    "factor":      f"Asian High Sweep ({a_high:.5f}) — reversal {wr:.1f}%",
                    "win_rate":    wr,
                    "sample_size": n,
                    "p_value":     data.get("p_value", 1.0),
                    "asian_high":  round(a_high, 5),
                    "asian_low":   round(a_low,  5),
                }

        # Wick below Asian low, closed back above it
        if last_low < (a_low - buffer) and last_close > a_low:
            data = sweep_data.get("sweep_below_asian_low", {})
            wr   = data.get("reversal_rate", 0)
            n    = data.get("occurrences", 0)
            if wr >= 55 and n >= 20:
                return {
                    "direction":   "long",
                    "factor":      f"Asian Low Sweep ({a_low:.5f}) — reversal {wr:.1f}%",
                    "win_rate":    wr,
                    "sample_size": n,
                    "p_value":     data.get("p_value", 1.0),
                    "asian_high":  round(a_high, 5),
                    "asian_low":   round(a_low,  5),
                }

        return None

    @staticmethod
    def prev_day_hl_sweep(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """
        Previous Day High/Low sweep and reversal.
        Price takes out PDH or PDL (stop-hunt) then closes back through,
        trapping breakout traders.
        """
        sweep_data = analysis.get("liquidity_sweep", {}).get("prev_day_hl_sweep", {})
        if not sweep_data:
            return None
        if len(df_h1) < 30:
            return None

        df = df_h1.copy()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

        today      = datetime.now(UTC).date()
        all_dates  = sorted(set(df.index.date))
        prev_dates = [d for d in all_dates if d < today]
        if not prev_dates:
            return None

        prev_date  = prev_dates[-1]
        prev_bars  = df[df.index.date == prev_date]
        today_bars = df[df.index.date == today]
        if len(prev_bars) < 2 or len(today_bars) < 1:
            return None

        pdh = float(prev_bars["High"].max())
        pdl = float(prev_bars["Low"].min())

        last_high  = float(df["High"].iloc[-1])
        last_low   = float(df["Low"].iloc[-1])
        last_close = float(df["Close"].iloc[-1])

        # Swept PDH, closed back below
        if last_high > pdh and last_close < pdh:
            data = sweep_data.get("sweep_above_pdh", {})
            wr   = data.get("reversal_rate", 0)
            n    = data.get("occurrences", 0)
            if wr >= 55 and n >= 20:
                return {
                    "direction":      "short",
                    "factor":         f"Previous Day High Sweep ({pdh:.5f}) — reversal {wr:.1f}%",
                    "win_rate":       wr,
                    "sample_size":    n,
                    "p_value":        data.get("p_value", 1.0),
                    "prev_day_high":  round(pdh, 5),
                    "prev_day_low":   round(pdl, 5),
                }

        # Swept PDL, closed back above
        if last_low < pdl and last_close > pdl:
            data = sweep_data.get("sweep_below_pdl", {})
            wr   = data.get("reversal_rate", 0)
            n    = data.get("occurrences", 0)
            if wr >= 55 and n >= 20:
                return {
                    "direction":      "long",
                    "factor":         f"Previous Day Low Sweep ({pdl:.5f}) — reversal {wr:.1f}%",
                    "win_rate":       wr,
                    "sample_size":    n,
                    "p_value":        data.get("p_value", 1.0),
                    "prev_day_high":  round(pdh, 5),
                    "prev_day_low":   round(pdl, 5),
                }

        return None

    @staticmethod
    def london_open_reversal(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """
        London Open Reversal:
        London opens (07:00–10:00 UTC) and moves against the Asian session
        direction — historically this move often continues into NY.
        """
        lor_data = analysis.get("liquidity_sweep", {}).get("london_open_reversal", {})
        if not lor_data:
            return None
        if len(df_h1) < 20:
            return None

        current_hour = datetime.now(UTC).hour
        if not (7 <= current_hour <= 10):
            return None

        df = df_h1.copy()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

        today       = datetime.now(UTC).date()
        today_bars  = df[df.index.date == today]
        asian_bars  = today_bars[today_bars.index.hour < 8]
        london_bars = today_bars[(today_bars.index.hour >= 7) &
                                  (today_bars.index.hour <= current_hour)]

        if len(asian_bars) < 2 or len(london_bars) < 1:
            return None

        asian_move  = (float(asian_bars["Close"].iloc[-1])
                       - float(asian_bars["Open"].iloc[0]))
        london_move = (float(london_bars["Close"].iloc[-1])
                       - float(london_bars["Open"].iloc[0]))

        if abs(asian_move) < 1e-5 or abs(london_move) < 1e-5:
            return None

        is_reversal = (asian_move > 0) != (london_move > 0)
        if not is_reversal:
            return None

        data = lor_data.get("after_asian_reversal", {})
        wr   = data.get("reversal_rate", 0)
        n    = data.get("occurrences", 0)
        if wr >= 55 and n >= 20:
            direction = "short" if london_move < 0 else "long"
            return {
                "direction":   direction,
                "factor":      f"London Open Reversal of Asian Move — continues {wr:.1f}%",
                "win_rate":    wr,
                "sample_size": n,
                "p_value":     data.get("p_value", 1.0),
                "asian_move_pips":  round(asian_move * 10000, 1),
                "london_move_pips": round(london_move * 10000, 1),
            }

        return None

    @staticmethod
    def fair_value_gap(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """
        Fair Value Gap (FVG / Imbalance):
        Checks the last 5 bars for a recent 3-candle imbalance that has not
        yet been filled. Price returning to fill the gap is the expected move.
        """
        fvg_data = analysis.get("liquidity_sweep", {}).get("fair_value_gap", {})
        if not fvg_data:
            return None
        if len(df_h1) < 10:
            return None

        current_price = float(df_h1["Close"].iloc[-1])
        bull_data     = fvg_data.get("bullish_fvg", {})
        bear_data     = fvg_data.get("bearish_fvg", {})

        # Scan the last 5 bars for an unfilled FVG approaching current price
        for offset in range(2, min(6, len(df_h1) - 1)):
            c0 = df_h1.iloc[-(offset + 1)]   # bar before the impulse
            c2 = df_h1.iloc[-(offset - 1)]   # bar after the impulse

            # Bullish FVG: c2 Low > c0 High (gap above prior range)
            gap_bottom = float(c0["High"])
            gap_top    = float(c2["Low"])
            if gap_top > gap_bottom:
                # Is current price entering the gap from above (mean-reversion long)?
                if gap_bottom <= current_price <= gap_top:
                    wr = bull_data.get("fill_rate", 0)
                    n  = bull_data.get("occurrences", 0)
                    if wr >= 55 and n >= 20:
                        return {
                            "direction":   "long",
                            "factor":      f"Bullish FVG ({gap_bottom:.5f}–{gap_top:.5f}) — fills {wr:.1f}%",
                            "win_rate":    wr,
                            "sample_size": n,
                            "p_value":     bull_data.get("p_value", 1.0),
                            "fvg_top":     round(gap_top,    5),
                            "fvg_bottom":  round(gap_bottom, 5),
                        }

            # Bearish FVG: c2 High < c0 Low (gap below prior range)
            gap_top2    = float(c0["Low"])
            gap_bottom2 = float(c2["High"])
            if gap_bottom2 < gap_top2:
                if gap_bottom2 <= current_price <= gap_top2:
                    wr = bear_data.get("fill_rate", 0)
                    n  = bear_data.get("occurrences", 0)
                    if wr >= 55 and n >= 20:
                        return {
                            "direction":   "short",
                            "factor":      f"Bearish FVG ({gap_bottom2:.5f}–{gap_top2:.5f}) — fills {wr:.1f}%",
                            "win_rate":    wr,
                            "sample_size": n,
                            "p_value":     bear_data.get("p_value", 1.0),
                            "fvg_top":     round(gap_top2,    5),
                            "fvg_bottom":  round(gap_bottom2, 5),
                        }

        return None

    @staticmethod
    def swing_liquidity_sweep(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """
        Swing High/Low Liquidity Sweep (equal highs / equal lows stop hunt):
        Current bar's wick takes out the 10-bar swing high/low but closes
        back through it — stops triggered, then price reverses.
        """
        sweep_data = analysis.get("liquidity_sweep", {}).get("swing_liquidity_sweep", {})
        if not sweep_data:
            return None
        if len(df_h1) < 15:
            return None

        lookback    = 10
        window      = df_h1.iloc[-(lookback + 1): -1]
        last_bar    = df_h1.iloc[-1]
        recent_high = float(window["High"].max())
        recent_low  = float(window["Low"].min())
        last_high   = float(last_bar["High"])
        last_low    = float(last_bar["Low"])
        last_close  = float(last_bar["Close"])

        # Wick above swing high, closed back below it
        if last_high > recent_high and last_close < recent_high:
            data = sweep_data.get("sweep_of_swing_high", {})
            wr   = data.get("reversal_rate", 0)
            n    = data.get("occurrences", 0)
            if wr >= 55 and n >= 20:
                return {
                    "direction":   "short",
                    "factor":      f"Swing High Liquidity Sweep ({recent_high:.5f}) — reversal {wr:.1f}%",
                    "win_rate":    wr,
                    "sample_size": n,
                    "p_value":     data.get("p_value", 1.0),
                    "swept_level": round(recent_high, 5),
                }

        # Wick below swing low, closed back above it
        if last_low < recent_low and last_close > recent_low:
            data = sweep_data.get("sweep_of_swing_low", {})
            wr   = data.get("reversal_rate", 0)
            n    = data.get("occurrences", 0)
            if wr >= 55 and n >= 20:
                return {
                    "direction":   "long",
                    "factor":      f"Swing Low Liquidity Sweep ({recent_low:.5f}) — reversal {wr:.1f}%",
                    "win_rate":    wr,
                    "sample_size": n,
                    "p_value":     data.get("p_value", 1.0),
                    "swept_level": round(recent_low, 5),
                }

        return None

    @staticmethod
    def atr_exhaustion(df_h1: pd.DataFrame, analysis: dict) -> dict | None:
        """Has today used a high % of ATR, historically tends to reverse?"""
        exh_data = analysis.get("volatility", {}).get("atr_exhaustion", {})
        if not exh_data:
            return None
        if len(df_h1) < 30:
            return None

        df = df_h1.copy()
        df["date"] = df.index.date
        df["ATR"]  = _rolling_atr(df)
        today = datetime.now(UTC).date()
        today_bars = df[df["date"] == today]
        if len(today_bars) < 2:
            return None

        atr_val = float(df["ATR"].iloc[-1])
        if atr_val <= 0:
            return None

        today_high = today_bars["High"].max()
        today_low  = today_bars["Low"].min()
        range_used = today_high - today_low
        pct_atr    = range_used / atr_val

        # Find matching threshold
        for threshold in [1.2, 1.0, 0.85]:
            key  = f"{int(threshold * 100)}pct"
            data = exh_data.get(key)
            if data and data.get("reversal_rate", 0) >= 55 and data.get("sample_size", 0) >= 30:
                if pct_atr >= threshold:
                    # Determine direction
                    day_open = today_bars["Open"].iloc[0]
                    direction = "short" if today_bars["Close"].iloc[-1] > day_open else "long"
                    return {
                        "direction":    direction,
                        "factor":       f"ATR Exhaustion ({pct_atr:.0%} of ATR used, reversal {data['reversal_rate']:.1f}%)",
                        "win_rate":     data["reversal_rate"],
                        "sample_size":  data["sample_size"],
                        "pct_atr_used": round(pct_atr, 2),
                        "p_value":      binomial_test(
                            int(data["reversal_rate"] / 100 * data["sample_size"]),
                            data["sample_size"]
                        ),
                    }
        return None


# ── Main Signal Generator ─────────────────────────────────────

class SignalGenerator:
    """
    Scans instruments, scores confluence, and emits structured signals.
    Integrates regime detection to suppress strategies that conflict
    with the current market condition.
    """

    # Maps each detector to the strategy type used for regime compatibility checks
    DETECTORS = [
        # ── Existing statistical detectors ────────────────────
        (SignalDetector.weekly_high_low_day,    "weekly_high_low_day"),
        (SignalDetector.session_continuation,   "session_continuation"),
        (SignalDetector.rsi_extreme,            "rsi_extreme"),
        (SignalDetector.ema_bounce,             "ema_bounce"),
        (SignalDetector.candle_streak_reversal, "candle_streak_reversal"),
        (SignalDetector.deviation_from_ema,     "deviation_from_ema"),
        (SignalDetector.atr_exhaustion,         "atr_exhaustion"),
        # ── Price-action / liquidity sweep detectors ──────────
        (SignalDetector.asian_session_sweep,    "mean_reversion"),
        (SignalDetector.prev_day_hl_sweep,      "mean_reversion"),
        (SignalDetector.london_open_reversal,   "session_continuation"),
        (SignalDetector.fair_value_gap,         "mean_reversion"),
        (SignalDetector.swing_liquidity_sweep,  "mean_reversion"),
    ]

    def __init__(self, config: dict = None):
        cfg = config or {}
        self.min_confluence    = cfg.get("min_confluence", 2)
        self.account_balance   = cfg.get("account_balance", 10000.0)
        self.risk_pct          = cfg.get("risk_per_trade_pct", 1.0)
        self.sl_atr_mult       = cfg.get("default_sl_atr_mult", 1.5)
        self.tp_atr_mult       = cfg.get("default_tp_atr_mult", 3.0)
        self.min_rr            = cfg.get("min_rr_ratio", 1.0)
        self.min_win_rate      = cfg.get("min_win_rate", 70.0)
        self.min_sample_size   = cfg.get("min_sample_size", 20)
        self.win_rate_source   = cfg.get("win_rate_source", "averaged")
        self.use_regime_filter = cfg.get("use_regime_filter", True)
        self._regime_detector  = RegimeDetector()
        self._template_scanner = SetupTemplateScanner()
        self._candle_analyzer  = CandlePatternAnalyzer()
        self._mc_backtester    = MultiConditionBacktester()
        # Performance-based strategy weights: factor_keyword → weight multiplier
        # Updated weekly; 1.0 = neutral (no adjustment)
        self.strategy_weights: dict[str, float] = {}

    def scan_instrument(self, symbol: str, df_h1: pd.DataFrame,
                        analysis: dict,
                        symbol_info: dict | None = None) -> dict | None:
        """
        Run all detectors on a single instrument.
        Returns a signal dict or None if no qualifying setup.
        Detectors that conflict with the current regime are suppressed.
        """
        if df_h1 is None or len(df_h1) < 50:
            return None

        # Detect current market regime
        regime = self._regime_detector.detect(df_h1)

        # Gather factors per direction
        long_factors  = []
        short_factors = []

        for detector, strategy_type in self.DETECTORS:
            # Skip detectors incompatible with current regime
            if self.use_regime_filter and not self._regime_detector.is_compatible(regime, strategy_type):
                logger.debug(f"{symbol}: {strategy_type} suppressed by regime ({regime.get('regime')})")
                continue
            try:
                result = detector(df_h1, analysis)
                if result is None:
                    continue
                if result["direction"] == "long":
                    long_factors.append(result)
                elif result["direction"] == "short":
                    short_factors.append(result)
            except Exception as e:
                logger.debug(f"{symbol}: detector {detector.__name__} error: {e}")

        # ── Named setup templates (each match = 2 virtual factors) ──
        try:
            template_matches = self._template_scanner.scan(df_h1, regime)
            for tm in template_matches:
                # Expand weight: a template match counts as `weight` factors
                for _ in range(tm.get("weight", 2)):
                    factor_entry = {
                        "direction":   tm["direction"],
                        "factor":      tm["factor"],
                        "win_rate":    tm.get("win_rate", 55),
                        "sample_size": 0,
                        "p_value":     0.05,
                    }
                    if tm["direction"] == "long":
                        long_factors.append(factor_entry)
                    else:
                        short_factors.append(factor_entry)
        except Exception as e:
            logger.debug(f"{symbol}: template scan error: {e}")

        # ── Candle pattern signals ────────────────────────────────
        candle_stats = analysis.get("candle_patterns", {})
        if candle_stats:
            try:
                candle_signals = self._candle_analyzer.scan_current(df_h1, candle_stats)
                for cs in candle_signals:
                    if cs["direction"] == "long":
                        long_factors.append(cs)
                    else:
                        short_factors.append(cs)
            except Exception as e:
                logger.debug(f"{symbol}: candle scan error: {e}")

        # ── Price structure BOS signal ────────────────────────────
        price_struct = analysis.get("price_structure", {})
        bos_state    = price_struct.get("current_state", {})
        recent_bos   = bos_state.get("recent_bos")
        if recent_bos == "BULLISH_BOS":
            bos_data = price_struct.get("break_of_structure", {}).get("bullish_bos", {})
            wr       = bos_data.get("continuation_rate", 0)
            if wr >= 55 and bos_data.get("significant", False):
                long_factors.append({
                    "direction":   "long",
                    "factor":      f"Bullish Break of Structure (continuation {wr:.1f}%)",
                    "win_rate":    wr,
                    "sample_size": bos_data.get("occurrences", 0),
                    "p_value":     bos_data.get("p_value", 0.05),
                })
        elif recent_bos == "BEARISH_BOS":
            bos_data = price_struct.get("break_of_structure", {}).get("bearish_bos", {})
            wr       = bos_data.get("continuation_rate", 0)
            if wr >= 55 and bos_data.get("significant", False):
                short_factors.append({
                    "direction":   "short",
                    "factor":      f"Bearish Break of Structure (continuation {wr:.1f}%)",
                    "win_rate":    wr,
                    "sample_size": bos_data.get("occurrences", 0),
                    "p_value":     bos_data.get("p_value", 0.05),
                })

        # Pick direction with more confluence
        if len(long_factors) >= len(short_factors) and len(long_factors) >= self.min_confluence:
            factors    = long_factors
            direction  = "long"
        elif len(short_factors) > len(long_factors) and len(short_factors) >= self.min_confluence:
            factors    = short_factors
            direction  = "short"
        else:
            return None

        signal = self._build_signal(symbol, direction, factors, df_h1, symbol_info, regime, analysis)
        if signal is None:
            return None

        # ── Quality gate: enforce historical win rate threshold ────────
        wr          = signal["historical_win_rate"]
        wr_source   = signal.get("win_rate_source", "averaged_individual")
        wr_sample   = signal.get("win_rate_sample") or 0

        # If configured to require measured joint rates, skip averaged ones
        if self.win_rate_source == "measured" and wr_source == "averaged_individual":
            logger.debug(
                f"{symbol}: signal rejected — no measured joint win rate available "
                f"(averaged={wr:.1f}%). Set win_rate_source='averaged' to allow."
            )
            return None

        # Enforce the minimum win rate threshold
        if wr < self.min_win_rate:
            logger.debug(
                f"{symbol}: signal rejected — win rate {wr:.1f}% < minimum {self.min_win_rate:.1f}% "
                f"(source: {wr_source})"
            )
            return None

        # If we have a measured sample, enforce minimum sample size
        if wr_source != "averaged_individual" and wr_sample > 0 and wr_sample < self.min_sample_size:
            logger.debug(
                f"{symbol}: signal rejected — measured sample size {wr_sample} < {self.min_sample_size}"
            )
            return None

        # Attach price structure context
        if bos_state:
            signal["price_structure"] = bos_state.get("structure")
            signal["recent_bos"]      = recent_bos
        return signal

    def _build_signal(self, symbol: str, direction: str, factors: list[dict],
                      df_h1: pd.DataFrame, symbol_info: dict | None,
                      regime: dict | None = None,
                      analysis: dict | None = None) -> dict | None:
        """Construct the full signal dict with entry/SL/TP prices.
        SL and TP are widened/narrowed based on the current volatility regime."""
        atr_series  = _rolling_atr(df_h1)
        current_atr = float(atr_series.iloc[-1])
        if current_atr <= 0 or pd.isna(current_atr):
            return None

        # Apply regime-based SL/TP adjustments
        sl_adj = regime.get("sl_multiplier_adjust", 1.0) if regime else 1.0
        tp_adj = regime.get("tp_multiplier_adjust", 1.0) if regime else 1.0
        sl_mult = self.sl_atr_mult * sl_adj
        tp_mult = self.tp_atr_mult * tp_adj

        entry_price = float(df_h1["Close"].iloc[-1])

        if direction == "long":
            sl_price = entry_price - sl_mult * current_atr
            tp_price = entry_price + tp_mult * current_atr
        else:
            sl_price = entry_price + sl_mult * current_atr
            tp_price = entry_price - tp_mult * current_atr

        rr = tp_mult / sl_mult
        if rr < self.min_rr:
            return None

        # Pips
        if symbol_info:
            point   = symbol_info.get("point", 0.00001)
            pip_size = point * 10
        else:
            pip_size = 0.0001  # default
        sl_pips = round(sl_mult * current_atr / pip_size, 1)
        tp_pips = round(tp_mult * current_atr / pip_size, 1)

        # Lot size
        pip_value = symbol_info.get("trade_tick_value", 10.0) if symbol_info else 10.0
        risk_usd  = self.account_balance * (self.risk_pct / 100.0)
        lot_size  = round(risk_usd / (sl_pips * pip_value), 2) if sl_pips > 0 else 0.01
        if symbol_info:
            lot_size = max(symbol_info.get("volume_min", 0.01), lot_size)
            lot_size = min(symbol_info.get("volume_max", 100.0), lot_size)
            step     = symbol_info.get("volume_step", 0.01)
            lot_size = round(round(lot_size / step) * step, 2)

        # ── Joint win rate: measured, not averaged ───────────────────
        # Try to find the actual historically measured win rate for the
        # specific combination of conditions active right now.
        joint_stat = None
        mc_combos  = (analysis or {}).get("multi_condition_combinations", {}).get("all_combinations", {})
        if mc_combos and len(factors) >= 1:
            active_conds = self._mc_backtester.current_bar_conditions(df_h1)
            joint_stat   = self._mc_backtester.lookup_joint_win_rate(
                active_conds, direction, mc_combos
            )

        if joint_stat is not None:
            # Use the real measured joint win rate
            avg_wr          = joint_stat["win_rate"]
            joint_wr_source = joint_stat["combination"]
            joint_sample    = joint_stat["sample_size"]
            joint_pvalue    = joint_stat["p_value"]
        else:
            # Fall back to weighted average of individual win rates
            joint_wr_source = "averaged_individual"
            joint_sample    = None
            joint_pvalue    = None
            weighted_win_rates = []
            for f in factors:
                wr = f.get("win_rate", 50)
                factor_str = f.get("factor", "")
                weight = 1.0
                for key, w in self.strategy_weights.items():
                    if key.lower() in factor_str.lower():
                        weight = w
                        break
                weighted_win_rates.append(wr * weight)
            avg_wr = np.mean(weighted_win_rates) if weighted_win_rates else 50.0

        digits = symbol_info.get("digits", 5) if symbol_info else 5
        return {
            "timestamp":       datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "symbol":          symbol,
            "direction":       direction.upper(),
            "signal_strength": _signal_strength(len(factors)),
            "confluence_score": f"{len(factors)}",
            "confluence_factors": [f["factor"] for f in factors],
            "entry_type":      "MARKET",
            "entry_price":     round(entry_price, digits),
            "sl_price":        round(sl_price,    digits),
            "tp_price":        round(tp_price,    digits),
            "sl_pips":         sl_pips,
            "tp_pips":         tp_pips,
            "sl_atr_mult":     round(sl_mult, 3),
            "tp_atr_mult":     round(tp_mult, 3),
            "risk_reward":     round(rr, 2),
            "atr_value":       round(current_atr, 5),
            "historical_win_rate": round(float(avg_wr), 1),
            "lot_size":        lot_size,
            "risk_usd":        round(risk_usd, 2),
            "account_balance": self.account_balance,
            # Regime context
            "regime":          regime.get("regime") if regime else None,
            "vol_regime":      regime.get("vol_regime") if regime else None,
            "adx":             regime.get("adx") if regime else None,
            # Win rate provenance: shows whether this is a real measured joint rate
            "win_rate_source":    joint_wr_source,
            "win_rate_sample":    joint_sample,
            "win_rate_p_value":   joint_pvalue,
            # Raw factor details for logging
            "_factors":        factors,
            "_regime":         regime,
        }

    def run_scan(self, instruments: list[str], data_dict: dict[str, pd.DataFrame],
                 analysis_dict: dict[str, dict],
                 symbol_info_dict: dict[str, dict | None] | None = None,
                 require_m15_confirmation: bool = False) -> list[dict]:
        """
        Scan all instruments. Returns a list of signals (may be empty).

        If require_m15_confirmation=True, signals are returned with
        status="pending_m15" instead of being immediately actionable.
        The caller should pass them through check_m15_confirmation()
        before execution.
        """
        signals = []
        if symbol_info_dict is None:
            symbol_info_dict = {}

        for symbol in instruments:
            df_h1    = data_dict.get(symbol)
            analysis = analysis_dict.get(symbol, {})
            sym_info = symbol_info_dict.get(symbol)
            logger.info(f"Scanning {symbol}...")
            try:
                sig = self.scan_instrument(symbol, df_h1, analysis, sym_info)
                if sig:
                    if require_m15_confirmation:
                        sig["status"]         = "pending_m15"
                        sig["pending_since"]  = sig["timestamp"]
                        sig["m15_confirmed"]  = False
                        logger.info(
                            f"PENDING (awaiting M15): {symbol} {sig['direction']} | "
                            f"Confluence: {sig['confluence_score']} | "
                            f"Regime: {sig.get('regime')} Vol: {sig.get('vol_regime')}"
                        )
                    else:
                        sig["status"] = "confirmed"
                        logger.info(
                            f"SIGNAL: {symbol} {sig['direction']} | "
                            f"Strength: {sig['signal_strength']} ({sig['confluence_score']}) | "
                            f"Entry: {sig['entry_price']} SL: {sig['sl_price']} TP: {sig['tp_price']} | "
                            f"R:R={sig['risk_reward']} WR={sig['historical_win_rate']}% | "
                            f"Regime: {sig.get('regime')} Vol: {sig.get('vol_regime')}"
                        )
                    signals.append(sig)
                else:
                    logger.debug(f"{symbol}: no active setup")
            except Exception as e:
                logger.error(f"{symbol}: scan error: {e}")

        logger.info(f"Scan complete: {len(signals)} signal(s) from {len(instruments)} instruments")
        return signals


# ── M15 Confirmation Layer ─────────────────────────────────────

class M15Confirmer:
    """
    Checks whether M15 price action confirms a pending H1 signal.

    Confirmation criteria for LONG:
      - M15 RSI is rising from below 50 (momentum turning)
      - OR last M15 bar is bullish with close > prior M15 high (mini breakout)
      - OR M15 makes a higher low relative to 5 bars ago

    Confirmation criteria for SHORT: mirror of the above.

    A pending signal expires after `expire_bars` M15 candles (default 16 = 4 hrs).
    """

    def __init__(self, expire_bars: int = 16):
        self.expire_bars = expire_bars

    def check(self, pending_signal: dict, df_m15: pd.DataFrame) -> dict:
        """
        Evaluate whether the pending signal should be confirmed or discarded.

        Returns updated signal dict with:
          status: "confirmed" | "pending_m15" | "expired"
          m15_confirmed: bool
          m15_confirmation_reason: str (if confirmed)
        """
        if df_m15 is None or len(df_m15) < 10:
            return {**pending_signal, "status": "pending_m15"}

        direction = pending_signal.get("direction", "").upper()
        n         = len(df_m15)

        # Check expiry: if the last bar's time is more than expire_bars M15 candles
        # after pending_since, discard
        pending_since = pending_signal.get("pending_since", "")
        if pending_since and hasattr(df_m15.index, "to_pydatetime"):
            try:
                from datetime import datetime, timezone
                pending_dt = datetime.fromisoformat(pending_since.replace("Z", "+00:00"))
                last_m15   = pd.Timestamp(df_m15.index[-1])
                if last_m15.tzinfo is None:
                    last_m15 = last_m15.tz_localize("UTC")
                elapsed_bars = int((last_m15 - pending_dt).total_seconds() / 900)
                if elapsed_bars > self.expire_bars:
                    logger.info(
                        f"M15 confirmation EXPIRED for {pending_signal.get('symbol')} "
                        f"({elapsed_bars} M15 bars elapsed)"
                    )
                    return {**pending_signal, "status": "expired", "m15_confirmed": False}
            except Exception:
                pass

        close  = df_m15["Close"]
        high   = df_m15["High"]
        low    = df_m15["Low"]

        # Compute M15 RSI
        delta    = close.diff()
        gain     = delta.clip(lower=0).rolling(14).mean()
        loss     = (-delta).clip(lower=0).rolling(14).mean()
        rs       = gain / loss.replace(0, np.nan)
        rsi_m15  = (100 - 100 / (1 + rs))
        rsi_now  = float(rsi_m15.iloc[-1]) if not pd.isna(rsi_m15.iloc[-1]) else 50.0
        rsi_prev = float(rsi_m15.iloc[-3]) if n >= 3 and not pd.isna(rsi_m15.iloc[-3]) else rsi_now

        reason = None
        confirmed = False

        if direction == "LONG":
            # 1. RSI turning up from below 50
            if rsi_now > rsi_prev and rsi_now < 55:
                reason    = f"M15 RSI rising toward 50 ({rsi_prev:.1f} → {rsi_now:.1f})"
                confirmed = True
            # 2. Bullish M15 close above prior M15 high
            elif (close.iloc[-1] > close.iloc[-2] and
                  close.iloc[-1] > high.iloc[-3] if n >= 3 else False):
                reason    = "M15 bullish close above prior high"
                confirmed = True
            # 3. Higher low on M15
            elif n >= 6 and float(low.iloc[-1]) > float(low.iloc[-4]):
                reason    = "M15 higher low formed"
                confirmed = True

        elif direction == "SHORT":
            # 1. RSI turning down from above 50
            if rsi_now < rsi_prev and rsi_now > 45:
                reason    = f"M15 RSI falling from 50 ({rsi_prev:.1f} → {rsi_now:.1f})"
                confirmed = True
            # 2. Bearish M15 close below prior M15 low
            elif (close.iloc[-1] < close.iloc[-2] and
                  close.iloc[-1] < low.iloc[-3] if n >= 3 else False):
                reason    = "M15 bearish close below prior low"
                confirmed = True
            # 3. Lower high on M15
            elif n >= 6 and float(high.iloc[-1]) < float(high.iloc[-4]):
                reason    = "M15 lower high formed"
                confirmed = True

        if confirmed:
            logger.info(
                f"M15 CONFIRMED: {pending_signal.get('symbol')} {direction} — {reason}"
            )
            # Refine entry to current M15 close
            updated_entry = round(float(close.iloc[-1]),
                                  pending_signal.get("_digits", 5))
            return {
                **pending_signal,
                "status":                    "confirmed",
                "m15_confirmed":             True,
                "m15_confirmation_reason":   reason,
                "entry_price":               updated_entry,
            }

        return {**pending_signal, "status": "pending_m15", "m15_confirmed": False}
