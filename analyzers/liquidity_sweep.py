"""
Liquidity Sweep Analyzer
========================
Measures the historical win rate of price-action confluence setups where
price raids a well-known level (liquidity pool) and then reverses:

  1. Asian Session High/Low Sweep  — most requested, classic ICT setup
  2. Previous Day High/Low Sweep   — PDH/PDL stop-hunt and reversal
  3. London Open Reversal          — London reverses Asian session direction
  4. Fair Value Gap (FVG)          — 3-candle imbalance fill rate
  5. Swing Liquidity Sweep         — equal highs / equal lows stop hunt

Each method returns a dict of stats that the signal detectors read at runtime.
Results are stored under analysis["liquidity_sweep"] in the analysis cache.
"""
import logging
import numpy as np
import pandas as pd
from datetime import timezone

from stats_utils import binomial_test

logger = logging.getLogger(__name__)
UTC = timezone.utc

# ── Session boundaries (UTC hours) ────────────────────────────
_ASIAN_START  = 0
_ASIAN_END    = 8
_LONDON_START = 7
_LONDON_END   = 16
_NY_START     = 13

# Minimum fraction of Asian range that a sweep must exceed the level by
_SWEEP_BUFFER_PCT = 0.10   # 10% of Asian range

# Minimum samples before we trust a stat
_MIN_SAMPLES = 20


# ── Helper ────────────────────────────────────────────────────

def _ensure_utc(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.tz is None:
        return df.copy().tz_localize("UTC")
    return df


def _stats(outcomes: list, label: str) -> dict:
    n = len(outcomes)
    if n < _MIN_SAMPLES:
        return {"occurrences": n, "reversal_rate": 0.0, "significant": False,
                "label": label}
    wins = sum(outcomes)
    wr   = round(wins / n * 100, 1)
    pv   = binomial_test(wins, n)
    return {
        "occurrences":   n,
        "reversal_rate": wr,
        "p_value":       round(pv, 4),
        "significant":   bool(pv < 0.05 and wr > 55),
        "label":         label,
    }


def _fill_stats(outcomes: list, label: str) -> dict:
    """Same shape as _stats but uses 'fill_rate' key for FVG."""
    n = len(outcomes)
    if n < _MIN_SAMPLES:
        return {"occurrences": n, "fill_rate": 0.0, "significant": False,
                "label": label}
    wins = sum(outcomes)
    wr   = round(wins / n * 100, 1)
    pv   = binomial_test(wins, n)
    return {
        "occurrences": n,
        "fill_rate":   wr,
        "p_value":     round(pv, 4),
        "significant": bool(pv < 0.05 and wr > 55),
        "label":       label,
    }


# ── Analyzer ──────────────────────────────────────────────────

class LiquiditySweepAnalyzer:
    """
    Run all liquidity-sweep statistical analyses on H1 data.
    Call analyze_all(df_h1) during weekly re-analysis; results go into
    the analysis cache under "liquidity_sweep".
    """

    def analyze_all(self, df_h1: pd.DataFrame) -> dict:
        if df_h1 is None or len(df_h1) < 100:
            return {}
        results = {}
        for name, method in [
            ("asian_session_sweep",  self.asian_session_sweep),
            ("prev_day_hl_sweep",    self.prev_day_hl_sweep),
            ("london_open_reversal", self.london_open_reversal),
            ("fair_value_gap",       self.fair_value_gap),
            ("swing_liquidity_sweep",self.swing_liquidity_sweep),
        ]:
            try:
                results[name] = method(df_h1)
            except Exception as e:
                logger.warning(f"LiquiditySweepAnalyzer.{name} error: {e}")
                results[name] = {}
        return results

    # ── 1. Asian Session High/Low Sweep ───────────────────────

    def asian_session_sweep(self, df_h1: pd.DataFrame) -> dict:
        """
        For each trading day:
          - Build Asian session range (00:00–08:00 UTC).
          - Detect whether any post-Asian bar sweeps above Asian_High + buffer
            OR below Asian_Low − buffer.
          - Measure: after the sweep bar, does price close back on the far side
            of the swept level before end of London session?

        A high sweep that closes back below Asian_High is counted as a reversal
        (bearish signal confirmed); likewise low sweep / bullish.
        """
        df = _ensure_utc(df_h1)
        df = df.copy()
        df["_date"] = df.index.date
        df["_hour"] = df.index.hour

        asian      = df[df["_hour"] < _ASIAN_END]
        daily_asian = asian.groupby("_date").agg(
            asian_high=("High", "max"),
            asian_low=("Low",  "min"),
        )

        sweep_up_results   = []
        sweep_down_results = []

        for day, row in daily_asian.iterrows():
            a_high  = row["asian_high"]
            a_low   = row["asian_low"]
            a_range = a_high - a_low
            if a_range <= 0:
                continue

            buffer    = a_range * _SWEEP_BUFFER_PCT
            day_bars  = df[(df["_date"] == day) & (df["_hour"] >= _ASIAN_END)]
            if len(day_bars) < 2:
                continue

            # Sweep above Asian high
            swept_up = day_bars["High"] > (a_high + buffer)
            if swept_up.any():
                first_idx = swept_up.idxmax()
                # All bars from (including) the sweep bar onward this day
                remaining = day_bars.loc[first_idx:]
                reversed_back = bool((remaining["Close"] < a_high).any())
                sweep_up_results.append(reversed_back)

            # Sweep below Asian low
            swept_down = day_bars["Low"] < (a_low - buffer)
            if swept_down.any():
                first_idx = swept_down.idxmax()
                remaining = day_bars.loc[first_idx:]
                reversed_back = bool((remaining["Close"] > a_low).any())
                sweep_down_results.append(reversed_back)

        return {
            "sweep_above_asian_high": _stats(sweep_up_results,
                                             "Asian High Sweep → reversal"),
            "sweep_below_asian_low":  _stats(sweep_down_results,
                                             "Asian Low Sweep → reversal"),
        }

    # ── 2. Previous Day High/Low Sweep ────────────────────────

    def prev_day_hl_sweep(self, df_h1: pd.DataFrame) -> dict:
        """
        For each day, compare intraday high/low against the prior day's high/low.
        If today's high exceeds PDH AND price closes back below PDH intraday →
        bearish reversal. Mirror for PDL.
        """
        df = _ensure_utc(df_h1)
        df = df.copy()
        df["_date"] = df.index.date

        daily = (df.groupby("_date")
                   .agg(d_high=("High","max"), d_low=("Low","min"))
                   .reset_index()
                   .sort_values("_date"))

        if len(daily) < 10:
            return {}

        pdh_sweep_results = []
        pdl_sweep_results = []

        for i in range(1, len(daily)):
            today_row = daily.iloc[i]
            prev_row  = daily.iloc[i - 1]
            pdh = prev_row["d_high"]
            pdl = prev_row["d_low"]

            today_bars = df[df["_date"] == today_row["_date"]]
            if len(today_bars) < 2:
                continue

            # PDH sweep: today's high exceeds PDH, closes back below
            if today_row["d_high"] > pdh:
                close_below = bool((today_bars["Close"] < pdh).any())
                pdh_sweep_results.append(close_below)

            # PDL sweep: today's low undercuts PDL, closes back above
            if today_row["d_low"] < pdl:
                close_above = bool((today_bars["Close"] > pdl).any())
                pdl_sweep_results.append(close_above)

        return {
            "sweep_above_pdh": _stats(pdh_sweep_results,
                                      "PDH Sweep → reversal"),
            "sweep_below_pdl": _stats(pdl_sweep_results,
                                      "PDL Sweep → reversal"),
        }

    # ── 3. London Open Reversal ───────────────────────────────

    def london_open_reversal(self, df_h1: pd.DataFrame) -> dict:
        """
        Measures how often London (07:00–10:00 UTC) continues in the
        direction OPPOSITE to the Asian session's net move (reversal),
        and how often the subsequent 3 bars continue the London move.

        High continuation rate after a reversal → strong confluence signal.
        """
        df = _ensure_utc(df_h1)
        df = df.copy()
        df["_date"] = df.index.date
        df["_hour"] = df.index.hour

        reversal_continues     = []
        continuation_continues = []

        for day in sorted(df["_date"].unique()):
            asian_bars  = df[(df["_date"] == day) & (df["_hour"] < _ASIAN_END)]
            london_open = df[(df["_date"] == day) &
                             (df["_hour"] >= _LONDON_START) &
                             (df["_hour"] <  _LONDON_START + 3)]
            follow_bars = df[(df["_date"] == day) &
                             (df["_hour"] >= _LONDON_START + 3) &
                             (df["_hour"] <  _LONDON_START + 6)]

            if len(asian_bars) < 2 or len(london_open) < 1 or len(follow_bars) < 2:
                continue

            asian_move  = float(asian_bars["Close"].iloc[-1])  - float(asian_bars["Open"].iloc[0])
            london_move = float(london_open["Close"].iloc[-1]) - float(london_open["Open"].iloc[0])

            if abs(asian_move) < 1e-5 or abs(london_move) < 1e-5:
                continue

            is_reversal = (asian_move > 0) != (london_move > 0)

            follow_move = float(follow_bars["Close"].iloc[-1]) - float(follow_bars["Open"].iloc[0])
            london_continues = (london_move > 0) == (follow_move > 0)

            if is_reversal:
                reversal_continues.append(london_continues)
            else:
                continuation_continues.append(london_continues)

        return {
            "after_asian_reversal":      _stats(reversal_continues,
                                                "London reversal of Asian → continues"),
            "after_asian_continuation":  _stats(continuation_continues,
                                                "London continuation of Asian → continues"),
        }

    # ── 4. Fair Value Gap (FVG / Imbalance) ───────────────────

    def fair_value_gap(self, df_h1: pd.DataFrame,
                       fill_window: int = 20) -> dict:
        """
        A Fair Value Gap is a 3-candle pattern where there is a price gap
        between candle[i-1] and candle[i+1]:

          Bullish FVG: candle[i+1].Low > candle[i-1].High  (gap above — price accelerated up)
          Bearish FVG: candle[i+1].High < candle[i-1].Low  (gap below — price accelerated down)

        Measures how often price returns to fill the gap within fill_window bars.
        High fill rate → price is drawn back to the imbalance (mean-reversion edge).
        """
        highs  = df_h1["High"].values
        lows   = df_h1["Low"].values
        n      = len(df_h1)

        bull_fills = []
        bear_fills = []

        for i in range(1, n - fill_window - 1):
            # Bullish FVG: gap between candle[i-1] High and candle[i+1] Low
            gap_bottom = highs[i - 1]
            gap_top    = lows[i + 1]
            if gap_top > gap_bottom:                       # gap exists
                future_lows = lows[i + 2: i + 2 + fill_window]
                filled = bool(np.any(future_lows <= gap_top))
                bull_fills.append(filled)

            # Bearish FVG: gap between candle[i+1] High and candle[i-1] Low
            gap_top2    = lows[i - 1]
            gap_bottom2 = highs[i + 1]
            if gap_bottom2 < gap_top2:                     # gap exists
                future_highs = highs[i + 2: i + 2 + fill_window]
                filled = bool(np.any(future_highs >= gap_bottom2))
                bear_fills.append(filled)

        return {
            "bullish_fvg": _fill_stats(bull_fills, "Bullish FVG fill rate"),
            "bearish_fvg": _fill_stats(bear_fills, "Bearish FVG fill rate"),
        }

    # ── 5. Swing Liquidity Sweep (Equal Highs/Lows) ───────────

    def swing_liquidity_sweep(self, df_h1: pd.DataFrame,
                               lookback: int = 10) -> dict:
        """
        Detects when price breaks above recent swing highs or below recent
        swing lows (stop-hunt / liquidity grab) and immediately reverses.

        Two forms:
          - Intrabar reversal: the sweep bar closes back on the far side
            of the level → immediate fake-out.
          - Delayed reversal:  close is still beyond the level, but price
            crosses back within 5 bars.

        Both are counted as reversal = True.
        """
        highs  = df_h1["High"].values
        lows   = df_h1["Low"].values
        closes = df_h1["Close"].values
        n      = len(df_h1)

        sweep_high_results = []
        sweep_low_results  = []

        for i in range(lookback, n - 5):
            recent_high = np.max(highs[i - lookback: i])
            recent_low  = np.min(lows[i - lookback: i])

            # ── Sweep of swing high ──────────────────────────
            if highs[i] > recent_high:
                if closes[i] < recent_high:
                    # Intrabar reversal — classic wick above swing
                    sweep_high_results.append(True)
                else:
                    # Closed above — did it come back within 5 bars?
                    future = closes[i + 1: i + 6]
                    sweep_high_results.append(bool(np.any(future < recent_high)))

            # ── Sweep of swing low ───────────────────────────
            if lows[i] < recent_low:
                if closes[i] > recent_low:
                    sweep_low_results.append(True)
                else:
                    future = closes[i + 1: i + 6]
                    sweep_low_results.append(bool(np.any(future > recent_low)))

        return {
            "sweep_of_swing_high": _stats(sweep_high_results,
                                          "Swing High Liquidity Sweep → reversal"),
            "sweep_of_swing_low":  _stats(sweep_low_results,
                                          "Swing Low Liquidity Sweep → reversal"),
        }
