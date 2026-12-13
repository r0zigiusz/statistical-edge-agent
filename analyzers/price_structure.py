"""
Price Structure Analyzer
Detects market structure events and measures their historical significance:

  - Break of Structure (BOS): measures win rate after a swing high/low is broken
  - Higher High / Higher Low (HH/HL) and Lower Low / Lower High (LL/LH) sequences
  - Consolidation detection and breakout/failed-breakout statistics
  - Failed Break of Structure: when price takes out a swing level but immediately reverses
"""
import numpy as np
import pandas as pd
import logging

from stats_utils import binomial_test, is_significant, walk_forward_split

logger = logging.getLogger(__name__)


def _rolling_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = np.maximum(
        df["High"] - df["Low"],
        np.maximum(
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"]  - df["Close"].shift(1)).abs(),
        )
    )
    return pd.Series(tr, index=df.index, dtype=float).rolling(period).mean()


# ── Swing Point Detection ─────────────────────────────────────

def find_swing_highs(df: pd.DataFrame, lookback: int = 5) -> pd.Series:
    """
    Returns a boolean Series that is True at confirmed swing high bars.
    A swing high: the bar's high is the highest in [i-lookback … i+lookback].
    """
    highs = df["High"]
    result = pd.Series(False, index=df.index)
    for i in range(lookback, len(df) - lookback):
        window = highs.iloc[i - lookback: i + lookback + 1]
        if highs.iloc[i] == window.max():
            result.iloc[i] = True
    return result


def find_swing_lows(df: pd.DataFrame, lookback: int = 5) -> pd.Series:
    """
    Returns a boolean Series that is True at confirmed swing low bars.
    """
    lows = df["Low"]
    result = pd.Series(False, index=df.index)
    for i in range(lookback, len(df) - lookback):
        window = lows.iloc[i - lookback: i + lookback + 1]
        if lows.iloc[i] == window.min():
            result.iloc[i] = True
    return result


def _extract_swing_prices(df: pd.DataFrame, lookback: int = 5) -> tuple[list, list]:
    """
    Returns (swing_highs, swing_lows) as lists of (index_position, price).
    """
    sh = find_swing_highs(df, lookback)
    sl = find_swing_lows(df, lookback)
    swing_highs = [(i, float(df["High"].iloc[i])) for i in range(len(df)) if sh.iloc[i]]
    swing_lows  = [(i, float(df["Low"].iloc[i]))  for i in range(len(df)) if sl.iloc[i]]
    return swing_highs, swing_lows


# ── Break of Structure ────────────────────────────────────────

def analyze_break_of_structure(df: pd.DataFrame,
                                swing_lookback: int = 5,
                                forward_bars: int = 20,
                                min_occurrences: int = 30) -> dict:
    """
    For each BOS event (close above last swing high = bullish BOS,
    close below last swing low = bearish BOS), measure:
    - How often did price continue in the BOS direction for ≥ 1× ATR
    - How often did price reverse (failed BOS)
    - Walk-forward split validation
    """
    if df is None or len(df) < 100:
        return {"insufficient_data": True}

    atr_ser = _rolling_atr(df)
    swing_highs, swing_lows = _extract_swing_prices(df, swing_lookback)

    bullish_bos_results = []
    bearish_bos_results = []

    # Track the last known swing high / low for BOS detection
    last_sh_idx, last_sh_price = None, None
    last_sl_idx, last_sl_price = None, None

    sh_queue = list(swing_highs)
    sl_queue = list(swing_lows)
    sh_ptr   = 0
    sl_ptr   = 0

    for i in range(swing_lookback + 1, len(df) - forward_bars):
        # Update last known swing levels
        while sh_ptr < len(sh_queue) and sh_queue[sh_ptr][0] < i:
            last_sh_idx, last_sh_price = sh_queue[sh_ptr]
            sh_ptr += 1
        while sl_ptr < len(sl_queue) and sl_queue[sl_ptr][0] < i:
            last_sl_idx, last_sl_price = sl_queue[sl_ptr]
            sl_ptr += 1

        close_i = float(df["Close"].iloc[i])
        close_prev = float(df["Close"].iloc[i - 1])
        atr_i   = float(atr_ser.iloc[i])
        if pd.isna(atr_i) or atr_i <= 0:
            continue

        # Bullish BOS: close breaks above last swing high
        if (last_sh_price is not None and
                close_i > last_sh_price and close_prev <= last_sh_price):
            # Measure forward outcome
            entry   = close_i
            success = False
            for j in range(i + 1, i + forward_bars + 1):
                if df["High"].iloc[j] >= entry + atr_i:
                    success = True
                    break
                if df["Low"].iloc[j] <= entry - atr_i:
                    break
            bullish_bos_results.append(1 if success else 0)

        # Bearish BOS: close breaks below last swing low
        if (last_sl_price is not None and
                close_i < last_sl_price and close_prev >= last_sl_price):
            entry   = close_i
            success = False
            for j in range(i + 1, i + forward_bars + 1):
                if df["Low"].iloc[j] <= entry - atr_i:
                    success = True
                    break
                if df["High"].iloc[j] >= entry + atr_i:
                    break
            bearish_bos_results.append(1 if success else 0)

    def _summary(results: list, label: str) -> dict:
        if len(results) < min_occurrences:
            return {"occurrences": len(results), "insufficient_data": True}
        n    = len(results)
        wins = sum(results)
        wr   = wins / n * 100
        pval = binomial_test(wins, n)
        # Walk-forward split
        split = int(n * 0.7)
        is_wr  = sum(results[:split]) / max(split, 1) * 100
        oos_wr = sum(results[split:]) / max(n - split, 1) * 100
        return {
            "label":           label,
            "occurrences":     n,
            "continuation_rate": round(wr, 2),
            "p_value":         round(pval, 4),
            "significant":     pval < 0.05 and wr > 50,
            "is_win_rate":     round(is_wr, 2),
            "oos_win_rate":    round(oos_wr, 2),
        }

    return {
        "bullish_bos": _summary(bullish_bos_results, "Bullish BOS"),
        "bearish_bos": _summary(bearish_bos_results, "Bearish BOS"),
        "swing_lookback": swing_lookback,
        "forward_bars": forward_bars,
    }


# ── HH/HL and LL/LH Sequence Analysis ────────────────────────

def analyze_hh_hl_sequences(df: pd.DataFrame,
                              swing_lookback: int = 5,
                              min_swing_sequence: int = 2,
                              forward_bars: int = 15) -> dict:
    """
    Detects sequences of Higher Highs with Higher Lows (uptrend structure)
    and Lower Lows with Lower Highs (downtrend structure).

    Measures:
    - How often a confirmed 2nd HH/HL triggers a continuation trade that
      reaches 1× ATR in the trend direction before reversing
    - How often a broken HH sequence becomes a fake out (reversal signal)
    """
    if df is None or len(df) < 80:
        return {"insufficient_data": True}

    swing_highs, swing_lows = _extract_swing_prices(df, swing_lookback)
    atr_ser = _rolling_atr(df)

    continuation_results = []
    reversal_results     = []

    # Need at least 2 swing highs and 2 swing lows to detect structure
    if len(swing_highs) < 3 or len(swing_lows) < 3:
        return {"insufficient_data": True, "reason": "not enough swings"}

    # Pair swing highs/lows chronologically
    all_swings = sorted([(idx, "SH", price) for idx, price in swing_highs] +
                        [(idx, "SL", price) for idx, price in swing_lows],
                        key=lambda x: x[0])

    for k in range(4, len(all_swings) - 1):
        # Look for a confirmed HH/HL sequence ending at all_swings[k]
        recent = all_swings[k - 4: k + 1]
        sh_prices = [p for _, t, p in recent if t == "SH"]
        sl_prices = [p for _, t, p in recent if t == "SL"]

        if len(sh_prices) < 2 or len(sl_prices) < 2:
            continue

        current_idx = all_swings[k][0]
        if current_idx + forward_bars >= len(df):
            continue

        atr_i = float(atr_ser.iloc[current_idx])
        if pd.isna(atr_i) or atr_i <= 0:
            continue

        entry = float(df["Close"].iloc[current_idx])

        # HH/HL structure — continuation long
        if sh_prices[-1] > sh_prices[-2] and sl_prices[-1] > sl_prices[-2]:
            success = False
            for j in range(current_idx + 1, current_idx + forward_bars + 1):
                if df["High"].iloc[j] >= entry + atr_i:
                    success = True
                    break
                if df["Low"].iloc[j] <= entry - atr_i:
                    break
            continuation_results.append((1 if success else 0, "bull"))

        # LL/LH structure — continuation short
        elif sh_prices[-1] < sh_prices[-2] and sl_prices[-1] < sl_prices[-2]:
            success = False
            for j in range(current_idx + 1, current_idx + forward_bars + 1):
                if df["Low"].iloc[j] <= entry - atr_i:
                    success = True
                    break
                if df["High"].iloc[j] >= entry + atr_i:
                    break
            continuation_results.append((1 if success else 0, "bear"))

    bull_cont = [r for r, d in continuation_results if d == "bull"]
    bear_cont = [r for r, d in continuation_results if d == "bear"]

    def _stats(results: list, label: str) -> dict:
        n = len(results)
        if n < 15:
            return {"occurrences": n, "insufficient_data": True}
        wins = sum(results)
        wr   = wins / n * 100
        pval = binomial_test(wins, n)
        return {
            "occurrences":         n,
            "continuation_rate":   round(wr, 2),
            "p_value":             round(pval, 4),
            "significant":         pval < 0.05 and wr > 50,
        }

    return {
        "hh_hl_continuation": _stats(bull_cont, "HH/HL → Long"),
        "ll_lh_continuation": _stats(bear_cont, "LL/LH → Short"),
        "swing_lookback": swing_lookback,
        "forward_bars": forward_bars,
    }


# ── Consolidation Detection and Breakout Stats ────────────────

def analyze_consolidation_breakouts(df: pd.DataFrame,
                                     window: int = 20,
                                     min_touches: int = 3,
                                     atr_range_threshold: float = 1.5,
                                     forward_bars: int = 20) -> dict:
    """
    Detects consolidation zones:
    - The last `window` bars contain a high–low range ≤ atr_range_threshold × ATR
    - Price has touched the top or bottom of the range ≥ min_touches times

    Then measures the success rate of breakouts from these zones.
    """
    if df is None or len(df) < window + forward_bars + 20:
        return {"insufficient_data": True}

    atr_ser = _rolling_atr(df)
    breakout_success = []
    failed_breakouts = []

    step = 5   # check every 5 bars for efficiency
    for i in range(window, len(df) - forward_bars, step):
        atr_i = float(atr_ser.iloc[i])
        if pd.isna(atr_i) or atr_i <= 0:
            continue

        window_high = float(df["High"].iloc[i - window: i].max())
        window_low  = float(df["Low"].iloc[i - window: i].min())
        range_size  = window_high - window_low

        # Consolidation: range ≤ threshold × ATR
        if range_size > atr_range_threshold * atr_i:
            continue

        # Count boundary touches
        tolerance = atr_i * 0.20
        touch_h = int((abs(df["High"].iloc[i - window: i] - window_high) < tolerance).sum())
        touch_l = int((abs(df["Low"].iloc[i - window: i]  - window_low)  < tolerance).sum())

        if touch_h < min_touches and touch_l < min_touches:
            continue

        close_i = float(df["Close"].iloc[i])
        close_p = float(df["Close"].iloc[i - 1])

        # Breakout up
        if close_i > window_high and close_p <= window_high:
            success = False
            failed  = False
            for j in range(i + 1, i + forward_bars + 1):
                if df["High"].iloc[j] >= close_i + atr_i:
                    success = True; break
                if df["Low"].iloc[j] < window_low:
                    failed = True; break
            breakout_success.append(1 if success else 0)
            if failed:
                failed_breakouts.append(1)
            else:
                failed_breakouts.append(0)

        # Breakout down
        elif close_i < window_low and close_p >= window_low:
            success = False
            failed  = False
            for j in range(i + 1, i + forward_bars + 1):
                if df["Low"].iloc[j] <= close_i - atr_i:
                    success = True; break
                if df["High"].iloc[j] > window_high:
                    failed = True; break
            breakout_success.append(1 if success else 0)
            if failed:
                failed_breakouts.append(1)
            else:
                failed_breakouts.append(0)

    n = len(breakout_success)
    if n < 10:
        return {"occurrences": n, "insufficient_data": True}

    wins   = sum(breakout_success)
    wr     = wins / n * 100
    pval   = binomial_test(wins, n)
    failed = sum(failed_breakouts)

    return {
        "occurrences":          n,
        "breakout_success_rate": round(wr, 2),
        "failed_breakout_rate":  round(failed / n * 100, 2),
        "p_value":              round(pval, 4),
        "significant":          pval < 0.05 and wr > 50,
        "consolidation_window": window,
        "min_touches":          min_touches,
    }


# ── Current Structure State ───────────────────────────────────

def current_structure_state(df_h1: pd.DataFrame,
                              swing_lookback: int = 5) -> dict:
    """
    Returns the current structure state of the instrument:
    - Last 3 swing highs and lows with prices
    - Whether the most recent structure is HH/HL, LL/LH, or mixed
    - Whether a BOS has just occurred (within last 5 bars)
    - Distance to nearest swing level in ATR units
    """
    if df_h1 is None or len(df_h1) < 50:
        return {}

    swing_highs, swing_lows = _extract_swing_prices(df_h1, swing_lookback)
    atr_ser = _rolling_atr(df_h1)
    atr_now = float(atr_ser.iloc[-1])
    close   = float(df_h1["Close"].iloc[-1])

    recent_sh = swing_highs[-3:] if len(swing_highs) >= 3 else swing_highs
    recent_sl = swing_lows[-3:]  if len(swing_lows) >= 3  else swing_lows

    # Structure classification
    structure = "MIXED"
    if len(recent_sh) >= 2 and len(recent_sl) >= 2:
        sh_prices = [p for _, p in recent_sh]
        sl_prices = [p for _, p in recent_sl]
        if sh_prices[-1] > sh_prices[-2] and sl_prices[-1] > sl_prices[-2]:
            structure = "HH_HL"
        elif sh_prices[-1] < sh_prices[-2] and sl_prices[-1] < sl_prices[-2]:
            structure = "LL_LH"

    # Recent BOS (within last 5 bars)
    recent_bos = None
    n = len(df_h1)
    if recent_sh and n >= 6:
        last_sh_i, last_sh_p = recent_sh[-1]
        if any(df_h1["Close"].iloc[-5:] > last_sh_p):
            recent_bos = "BULLISH_BOS"
    if recent_sl and n >= 6:
        last_sl_i, last_sl_p = recent_sl[-1]
        if any(df_h1["Close"].iloc[-5:] < last_sl_p):
            if recent_bos is None:
                recent_bos = "BEARISH_BOS"

    # Distance to nearest swing levels
    nearest_sh = min((abs(close - p) for _, p in recent_sh), default=None)
    nearest_sl = min((abs(close - p) for _, p in recent_sl), default=None)

    return {
        "structure":           structure,
        "recent_bos":          recent_bos,
        "last_swing_highs":    [(int(i), round(p, 5)) for i, p in recent_sh],
        "last_swing_lows":     [(int(i), round(p, 5)) for i, p in recent_sl],
        "dist_to_swing_high_atr": round(nearest_sh / atr_now, 2) if nearest_sh and atr_now > 0 else None,
        "dist_to_swing_low_atr":  round(nearest_sl / atr_now, 2) if nearest_sl and atr_now > 0 else None,
    }


# ── Main Analyzer Class ───────────────────────────────────────

class PriceStructureAnalyzer:
    """
    Wraps all price structure analysis methods.
    Called during weekly re-analysis; results stored in analysis_cache.
    """

    def __init__(self, swing_lookback: int = 5):
        self.swing_lookback = swing_lookback

    def analyze_all(self, df_h1: pd.DataFrame) -> dict:
        """Run all price structure analyses and return combined results."""
        if df_h1 is None or len(df_h1) < 100:
            return {"insufficient_data": True}

        results = {}
        try:
            results["break_of_structure"] = analyze_break_of_structure(
                df_h1, swing_lookback=self.swing_lookback
            )
        except Exception as e:
            logger.error(f"BOS analysis error: {e}")
            results["break_of_structure"] = {}

        try:
            results["hh_hl_sequences"] = analyze_hh_hl_sequences(
                df_h1, swing_lookback=self.swing_lookback
            )
        except Exception as e:
            logger.error(f"HH/HL analysis error: {e}")
            results["hh_hl_sequences"] = {}

        try:
            results["consolidation_breakouts"] = analyze_consolidation_breakouts(df_h1)
        except Exception as e:
            logger.error(f"Consolidation analysis error: {e}")
            results["consolidation_breakouts"] = {}

        try:
            results["current_state"] = current_structure_state(
                df_h1, swing_lookback=self.swing_lookback
            )
        except Exception as e:
            logger.error(f"Current structure state error: {e}")
            results["current_state"] = {}

        return results
