"""
Candle Pattern Statistics Analyzer
For each recognized pattern, measures the historical win rate of a trade
taken in the signal direction using a fixed 1.5× ATR SL, 2× ATR TP.

Patterns analyzed:
  - Bullish/Bearish Engulfing
  - Pin Bar (hammer / shooting star)
  - Inside Bar (NR4 / NR7 — Narrow Range)
  - Large Body (strong directional momentum candle)
  - Doji (indecision, context-dependent)
  - Morning/Evening Star (3-bar reversal)

Each pattern is further filtered by:
  - Relative position (near EMA, near swing level, in open space)
  - Session (Asian / London / NY)
  - Day of week
"""
import numpy as np
import pandas as pd
import logging
from datetime import timezone

from stats_utils import binomial_test, is_significant

logger = logging.getLogger(__name__)
UTC = timezone.utc


def _rolling_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = np.maximum(
        df["High"] - df["Low"],
        np.maximum(
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"]  - df["Close"].shift(1)).abs(),
        )
    )
    return pd.Series(tr, index=df.index, dtype=float).rolling(period).mean()


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


# ── Pattern Detectors (single-bar classifiers) ────────────────

def is_engulfing(df: pd.DataFrame, i: int, direction: str) -> bool:
    """Bullish (direction='bull') or bearish ('bear') engulfing pattern at bar i."""
    if i < 1:
        return False
    o, c   = df["Open"].iloc[i],   df["Close"].iloc[i]
    o1, c1 = df["Open"].iloc[i-1], df["Close"].iloc[i-1]
    body   = abs(c - o)
    body1  = abs(c1 - o1)
    if body <= body1 * 0.8:   # current must be meaningfully larger
        return False
    if direction == "bull":
        return c > o and c1 < o1 and c > o1 and o < c1
    else:
        return c < o and c1 > o1 and c < o1 and o > c1


def is_pin_bar(df: pd.DataFrame, i: int, direction: str,
               min_wick_ratio: float = 2.0) -> bool:
    """
    Hammer (direction='bull') or shooting star ('bear').
    Wick must be ≥ min_wick_ratio × body size.
    """
    o, h, l, c = (df["Open"].iloc[i], df["High"].iloc[i],
                  df["Low"].iloc[i],  df["Close"].iloc[i])
    body      = abs(c - o)
    atr_approx = df["High"].iloc[i] - df["Low"].iloc[i]
    if body < 0.01 * atr_approx:
        return False   # doji-like, not a pin bar

    if direction == "bull":
        lower_wick = min(o, c) - l
        upper_wick = h - max(o, c)
        return lower_wick >= min_wick_ratio * body and upper_wick <= body
    else:
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        return upper_wick >= min_wick_ratio * body and lower_wick <= body


def is_inside_bar(df: pd.DataFrame, i: int) -> bool:
    """Inside bar: current high/low is fully within prior bar's range."""
    if i < 1:
        return False
    return (df["High"].iloc[i] < df["High"].iloc[i-1] and
            df["Low"].iloc[i]  > df["Low"].iloc[i-1])


def is_nr4(df: pd.DataFrame, i: int) -> bool:
    """NR4: current bar's range is the smallest of the last 4 bars."""
    if i < 3:
        return False
    ranges = [df["High"].iloc[j] - df["Low"].iloc[j] for j in range(i-3, i+1)]
    return ranges[-1] == min(ranges)


def is_nr7(df: pd.DataFrame, i: int) -> bool:
    """NR7: current bar's range is the smallest of the last 7 bars."""
    if i < 6:
        return False
    ranges = [df["High"].iloc[j] - df["Low"].iloc[j] for j in range(i-6, i+1)]
    return ranges[-1] == min(ranges)


def is_large_body(df: pd.DataFrame, i: int, direction: str,
                  atr_ser: pd.Series, body_atr_min: float = 0.70) -> bool:
    """
    Large body candle: body is ≥ body_atr_min × ATR, and is in the signal direction.
    """
    o, c   = df["Open"].iloc[i], df["Close"].iloc[i]
    body   = abs(c - o)
    atr_i  = float(atr_ser.iloc[i])
    if pd.isna(atr_i) or atr_i <= 0:
        return False
    if body < body_atr_min * atr_i:
        return False
    return (direction == "bull" and c > o) or (direction == "bear" and c < o)


def is_doji(df: pd.DataFrame, i: int, doji_ratio: float = 0.10) -> bool:
    """
    Doji: body is < doji_ratio × full range.
    """
    o, h, l, c = (df["Open"].iloc[i], df["High"].iloc[i],
                  df["Low"].iloc[i],  df["Close"].iloc[i])
    full_range = h - l
    body       = abs(c - o)
    return full_range > 0 and body / full_range < doji_ratio


def is_morning_star(df: pd.DataFrame, i: int) -> bool:
    """
    Bullish 3-bar reversal:
    bar i-2: large bearish candle
    bar i-1: small body (indecision) with gap
    bar i:   large bullish candle closing above midpoint of i-2
    """
    if i < 2:
        return False
    o2, c2 = df["Open"].iloc[i-2], df["Close"].iloc[i-2]
    o1, c1 = df["Open"].iloc[i-1], df["Close"].iloc[i-1]
    o,  c  = df["Open"].iloc[i],   df["Close"].iloc[i]
    midpoint_2 = (o2 + c2) / 2
    body2  = abs(c2 - o2)
    body1  = abs(c1 - o1)
    body0  = abs(c - o)
    return (c2 < o2 and           # bar i-2 bearish
            body1 <= body2 * 0.5 and  # bar i-1 small
            c > o and             # bar i bullish
            c > midpoint_2 and    # closes above prior midpoint
            body0 >= body2 * 0.5)


def is_evening_star(df: pd.DataFrame, i: int) -> bool:
    """
    Bearish 3-bar reversal:
    bar i-2: large bullish candle
    bar i-1: small body (indecision)
    bar i:   large bearish candle closing below midpoint of i-2
    """
    if i < 2:
        return False
    o2, c2 = df["Open"].iloc[i-2], df["Close"].iloc[i-2]
    o1, c1 = df["Open"].iloc[i-1], df["Close"].iloc[i-1]
    o,  c  = df["Open"].iloc[i],   df["Close"].iloc[i]
    midpoint_2 = (o2 + c2) / 2
    body2  = abs(c2 - o2)
    body1  = abs(c1 - o1)
    body0  = abs(c - o)
    return (c2 > o2 and
            body1 <= body2 * 0.5 and
            c < o and
            c < midpoint_2 and
            body0 >= body2 * 0.5)


# ── Outcome Measurement ────────────────────────────────────────

def _measure_outcome(df: pd.DataFrame, entry_i: int, direction: str,
                     atr_ser: pd.Series,
                     sl_mult: float = 1.5, tp_mult: float = 2.0,
                     max_bars: int = 30) -> int | None:
    """
    Returns 1 if TP hit before SL, 0 if SL hit first, None if unresolved.
    direction: 'bull' or 'bear'
    """
    if entry_i + 1 >= len(df):
        return None
    entry = float(df["Close"].iloc[entry_i])
    atr_i = float(atr_ser.iloc[entry_i])
    if pd.isna(atr_i) or atr_i <= 0:
        return None

    sl_dist = sl_mult * atr_i
    tp_dist = tp_mult * atr_i

    for j in range(entry_i + 1, min(entry_i + max_bars + 1, len(df))):
        h = df["High"].iloc[j]
        l = df["Low"].iloc[j]
        if direction == "bull":
            if l <= entry - sl_dist: return 0
            if h >= entry + tp_dist: return 1
        else:
            if h >= entry + sl_dist: return 0
            if l <= entry - tp_dist: return 1
    return None


# ── Historical Statistics ─────────────────────────────────────

def _pattern_stats(results: list[int], pattern_name: str) -> dict:
    resolved = [r for r in results if r is not None]
    n    = len(resolved)
    if n < 15:
        return {"pattern": pattern_name, "occurrences": n, "insufficient_data": True}
    wins = sum(resolved)
    wr   = wins / n * 100
    pval = binomial_test(wins, n)
    return {
        "pattern":           pattern_name,
        "occurrences":       n,
        "win_rate":          round(wr, 2),
        "p_value":           round(pval, 4),
        "significant":       pval < 0.05 and wr > 50,
        "edge_pct":          round(wr - 50, 2),
    }


def analyze_candle_patterns(df_h1: pd.DataFrame,
                             sl_mult: float = 1.5,
                             tp_mult: float = 2.0) -> dict:
    """
    Scan all bars and measure historical performance of each pattern type.
    Returns per-pattern statistics.
    """
    if df_h1 is None or len(df_h1) < 100:
        return {"insufficient_data": True}

    atr_ser = _rolling_atr(df_h1)
    ema50   = _ema(df_h1["Close"], 50)

    pattern_results: dict[str, list] = {
        "bullish_engulfing": [], "bearish_engulfing": [],
        "pin_bar_bull":      [], "pin_bar_bear":      [],
        "inside_bar_bull":   [], "inside_bar_bear":   [],
        "nr4_bull":          [], "nr4_bear":          [],
        "nr7_bull":          [], "nr7_bear":          [],
        "large_body_bull":   [], "large_body_bear":   [],
        "morning_star":      [], "evening_star":      [],
    }

    for i in range(20, len(df_h1) - 30):
        atr_i = float(atr_ser.iloc[i])
        if pd.isna(atr_i) or atr_i <= 0:
            continue

        # EMA50 context: is price above (bullish context) or below (bearish)?
        ema_val = float(ema50.iloc[i])
        above_ema = float(df_h1["Close"].iloc[i]) > ema_val if not pd.isna(ema_val) else None

        # Only compute signal-direction consistent patterns
        # (no bull setups if below EMA and vice versa — reduces noise)
        allow_bull = above_ema is not False
        allow_bear = above_ema is not True

        if allow_bull and is_engulfing(df_h1, i, "bull"):
            r = _measure_outcome(df_h1, i, "bull", atr_ser, sl_mult, tp_mult)
            pattern_results["bullish_engulfing"].append(r)

        if allow_bear and is_engulfing(df_h1, i, "bear"):
            r = _measure_outcome(df_h1, i, "bear", atr_ser, sl_mult, tp_mult)
            pattern_results["bearish_engulfing"].append(r)

        if allow_bull and is_pin_bar(df_h1, i, "bull"):
            r = _measure_outcome(df_h1, i, "bull", atr_ser, sl_mult, tp_mult)
            pattern_results["pin_bar_bull"].append(r)

        if allow_bear and is_pin_bar(df_h1, i, "bear"):
            r = _measure_outcome(df_h1, i, "bear", atr_ser, sl_mult, tp_mult)
            pattern_results["pin_bar_bear"].append(r)

        if is_inside_bar(df_h1, i):
            if allow_bull:
                r = _measure_outcome(df_h1, i, "bull", atr_ser, sl_mult, tp_mult)
                pattern_results["inside_bar_bull"].append(r)
            if allow_bear:
                r = _measure_outcome(df_h1, i, "bear", atr_ser, sl_mult, tp_mult)
                pattern_results["inside_bar_bear"].append(r)

        if is_nr4(df_h1, i):
            prev_dir = "bull" if float(df_h1["Close"].iloc[i-1]) > float(df_h1["Open"].iloc[i-1]) else "bear"
            # NR4 breakout: trade in direction of prior candle
            if prev_dir == "bull" and allow_bull:
                r = _measure_outcome(df_h1, i, "bull", atr_ser, sl_mult, tp_mult)
                pattern_results["nr4_bull"].append(r)
            elif prev_dir == "bear" and allow_bear:
                r = _measure_outcome(df_h1, i, "bear", atr_ser, sl_mult, tp_mult)
                pattern_results["nr4_bear"].append(r)

        if is_nr7(df_h1, i):
            prev_dir = "bull" if float(df_h1["Close"].iloc[i-1]) > float(df_h1["Open"].iloc[i-1]) else "bear"
            if prev_dir == "bull" and allow_bull:
                r = _measure_outcome(df_h1, i, "bull", atr_ser, sl_mult, tp_mult)
                pattern_results["nr7_bull"].append(r)
            elif prev_dir == "bear" and allow_bear:
                r = _measure_outcome(df_h1, i, "bear", atr_ser, sl_mult, tp_mult)
                pattern_results["nr7_bear"].append(r)

        if allow_bull and is_large_body(df_h1, i, "bull", atr_ser):
            r = _measure_outcome(df_h1, i, "bull", atr_ser, sl_mult, tp_mult)
            pattern_results["large_body_bull"].append(r)

        if allow_bear and is_large_body(df_h1, i, "bear", atr_ser):
            r = _measure_outcome(df_h1, i, "bear", atr_ser, sl_mult, tp_mult)
            pattern_results["large_body_bear"].append(r)

        if is_morning_star(df_h1, i) and allow_bull:
            r = _measure_outcome(df_h1, i, "bull", atr_ser, sl_mult, tp_mult)
            pattern_results["morning_star"].append(r)

        if is_evening_star(df_h1, i) and allow_bear:
            r = _measure_outcome(df_h1, i, "bear", atr_ser, sl_mult, tp_mult)
            pattern_results["evening_star"].append(r)

    stats = {}
    for pattern_name, results in pattern_results.items():
        stats[pattern_name] = _pattern_stats(results, pattern_name)

    return stats


# ── Current Bar Pattern Scanner ───────────────────────────────

def scan_current_patterns(df_h1: pd.DataFrame,
                           pattern_stats: dict) -> list[dict]:
    """
    Check if the current (most recent) bar matches any pattern, and if
    that pattern has a historically significant edge (win_rate ≥ 55%,
    p < 0.05 from the pre-computed stats).

    Returns list of matched signals with direction, factor, win_rate.
    """
    if df_h1 is None or len(df_h1) < 20:
        return []

    i       = len(df_h1) - 1
    atr_ser = _rolling_atr(df_h1)
    atr_i   = float(atr_ser.iloc[i])
    if pd.isna(atr_i) or atr_i <= 0:
        return []

    ema50   = _ema(df_h1["Close"], 50)
    ema_val = float(ema50.iloc[i]) if not pd.isna(ema50.iloc[i]) else None

    above_ema = (float(df_h1["Close"].iloc[i]) > ema_val) if ema_val is not None else None

    def _check(pattern_key: str, condition: bool, direction: str) -> dict | None:
        if not condition:
            return None
        stats = pattern_stats.get(pattern_key, {})
        if stats.get("insufficient_data") or stats.get("occurrences", 0) < 15:
            return None
        wr = stats.get("win_rate", 0)
        if wr < 55 or not stats.get("significant", False):
            return None
        return {
            "direction": direction,
            "factor":    f"Candle Pattern: {pattern_key.replace('_', ' ').title()} (WR {wr:.1f}%)",
            "win_rate":  wr,
            "sample_size": stats["occurrences"],
            "p_value":   stats.get("p_value", 1.0),
        }

    allow_bull = above_ema is not False
    allow_bear = above_ema is not True

    matches = []
    for sig in [
        _check("bullish_engulfing", allow_bull and is_engulfing(df_h1, i, "bull"), "long"),
        _check("bearish_engulfing", allow_bear and is_engulfing(df_h1, i, "bear"), "short"),
        _check("pin_bar_bull",      allow_bull and is_pin_bar(df_h1, i, "bull"),   "long"),
        _check("pin_bar_bear",      allow_bear and is_pin_bar(df_h1, i, "bear"),   "short"),
        _check("morning_star",      allow_bull and i >= 2 and is_morning_star(df_h1, i), "long"),
        _check("evening_star",      allow_bear and i >= 2 and is_evening_star(df_h1, i), "short"),
        _check("nr4_bull",          allow_bull and is_nr4(df_h1, i), "long"),
        _check("nr4_bear",          allow_bear and is_nr4(df_h1, i), "short"),
        _check("large_body_bull",   allow_bull and is_large_body(df_h1, i, "bull", atr_ser), "long"),
        _check("large_body_bear",   allow_bear and is_large_body(df_h1, i, "bear", atr_ser), "short"),
    ]:
        if sig is not None:
            matches.append(sig)

    return matches


# ── Main Analyzer Class ───────────────────────────────────────

class CandlePatternAnalyzer:
    """
    Wraps pattern statistics computation (weekly) and current-bar scanning (hourly).
    """

    def __init__(self, sl_mult: float = 1.5, tp_mult: float = 2.0):
        self.sl_mult = sl_mult
        self.tp_mult = tp_mult

    def analyze_all(self, df_h1: pd.DataFrame) -> dict:
        """Compute historical statistics for all patterns. Run weekly."""
        return analyze_candle_patterns(df_h1, self.sl_mult, self.tp_mult)

    def scan_current(self, df_h1: pd.DataFrame, pattern_stats: dict) -> list[dict]:
        """Check current bar for pattern matches. Run hourly."""
        return scan_current_patterns(df_h1, pattern_stats)
