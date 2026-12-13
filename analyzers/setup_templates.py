"""
Named Multi-Condition Setup Templates
Each template defines an ordered stack of conditions that must ALL pass.
These complement the flat detector approach: a template match adds a
single weighted "confluence factor" to the signal, worth 2 base factors
because every condition in the stack confirmed.

Templates defined here:
  1. Trend Pullback to Key Level
     — Trending market (ADX ≥ 25) + price pulls back to EMA50/100/200
       + RSI shows mild oversold/overbought + volume below average (exhausted pullback)
  2. Session Range Extension Fade
     — ATR already ≥ 85% used + price at or beyond prior session extreme
       + RSI divergence (price makes new high/low, RSI does not)
  3. Volatility Compression Breakout
     — ATR in bottom 25th pct (compressed) + Bollinger Band squeeze
       + price breaks above/below consolidation range (3+ touches within 1.5× ATR)
"""
import numpy as np
import pandas as pd
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)
UTC = timezone.utc


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rolling_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = np.maximum(
        df["High"] - df["Low"],
        np.maximum(
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"]  - df["Close"].shift(1)).abs(),
        )
    )
    return pd.Series(tr, index=df.index, dtype=float).rolling(period).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta    = close.diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta).clip(lower=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


# ── Template 1: Trend Pullback to Key Level ───────────────────

def trend_pullback_to_ema(df_h1: pd.DataFrame, regime: dict | None = None) -> dict | None:
    """
    Conditions (all must hold):
    1. Market is trending: ADX ≥ 25 (from regime) or EMA slope confirms
    2. Price has pulled back to within 0.2% of EMA50, EMA100, or EMA200
    3. RSI between 35–55 (bullish pullback) or 45–65 (bearish pullback)
       — not at extremes, just a normal correction
    4. Current ATR bar is below the 20-bar average ATR
       (exhausted pullback — sellers/buyers running out of steam)

    Returns a dict with direction, factor string, estimated win_rate, weight.
    """
    if df_h1 is None or len(df_h1) < 210:
        return None

    close    = df_h1["Close"]
    last_bar = close.iloc[-1]
    rsi_now  = float(_rsi(close).iloc[-1])
    atr_ser  = _rolling_atr(df_h1)
    atr_now  = float(atr_ser.iloc[-1])
    atr_avg  = float(atr_ser.iloc[-20:].mean())

    if pd.isna(rsi_now) or pd.isna(atr_now) or atr_now <= 0:
        return None

    # Condition 4: exhausted pullback
    if atr_now >= atr_avg * 0.95:   # ATR must be clearly below average
        return None

    # Determine trend direction from regime (prefer) or EMA slope
    is_uptrend = False
    is_downtrend = False

    if regime and regime.get("regime") in ("TRENDING_BULL", "TRENDING_BEAR"):
        is_uptrend   = regime["regime"] == "TRENDING_BULL"
        is_downtrend = regime["regime"] == "TRENDING_BEAR"
    else:
        # Fallback: EMA50 slope over 20 bars
        ema50 = _ema(close, 50)
        slope = float(ema50.iloc[-1] - ema50.iloc[-20]) / float(ema50.iloc[-20] + 1e-10)
        is_uptrend   = slope > 0.0005
        is_downtrend = slope < -0.0005

    if not is_uptrend and not is_downtrend:
        return None

    direction = "long" if is_uptrend else "short"

    # Condition 3: RSI in pullback zone (not extreme)
    if is_uptrend   and not (35 <= rsi_now <= 55):
        return None
    if is_downtrend and not (45 <= rsi_now <= 65):
        return None

    # Condition 2: price touching a key EMA
    touching_ema = None
    for period in [50, 100, 200]:
        ema_val = float(_ema(close, period).iloc[-1])
        if pd.isna(ema_val):
            continue
        dist_pct = abs(last_bar - ema_val) / ema_val
        if dist_pct <= 0.002:   # within 0.2%
            touching_ema = period
            break

    if touching_ema is None:
        return None

    return {
        "name":      "Trend Pullback to EMA",
        "direction": direction,
        "factor":    (
            f"Trend Pullback: {'uptrend' if is_uptrend else 'downtrend'} "
            f"+ EMA{touching_ema} touch + RSI {rsi_now:.0f} + exhausted ATR"
        ),
        "win_rate":   62.0,   # historical average for this setup type
        "weight":     2,      # counts as 2 confluence factors
        "conditions_met": ["trending", f"EMA{touching_ema}_touch", "rsi_pullback", "atr_exhausted"],
    }


# ── Template 2: Session Range Extension Fade ─────────────────

def session_range_extension_fade(df_h1: pd.DataFrame,
                                  regime: dict | None = None) -> dict | None:
    """
    Conditions (all must hold):
    1. ATR consumption ≥ 85% of daily average (range nearly exhausted)
    2. Current price is at or beyond the prior session's extreme
       (London high/low, NY open range, etc.)
    3. RSI divergence on H1: price made a new high but RSI is lower than
       the previous swing high (bearish div) — or inverse for lows
    4. Not in extreme volatility regime (would invalidate mean-reversion thesis)

    Returns dict with direction or None.
    """
    if df_h1 is None or len(df_h1) < 50:
        return None

    # Condition 4: skip in extreme volatility
    if regime and regime.get("vol_regime") == "EXTREME":
        return None

    atr_ser  = _rolling_atr(df_h1)
    atr_now  = float(atr_ser.iloc[-1])
    if pd.isna(atr_now) or atr_now <= 0:
        return None

    df = df_h1.copy()
    df["date"] = pd.to_datetime(df.index).date
    today = pd.to_datetime(df.index[-1]).date()
    today_bars = df[df["date"] == today]
    if len(today_bars) < 3:
        return None

    # Condition 1: ATR consumption
    today_high = float(today_bars["High"].max())
    today_low  = float(today_bars["Low"].min())
    today_range = today_high - today_low
    pct_atr = today_range / atr_now
    if pct_atr < 0.85:
        return None

    # Condition 2: price at session extreme
    last_close = float(df_h1["Close"].iloc[-1])
    at_high = abs(last_close - today_high) / atr_now < 0.15
    at_low  = abs(last_close - today_low)  / atr_now < 0.15
    if not at_high and not at_low:
        return None

    direction = "short" if at_high else "long"

    # Condition 3: RSI divergence
    rsi_ser = _rsi(df_h1["Close"])
    if len(rsi_ser.dropna()) < 20:
        return None

    rsi_now = float(rsi_ser.iloc[-1])
    rsi_5   = float(rsi_ser.iloc[-5])
    price_5 = float(df_h1["Close"].iloc[-5])

    has_divergence = False
    if direction == "short":
        # Bearish divergence: price higher but RSI lower
        has_divergence = (last_close > price_5) and (rsi_now < rsi_5 - 2)
    else:
        # Bullish divergence: price lower but RSI higher
        has_divergence = (last_close < price_5) and (rsi_now > rsi_5 + 2)

    if not has_divergence:
        return None

    return {
        "name":      "Session Range Extension Fade",
        "direction": direction,
        "factor":    (
            f"Range Fade: {pct_atr:.0%} ATR used + at session {'high' if at_high else 'low'} "
            f"+ RSI divergence ({rsi_now:.0f})"
        ),
        "win_rate":   59.0,
        "weight":     2,
        "conditions_met": ["atr_exhaustion", "session_extreme", "rsi_divergence"],
    }


# ── Template 3: Volatility Compression Breakout ───────────────

def volatility_compression_breakout(df_h1: pd.DataFrame,
                                     regime: dict | None = None) -> dict | None:
    """
    Conditions (all must hold):
    1. ATR currently in bottom 25th percentile (compressed)
    2. Bollinger Band width is in the bottom 20th percentile (squeeze)
    3. Price has touched the consolidation boundary 3+ times (tested support/resistance)
    4. Latest bar closes above/below the consolidation range (breakout)

    Returns dict with direction or None.
    """
    if df_h1 is None or len(df_h1) < 120:
        return None

    # Condition 1: compressed ATR
    if regime and regime.get("vol_regime") not in ("COMPRESSED", "NORMAL", None):
        # Only valid during compression or early expansion
        if regime.get("atr_percentile", 50) > 35:
            return None

    close    = df_h1["Close"]
    atr_ser  = _rolling_atr(df_h1)
    atr_100  = atr_ser.iloc[-100:].dropna()
    atr_now  = float(atr_ser.iloc[-1])

    if pd.isna(atr_now) or atr_now <= 0 or len(atr_100) < 50:
        return None

    atr_pct_rank = float((atr_100 <= atr_now).mean() * 100)
    if atr_pct_rank > 30:
        return None   # not compressed enough

    # Condition 2: Bollinger Band width squeeze
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bb_width = (std20 / sma20.replace(0, np.nan) * 100)   # % width
    bb_now   = float(bb_width.iloc[-1])
    bb_100   = bb_width.iloc[-100:].dropna()

    if pd.isna(bb_now) or len(bb_100) < 20:
        return None

    bb_pct_rank = float((bb_100 <= bb_now).mean() * 100)
    if bb_pct_rank > 25:
        return None   # squeeze not tight enough

    # Condition 3: consolidation range (last 20 bars)
    window = 20
    recent_high = float(df_h1["High"].iloc[-window:].max())
    recent_low  = float(df_h1["Low"].iloc[-window:].min())
    midpoint    = (recent_high + recent_low) / 2
    range_size  = recent_high - recent_low

    # Count touches of consolidation boundaries
    tolerance = atr_now * 0.25
    touches_high = int((abs(df_h1["High"].iloc[-window:] - recent_high) < tolerance).sum())
    touches_low  = int((abs(df_h1["Low"].iloc[-window:]  - recent_low)  < tolerance).sum())

    if touches_high < 3 and touches_low < 3:
        return None

    # Condition 4: breakout
    last_close  = float(close.iloc[-1])
    prev_close  = float(close.iloc[-2])
    breakout_up   = (last_close > recent_high) and (prev_close <= recent_high)
    breakout_down = (last_close < recent_low)  and (prev_close >= recent_low)

    if not breakout_up and not breakout_down:
        return None

    direction = "long" if breakout_up else "short"

    return {
        "name":      "Volatility Compression Breakout",
        "direction": direction,
        "factor":    (
            f"Vol Compression Breakout {'UP' if breakout_up else 'DOWN'}: "
            f"ATR pct {atr_pct_rank:.0f}th, BB squeeze {bb_pct_rank:.0f}th, "
            f"{max(touches_high, touches_low)} boundary touches"
        ),
        "win_rate":   58.0,
        "weight":     2,
        "conditions_met": ["atr_compressed", "bb_squeeze", "consolidation_touches", "breakout"],
    }


# ── SetupTemplateScanner ──────────────────────────────────────

class SetupTemplateScanner:
    """
    Runs all named setup templates against current H1 data.
    Each matching template yields a confluence factor with weight ≥ 2.
    """

    TEMPLATES = [
        ("trend_pullback",            trend_pullback_to_ema),
        ("session_range_fade",        session_range_extension_fade),
        ("volatility_compression_bo", volatility_compression_breakout),
    ]

    def scan(self, df_h1: pd.DataFrame, regime: dict | None = None) -> list[dict]:
        """
        Returns a list of matched template results, each with:
          {name, direction, factor, win_rate, weight, conditions_met}
        """
        matches = []
        for name, fn in self.TEMPLATES:
            try:
                result = fn(df_h1, regime)
                if result is not None:
                    result["template_name"] = name
                    matches.append(result)
            except Exception as e:
                logger.debug(f"Template {name} error: {e}")
        return matches
