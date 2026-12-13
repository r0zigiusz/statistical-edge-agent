"""
Market Regime Detector
Classifies current market conditions to filter signals:
  - Trending (bullish/bearish) vs Ranging
  - Volatility percentile rank (compressed / normal / expanded)

Used by SignalGenerator to suppress strategies that are inappropriate
for the current regime (e.g. mean-reversion in a strong trend).
"""
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# ── Regime Constants ──────────────────────────────────────────
REGIME_TRENDING_BULL   = "TRENDING_BULL"
REGIME_TRENDING_BEAR   = "TRENDING_BEAR"
REGIME_RANGING         = "RANGING"
REGIME_UNKNOWN         = "UNKNOWN"

VOL_REGIME_COMPRESSED  = "COMPRESSED"   # ATR < 25th pct
VOL_REGIME_NORMAL      = "NORMAL"       # ATR 25–75th pct
VOL_REGIME_EXPANDED    = "EXPANDED"     # ATR > 75th pct
VOL_REGIME_EXTREME     = "EXTREME"      # ATR > 90th pct

# Which strategy types are compatible with each regime
_TRENDING_STRATEGIES   = {"trend_following", "ema_bounce", "session_continuation",
                           "weekly_high_low_day", "price_structure_bos"}
_RANGING_STRATEGIES    = {"mean_reversion", "rsi_extreme", "deviation_from_ema",
                           "atr_exhaustion", "candle_streak_reversal", "ema_bounce"}
_ANY_STRATEGIES        = {"candle_patterns", "volatility_breakout"}


def _compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Compute ADX (Average Directional Index).
    Returns a Series aligned to df.index.
    """
    high  = df["High"]
    low   = df["Low"]
    close = df["Close"]

    tr = np.maximum(
        high - low,
        np.maximum(
            (high - close.shift(1)).abs(),
            (low  - close.shift(1)).abs(),
        )
    )
    dm_plus  = np.where((high - high.shift(1)) > (low.shift(1) - low),
                        np.maximum(high - high.shift(1), 0), 0)
    dm_minus = np.where((low.shift(1) - low) > (high - high.shift(1)),
                        np.maximum(low.shift(1) - low, 0), 0)

    tr_s       = pd.Series(tr,       index=df.index, dtype=float)
    dm_plus_s  = pd.Series(dm_plus,  index=df.index, dtype=float)
    dm_minus_s = pd.Series(dm_minus, index=df.index, dtype=float)

    atr_s    = tr_s.ewm(span=period, adjust=False).mean()
    di_plus  = 100 * dm_plus_s.ewm(span=period, adjust=False).mean() / atr_s.replace(0, np.nan)
    di_minus = 100 * dm_minus_s.ewm(span=period, adjust=False).mean() / atr_s.replace(0, np.nan)

    dx       = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan)
    adx      = dx.ewm(span=period, adjust=False).mean()
    return adx, di_plus, di_minus


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = np.maximum(
        df["High"] - df["Low"],
        np.maximum(
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"]  - df["Close"].shift(1)).abs(),
        )
    )
    return pd.Series(tr, index=df.index, dtype=float).rolling(period).mean()


# ── RegimeDetector ────────────────────────────────────────────

class RegimeDetector:
    """
    Detects current market regime from H1 (and optionally D1) data.

    Usage:
        rd = RegimeDetector()
        regime = rd.detect(df_h1)
        if regime["compatible"](strategy_type):
            # allow signal
    """

    def __init__(self,
                 adx_period: int = 14,
                 adx_trending_threshold: float = 25.0,
                 adx_strong_threshold: float = 40.0,
                 vol_lookback: int = 100,
                 vol_compressed_pct: float = 25.0,
                 vol_expanded_pct: float = 75.0,
                 vol_extreme_pct: float = 90.0):
        self.adx_period             = adx_period
        self.adx_trending_threshold = adx_trending_threshold
        self.adx_strong_threshold   = adx_strong_threshold
        self.vol_lookback           = vol_lookback
        self.vol_compressed_pct     = vol_compressed_pct
        self.vol_expanded_pct       = vol_expanded_pct
        self.vol_extreme_pct        = vol_extreme_pct

    def detect(self, df_h1: pd.DataFrame, df_d1: pd.DataFrame | None = None) -> dict:
        """
        Analyse the last N bars of df_h1 and return a regime dict:

        {
          "regime":              "TRENDING_BULL" | "TRENDING_BEAR" | "RANGING" | "UNKNOWN",
          "adx":                 float,
          "di_plus":             float,
          "di_minus":            float,
          "trend_strength":      "STRONG" | "MODERATE" | "WEAK" | "NONE",
          "vol_regime":          "COMPRESSED" | "NORMAL" | "EXPANDED" | "EXTREME",
          "atr_current":         float,
          "atr_percentile":      float,   # 0–100 rank in lookback window
          "suitable_for_trending":    bool,
          "suitable_for_ranging":     bool,
          "sl_multiplier_adjust":     float,  # 1.0 = default; >1 = wider SL in high vol
          "tp_multiplier_adjust":     float,
        }
        """
        if df_h1 is None or len(df_h1) < max(self.adx_period * 3, 50):
            return self._unknown()

        try:
            adx_series, di_plus_series, di_minus_series = _compute_adx(df_h1, self.adx_period)
        except Exception as e:
            logger.debug(f"ADX computation error: {e}")
            return self._unknown()

        adx      = float(adx_series.iloc[-1])
        di_plus  = float(di_plus_series.iloc[-1])
        di_minus = float(di_minus_series.iloc[-1])

        if pd.isna(adx):
            return self._unknown()

        # ── Trend regime ──────────────────────────────────────
        if adx >= self.adx_trending_threshold:
            regime = REGIME_TRENDING_BULL if di_plus > di_minus else REGIME_TRENDING_BEAR
        else:
            regime = REGIME_RANGING

        if adx >= self.adx_strong_threshold:
            trend_strength = "STRONG"
        elif adx >= self.adx_trending_threshold:
            trend_strength = "MODERATE"
        elif adx >= 15:
            trend_strength = "WEAK"
        else:
            trend_strength = "NONE"

        # ── Volatility regime ─────────────────────────────────
        atr_series  = _compute_atr(df_h1, self.adx_period)
        atr_current = float(atr_series.iloc[-1])
        lookback    = atr_series.dropna().iloc[-self.vol_lookback:]

        if len(lookback) > 10:
            pct_rank = float((lookback <= atr_current).mean() * 100)
        else:
            pct_rank = 50.0

        if pct_rank >= self.vol_extreme_pct:
            vol_regime = VOL_REGIME_EXTREME
        elif pct_rank >= self.vol_expanded_pct:
            vol_regime = VOL_REGIME_EXPANDED
        elif pct_rank <= self.vol_compressed_pct:
            vol_regime = VOL_REGIME_COMPRESSED
        else:
            vol_regime = VOL_REGIME_NORMAL

        # ── SL/TP adjustment multipliers ─────────────────────
        # In high volatility, widen SL to avoid noise-outs
        if vol_regime == VOL_REGIME_EXTREME:
            sl_adj = 1.35
            tp_adj = 1.25
        elif vol_regime == VOL_REGIME_EXPANDED:
            sl_adj = 1.15
            tp_adj = 1.10
        elif vol_regime == VOL_REGIME_COMPRESSED:
            sl_adj = 0.85
            tp_adj = 0.90
        else:
            sl_adj = 1.0
            tp_adj = 1.0

        # ── EMA slope for additional context ─────────────────
        ema50 = df_h1["Close"].ewm(span=50, adjust=False).mean()
        ema_slope_pct = float(
            (ema50.iloc[-1] - ema50.iloc[-10]) / ema50.iloc[-10] * 100
        ) if len(ema50) >= 10 else 0.0

        return {
            "regime":               regime,
            "adx":                  round(adx, 2),
            "di_plus":              round(di_plus, 2),
            "di_minus":             round(di_minus, 2),
            "trend_strength":       trend_strength,
            "ema_slope_pct_10bar":  round(ema_slope_pct, 4),
            "vol_regime":           vol_regime,
            "atr_current":          round(atr_current, 6),
            "atr_percentile":       round(pct_rank, 1),
            "suitable_for_trending": regime in (REGIME_TRENDING_BULL, REGIME_TRENDING_BEAR),
            "suitable_for_ranging":  regime == REGIME_RANGING,
            "sl_multiplier_adjust": sl_adj,
            "tp_multiplier_adjust": tp_adj,
        }

    def is_compatible(self, regime_dict: dict, strategy_type: str) -> bool:
        """
        Returns True if a given strategy type is appropriate for this regime.

        strategy_type should be one of:
          "trend_following", "mean_reversion", "ema_bounce",
          "rsi_extreme", "deviation_from_ema", "atr_exhaustion",
          "candle_streak_reversal", "session_continuation",
          "weekly_high_low_day", "price_structure_bos",
          "candle_patterns", "volatility_breakout"
        """
        if not regime_dict or regime_dict.get("regime") == REGIME_UNKNOWN:
            return True   # no data → don't suppress

        vol_regime = regime_dict.get("vol_regime", VOL_REGIME_NORMAL)

        # Extreme volatility: block all mean-reversion, only trend-following allowed
        if vol_regime == VOL_REGIME_EXTREME:
            allowed = _TRENDING_STRATEGIES | _ANY_STRATEGIES
            return strategy_type in allowed

        # Trending regime: only trend strategies (not mean reversion against trend)
        if regime_dict.get("suitable_for_trending"):
            trend_strength = regime_dict.get("trend_strength", "WEAK")
            if trend_strength == "STRONG":
                # Very strong trend: mean-reversion signals very risky — suppress
                blocked = {"rsi_extreme", "candle_streak_reversal", "deviation_from_ema",
                           "atr_exhaustion"}
                return strategy_type not in blocked
            # Moderate trend: allow mean-reversion but with lower weight
            return True

        # Ranging regime: suppress pure trend-following (BOS is ok as it detects range breaks)
        if regime_dict.get("suitable_for_ranging"):
            blocked = {"trend_following"}
            return strategy_type not in blocked

        return True

    @staticmethod
    def _unknown() -> dict:
        return {
            "regime":               REGIME_UNKNOWN,
            "adx":                  None,
            "di_plus":              None,
            "di_minus":             None,
            "trend_strength":       "NONE",
            "ema_slope_pct_10bar":  None,
            "vol_regime":           VOL_REGIME_NORMAL,
            "atr_current":          None,
            "atr_percentile":       50.0,
            "suitable_for_trending": False,
            "suitable_for_ranging":  False,
            "sl_multiplier_adjust": 1.0,
            "tp_multiplier_adjust": 1.0,
        }

    def analyze_historical_regimes(self, df_h1: pd.DataFrame,
                                    lookback_bars: int = 500) -> dict:
        """
        Analyze historical regime distribution over the last N bars.
        Useful for the weekly report to understand how much time is
        spent trending vs ranging.
        """
        if df_h1 is None or len(df_h1) < 100:
            return {}

        df = df_h1.iloc[-lookback_bars:].copy() if len(df_h1) > lookback_bars else df_h1.copy()

        try:
            adx_series, di_plus_s, di_minus_s = _compute_adx(df, self.adx_period)
        except Exception:
            return {}

        atr_series  = _compute_atr(df, self.adx_period)
        atr_dropna  = atr_series.dropna()
        p25 = float(atr_dropna.quantile(0.25))
        p75 = float(atr_dropna.quantile(0.75))
        p90 = float(atr_dropna.quantile(0.90))

        trending_bull  = 0
        trending_bear  = 0
        ranging        = 0
        vol_compressed = 0
        vol_expanded   = 0
        vol_extreme    = 0
        n_valid        = 0

        for i in range(len(df)):
            adx_val = adx_series.iloc[i]
            dip     = di_plus_s.iloc[i]
            dim     = di_minus_s.iloc[i]
            atr_val = atr_series.iloc[i]
            if pd.isna(adx_val) or pd.isna(atr_val):
                continue
            n_valid += 1
            if adx_val >= self.adx_trending_threshold:
                if dip > dim:
                    trending_bull += 1
                else:
                    trending_bear += 1
            else:
                ranging += 1

            if atr_val >= p90:
                vol_extreme  += 1
            elif atr_val >= p75:
                vol_expanded += 1
            elif atr_val <= p25:
                vol_compressed += 1

        if n_valid == 0:
            return {}

        return {
            "bars_analyzed": n_valid,
            "trending_bull_pct":   round(trending_bull  / n_valid * 100, 1),
            "trending_bear_pct":   round(trending_bear  / n_valid * 100, 1),
            "ranging_pct":         round(ranging        / n_valid * 100, 1),
            "vol_compressed_pct":  round(vol_compressed / n_valid * 100, 1),
            "vol_expanded_pct":    round(vol_expanded   / n_valid * 100, 1),
            "vol_extreme_pct":     round(vol_extreme    / n_valid * 100, 1),
            "atr_p25":             round(p25, 6),
            "atr_p75":             round(p75, 6),
            "atr_p90":             round(p90, 6),
        }
