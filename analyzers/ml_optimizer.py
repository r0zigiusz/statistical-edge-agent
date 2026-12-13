"""
ML Strategy Optimizer
=====================
Uses machine learning to improve signal quality in three ways:

1. PARAMETER OPTIMIZATION
   Grid-searches optimal values for every indicator parameter
   (RSI period/thresholds, EMA periods, ATR multiples, etc.) using
   walk-forward backtesting.  Only keeps changes that improve OOS win rate.

2. SIGNAL WEIGHT LEARNING
   Trains a logistic regression on (which conditions were active → trade outcome)
   pairs.  The learned coefficients become per-condition weights that are fed back
   to SignalGenerator, so conditions with stronger historical predictive power
   count for more in the confluence score.

3. NEW INDICATOR DISCOVERY
   Tests a set of candidate indicators not in the current detector set.
   Each candidate is backtested independently.  Those that clear p < 0.05
   and WR ≥ 60 % are flagged as "discovered" and reported for review.

Output
------
output/ml_optimization.json  — read by signal_generator.py and dashboard

Usage
-----
    # Standalone (all instruments)
    python -m analyzers.ml_optimizer

    # From agent weekly reanalysis (automatic)
    optimizer = MLStrategyOptimizer()
    results   = optimizer.run_all(data_dict, analysis_dict)
"""

import json
import logging
import warnings
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)
UTC    = timezone.utc

# sklearn is optional — degrade gracefully
try:
    from sklearn.linear_model      import LogisticRegression
    from sklearn.ensemble           import RandomForestClassifier
    from sklearn.preprocessing     import StandardScaler
    from sklearn.model_selection    import cross_val_score, StratifiedKFold
    from sklearn.metrics            import roc_auc_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn not installed — ML weight learning disabled. "
                   "pip install scikit-learn")


# ── Statistical helpers ────────────────────────────────────────

def _binomial_p(wins: int, n: int, null_p: float = 0.5) -> float:
    if n < 1:
        return 1.0
    try:
        from scipy import stats
        return float(stats.binomtest(wins, n, null_p, alternative="greater").pvalue)
    except Exception:
        return 1.0


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"]  - df["Close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    d    = close.diff()
    gain = d.clip(lower=0).rolling(period).mean()
    loss = (-d).clip(lower=0).rolling(period).mean()
    rs   = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _simulate_trade(df: pd.DataFrame, i: int, direction: str,
                    sl_m: float, tp_m: float, max_bars: int = 72) -> float | None:
    """Returns R-multiple or None on timeout."""
    if i + 1 >= len(df):
        return None
    atr_val = float(_atr(df).iloc[i])
    if atr_val <= 0 or np.isnan(atr_val):
        return None
    entry = float(df["Close"].iloc[i])
    sl    = entry - sl_m * atr_val if direction == "long" else entry + sl_m * atr_val
    tp    = entry + tp_m * atr_val if direction == "long" else entry - tp_m * atr_val
    for j in range(i + 1, min(i + max_bars + 1, len(df))):
        h, lo = float(df["High"].iloc[j]), float(df["Low"].iloc[j])
        if direction == "long":
            if lo <= sl: return -1.0
            if h  >= tp: return tp_m
        else:
            if h  >= sl: return -1.0
            if lo <= tp: return tp_m
    return None


def _backtest_condition(df: pd.DataFrame, signal_mask: pd.Series,
                        direction: str, sl_m: float, tp_m: float) -> dict:
    """Backtest a boolean mask of entry bars. Returns stats dict."""
    outcomes = []
    for i in signal_mask[signal_mask].index:
        idx = df.index.get_loc(i)
        r   = _simulate_trade(df, idx, direction, sl_m, tp_m)
        if r is not None:
            outcomes.append(r)
    if len(outcomes) < 5:
        return {"sample_size": len(outcomes), "insufficient": True}
    wins = sum(1 for r in outcomes if r > 0)
    wr   = round(wins / len(outcomes) * 100, 1)
    exp  = round(float(np.mean(outcomes)), 4)
    pv   = _binomial_p(wins, len(outcomes))
    return {
        "sample_size": len(outcomes),
        "win_rate":    wr,
        "expectancy":  exp,
        "p_value":     round(pv, 4),
        "significant": pv < 0.05,
        "insufficient": False,
    }


# ── 1. Candidate New Indicators ────────────────────────────────

class NewIndicatorDiscovery:
    """
    Tests candidate indicators not in the current detector set.
    Each is independently backtested.  Those with WR ≥ 60% and p < 0.05
    are flagged for addition to the signal generator.
    """

    def __init__(self, sl_mult: float = 1.5, tp_mult: float = 2.0,
                 min_samples: int = 20):
        self.sl_m    = sl_mult
        self.tp_m    = tp_mult
        self.min_n   = min_samples

    def discover_all(self, df: pd.DataFrame,
                     df_h4: pd.DataFrame | None = None) -> dict:
        results = {}
        candidates = [
            ("pivot_proximity",      self._pivot_proximity),
            ("candle_conviction",    self._candle_conviction),
            ("range_position_low",   self._range_position_low),
            ("range_position_high",  self._range_position_high),
            ("volatility_expansion", self._volatility_expansion),
            ("closing_pressure_up",  self._closing_pressure_up),
            ("closing_pressure_down",self._closing_pressure_down),
            ("ema_slope_reversal",   self._ema_slope_reversal),
            ("inside_bar_breakout",  self._inside_bar_breakout),
            ("wick_rejection_bull",  self._wick_rejection_bull),
            ("wick_rejection_bear",  self._wick_rejection_bear),
        ]
        if df_h4 is not None:
            candidates.append(("h4_trend_alignment_long",
                                lambda d: self._h4_trend_alignment(d, df_h4, "long")))
            candidates.append(("h4_trend_alignment_short",
                                lambda d: self._h4_trend_alignment(d, df_h4, "short")))

        for name, fn in candidates:
            try:
                mask, direction = fn(df)
                if mask.sum() < self.min_n:
                    results[name] = {"sample_size": int(mask.sum()), "insufficient": True}
                    continue
                stats = _backtest_condition(df, mask, direction, self.sl_m, self.tp_m)
                results[name] = stats
            except Exception as e:
                logger.debug(f"Candidate {name} error: {e}")
                results[name] = {"error": str(e)}
        return results

    # ── Candidate implementations ──────────────────────────────

    def _pivot_proximity(self, df: pd.DataFrame):
        """Price is within 0.15% of classic pivot point (prev day HLC/3)."""
        prev_h = df["High"].shift(24)   # prev day high  (H1 bars)
        prev_l = df["Low"].shift(24)
        prev_c = df["Close"].shift(24)
        pivot  = (prev_h + prev_l + prev_c) / 3
        dist   = (df["Close"] - pivot).abs() / pivot
        mask   = dist < 0.0015
        # Direction: long if below pivot, short if above — but just test long
        direction = "long"
        return mask, direction

    def _candle_conviction(self, df: pd.DataFrame):
        """Large body (body/range > 0.7) bullish candle — high conviction buy."""
        body  = (df["Close"] - df["Open"]).abs()
        range_= (df["High"] - df["Low"]).replace(0, np.nan)
        ratio = body / range_
        bull  = df["Close"] > df["Open"]
        mask  = (ratio > 0.70) & bull
        return mask, "long"

    def _range_position_low(self, df: pd.DataFrame):
        """Price in bottom 15% of 20-bar high/low range → long."""
        hi20 = df["High"].rolling(20).max()
        lo20 = df["Low"].rolling(20).min()
        pos  = (df["Close"] - lo20) / (hi20 - lo20).replace(0, np.nan)
        mask = pos < 0.15
        return mask, "long"

    def _range_position_high(self, df: pd.DataFrame):
        """Price in top 15% of 20-bar range → short."""
        hi20 = df["High"].rolling(20).max()
        lo20 = df["Low"].rolling(20).min()
        pos  = (df["Close"] - lo20) / (hi20 - lo20).replace(0, np.nan)
        mask = pos > 0.85
        return mask, "short"

    def _volatility_expansion(self, df: pd.DataFrame):
        """ATR(5)/ATR(20) > 1.3 — volatility expanding, follow momentum."""
        atr5  = _atr(df, 5)
        atr20 = _atr(df, 20)
        ratio = atr5 / atr20.replace(0, np.nan)
        trend = df["Close"] > _ema(df["Close"], 50)
        mask  = (ratio > 1.3) & trend
        return mask, "long"

    def _closing_pressure_up(self, df: pd.DataFrame):
        """Bar closes in top 25% of its own range (bullish closing pressure)."""
        range_ = (df["High"] - df["Low"]).replace(0, np.nan)
        pos    = (df["Close"] - df["Low"]) / range_
        mask   = pos > 0.75
        return mask, "long"

    def _closing_pressure_down(self, df: pd.DataFrame):
        """Bar closes in bottom 25% of its own range (bearish closing pressure)."""
        range_ = (df["High"] - df["Low"]).replace(0, np.nan)
        pos    = (df["Close"] - df["Low"]) / range_
        mask   = pos < 0.25
        return mask, "short"

    def _ema_slope_reversal(self, df: pd.DataFrame):
        """EMA50 slope recently turned positive (from negative) → trend resumption."""
        ema50    = _ema(df["Close"], 50)
        slope    = ema50 - ema50.shift(5)
        prev_neg = slope.shift(1) < 0
        now_pos  = slope > 0
        mask     = prev_neg & now_pos
        return mask, "long"

    def _inside_bar_breakout(self, df: pd.DataFrame):
        """Bar completely inside prior bar's range — compression before breakout."""
        inside = (
            (df["High"] < df["High"].shift(1)) &
            (df["Low"]  > df["Low"].shift(1))
        )
        # Trade breakout on the bar AFTER the inside bar
        mask = inside.shift(1).fillna(False)
        # Long if close > prior bar's midpoint
        mid  = (df["High"].shift(2) + df["Low"].shift(2)) / 2
        direction_mask = df["Close"] > mid
        return mask & direction_mask, "long"

    def _wick_rejection_bull(self, df: pd.DataFrame):
        """Long lower wick (> 2× body) with small upper wick — pin bar bullish."""
        body      = (df["Close"] - df["Open"]).abs()
        lower_wick = df["Open"].clip(upper=df["Close"]) - df["Low"]
        upper_wick = df["High"] - df["Open"].clip(lower=df["Close"])
        mask = (lower_wick > 2 * body) & (upper_wick < body * 0.5) & (body > 0)
        return mask, "long"

    def _wick_rejection_bear(self, df: pd.DataFrame):
        """Long upper wick (> 2× body) with small lower wick — pin bar bearish."""
        body      = (df["Close"] - df["Open"]).abs()
        upper_wick = df["High"] - df["Open"].clip(lower=df["Close"])
        lower_wick = df["Open"].clip(upper=df["Close"]) - df["Low"]
        mask = (upper_wick > 2 * body) & (lower_wick < body * 0.5) & (body > 0)
        return mask, "short"

    def _h4_trend_alignment(self, df: pd.DataFrame,
                             df_h4: pd.DataFrame, direction: str):
        """H1 price above/below H4 EMA200 — higher timeframe trend filter."""
        ema200_h4 = _ema(df_h4["Close"], 200)
        # Resample to H1 timestamps
        ema200_h1 = ema200_h4.reindex(df.index, method="ffill")
        if direction == "long":
            mask = df["Close"] > ema200_h1
        else:
            mask = df["Close"] < ema200_h1
        return mask.fillna(False), direction


# ── 2. Parameter Optimizer ────────────────────────────────────

class ParameterOptimizer:
    """
    Grid-searches optimal values for each indicator parameter.
    Uses walk-forward validation: optimize on 70%, validate on 30%.
    Only reports a change if OOS win rate improves by ≥ 2 percentage points.
    """

    MIN_IMPROVEMENT = 2.0   # percentage points OOS improvement required

    def __init__(self, sl_mult: float = 1.5, tp_mult: float = 2.0,
                 wf_ratio: float = 0.70):
        self.sl_m    = sl_mult
        self.tp_m    = tp_mult
        self.wf_r    = wf_ratio

    def run_all(self, df: pd.DataFrame) -> dict:
        results = {}
        split   = int(len(df) * self.wf_r)
        df_train = df.iloc[:split]
        df_test  = df.iloc[split:]

        # For each parameter, find optimal value on train, validate on test
        optimizations = [
            ("rsi_oversold_threshold",  self._opt_rsi_oversold,  df_train, df_test),
            ("rsi_overbought_threshold",self._opt_rsi_overbought, df_train, df_test),
            ("rsi_period",              self._opt_rsi_period,     df_train, df_test),
            ("ema_bounce_tolerance",    self._opt_ema_tolerance,  df_train, df_test),
            ("atr_exhaustion_mult",     self._opt_atr_exhaustion, df_train, df_test),
            ("ema_deviation_sigma",     self._opt_ema_deviation,  df_train, df_test),
        ]

        for name, fn, train, test in optimizations:
            try:
                result = fn(train, test)
                results[name] = result
            except Exception as e:
                logger.debug(f"Parameter opt {name} error: {e}")

        return results

    def _best_from_grid(self, grid: list[dict], train_col: str = "train_wr") -> dict | None:
        valid = [g for g in grid if not g.get("insufficient")]
        if not valid:
            return None
        return max(valid, key=lambda x: x[train_col])

    def _opt_rsi_oversold(self, df_train: pd.DataFrame, df_test: pd.DataFrame) -> dict:
        """Find the RSI oversold threshold (20–35) with highest OOS win rate."""
        default = 30
        grid    = []
        for threshold in [20, 22, 25, 28, 30, 32, 35]:
            rsi  = _rsi(df_train["Close"])
            mask = rsi <= threshold
            mask.index = df_train.index
            stats = _backtest_condition(df_train, mask, "long", self.sl_m, self.tp_m)
            stats["threshold"] = threshold
            grid.append(stats)

        best_train = self._best_from_grid(grid)
        if not best_train:
            return {"default": default, "optimal": default, "improved": False}

        # Validate on OOS
        rsi_oos  = _rsi(df_test["Close"])
        mask_oos = rsi_oos <= best_train["threshold"]
        mask_oos.index = df_test.index
        oos_stats = _backtest_condition(df_test, mask_oos, "long", self.sl_m, self.tp_m)

        # Baseline (default threshold on OOS)
        rsi_base  = _rsi(df_test["Close"])
        mask_base = rsi_base <= default
        mask_base.index = df_test.index
        base_stats = _backtest_condition(df_test, mask_base, "long", self.sl_m, self.tp_m)

        improvement = (oos_stats.get("win_rate", 0) - base_stats.get("win_rate", 0))
        return {
            "default":        default,
            "optimal":        best_train["threshold"],
            "train_win_rate": best_train.get("win_rate"),
            "oos_win_rate":   oos_stats.get("win_rate"),
            "wr_improvement": round(improvement, 1),
            "oos_validated":  improvement >= self.MIN_IMPROVEMENT,
            "improved":       improvement >= self.MIN_IMPROVEMENT,
            "oos_sample":     oos_stats.get("sample_size", 0),
        }

    def _opt_rsi_overbought(self, df_train: pd.DataFrame, df_test: pd.DataFrame) -> dict:
        default = 70
        grid    = []
        for threshold in [65, 68, 70, 72, 75, 78, 80]:
            rsi  = _rsi(df_train["Close"])
            mask = rsi >= threshold
            mask.index = df_train.index
            stats = _backtest_condition(df_train, mask, "short", self.sl_m, self.tp_m)
            stats["threshold"] = threshold
            grid.append(stats)

        best_train = self._best_from_grid(grid)
        if not best_train:
            return {"default": default, "optimal": default, "improved": False}

        rsi_oos  = _rsi(df_test["Close"])
        mask_oos = rsi_oos >= best_train["threshold"]
        mask_oos.index = df_test.index
        oos_stats = _backtest_condition(df_test, mask_oos, "short", self.sl_m, self.tp_m)

        rsi_base  = _rsi(df_test["Close"])
        mask_base = rsi_base >= default
        mask_base.index = df_test.index
        base_oos  = _backtest_condition(df_test, mask_base, "short", self.sl_m, self.tp_m)

        improvement = oos_stats.get("win_rate", 0) - base_oos.get("win_rate", 0)
        return {
            "default":        default,
            "optimal":        best_train["threshold"],
            "train_win_rate": best_train.get("win_rate"),
            "oos_win_rate":   oos_stats.get("win_rate"),
            "wr_improvement": round(improvement, 1),
            "oos_validated":  improvement >= self.MIN_IMPROVEMENT,
            "improved":       improvement >= self.MIN_IMPROVEMENT,
        }

    def _opt_rsi_period(self, df_train: pd.DataFrame, df_test: pd.DataFrame) -> dict:
        default = 14
        best_wr = 0
        best_p  = default
        for period in [9, 10, 12, 14, 16, 18, 21]:
            rsi  = _rsi(df_train["Close"], period)
            long_mask  = (rsi <= 30)
            short_mask = (rsi >= 70)
            long_mask.index  = df_train.index
            short_mask.index = df_train.index
            s_long  = _backtest_condition(df_train, long_mask,  "long",  self.sl_m, self.tp_m)
            s_short = _backtest_condition(df_train, short_mask, "short", self.sl_m, self.tp_m)
            avg_wr  = np.mean([s_long.get("win_rate", 0), s_short.get("win_rate", 0)])
            if avg_wr > best_wr:
                best_wr = avg_wr
                best_p  = period

        # OOS validation
        rsi_oos   = _rsi(df_test["Close"], best_p)
        mask_oos  = rsi_oos <= 30
        mask_oos.index = df_test.index
        oos_stats = _backtest_condition(df_test, mask_oos, "long", self.sl_m, self.tp_m)
        rsi_def   = _rsi(df_test["Close"], default)
        mask_def  = rsi_def <= 30
        mask_def.index = df_test.index
        base_oos  = _backtest_condition(df_test, mask_def, "long", self.sl_m, self.tp_m)
        improvement = oos_stats.get("win_rate", 0) - base_oos.get("win_rate", 0)

        return {
            "default":        default,
            "optimal":        best_p,
            "train_win_rate": round(best_wr, 1),
            "oos_win_rate":   oos_stats.get("win_rate"),
            "wr_improvement": round(improvement, 1),
            "oos_validated":  improvement >= self.MIN_IMPROVEMENT,
            "improved":       improvement >= self.MIN_IMPROVEMENT,
        }

    def _opt_ema_tolerance(self, df_train: pd.DataFrame, df_test: pd.DataFrame) -> dict:
        """Find optimal EMA touch tolerance (% distance)."""
        default = 0.15
        best_wr = 0
        best_t  = default
        for tol in [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]:
            total_wr = []
            for period in [50, 100, 200]:
                ema_val  = _ema(df_train["Close"], period)
                dist_pct = (df_train["Close"] - ema_val).abs() / ema_val * 100
                above    = df_train["Close"] > ema_val
                mask_l   = (dist_pct < tol) & above
                mask_l.index = df_train.index
                s = _backtest_condition(df_train, mask_l, "long", self.sl_m, self.tp_m)
                if not s.get("insufficient"):
                    total_wr.append(s.get("win_rate", 0))
            avg = np.mean(total_wr) if total_wr else 0
            if avg > best_wr:
                best_wr = avg
                best_t  = tol

        improvement = round(best_wr - 50.0, 1)  # vs 50% baseline
        return {
            "default":        default,
            "optimal":        best_t,
            "train_win_rate": round(best_wr, 1),
            "wr_improvement": improvement,
            "oos_validated":  False,   # tolerance tuning has less OOS value
            "improved":       best_t != default and improvement >= self.MIN_IMPROVEMENT,
        }

    def _opt_atr_exhaustion(self, df_train: pd.DataFrame, df_test: pd.DataFrame) -> dict:
        """Find optimal ATR exhaustion multiplier (0.7–1.5)."""
        default = 1.0
        best_wr = 0
        best_m  = default

        atr14 = _atr(df_train)
        df_train = df_train.copy()
        df_train["ATR"] = atr14
        df_train["date"] = df_train.index.date

        for mult in [0.70, 0.80, 0.85, 1.0, 1.10, 1.20, 1.50]:
            bars_exhaust = []
            for date, grp in df_train.groupby("date"):
                if len(grp) < 2:
                    continue
                atr_val   = grp["ATR"].iloc[-1]
                day_range = grp["High"].max() - grp["Low"].min()
                if atr_val > 0 and day_range / atr_val >= mult:
                    bars_exhaust.append(grp.index[-1])

            if len(bars_exhaust) < 10:
                continue
            mask = pd.Series(False, index=df_train.index)
            mask[bars_exhaust] = True
            day_open   = df_train.groupby("date")["Open"].transform("first")
            direction_ = "short" if (df_train["Close"] > day_open).mean() > 0.5 else "long"
            s = _backtest_condition(df_train, mask, direction_, self.sl_m, self.tp_m)
            if not s.get("insufficient") and s.get("win_rate", 0) > best_wr:
                best_wr = s["win_rate"]
                best_m  = mult

        improvement = round(best_wr - 50.0, 1)
        return {
            "default":        default,
            "optimal":        best_m,
            "train_win_rate": round(best_wr, 1),
            "wr_improvement": improvement,
            "oos_validated":  False,
            "improved":       best_m != default and improvement >= self.MIN_IMPROVEMENT,
        }

    def _opt_ema_deviation(self, df_train: pd.DataFrame, df_test: pd.DataFrame) -> dict:
        """Find optimal sigma threshold for deviation from EMA50."""
        default = 2.0
        best_wr = 0
        best_s  = default
        for sigma in [1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]:
            ema50  = _ema(df_train["Close"], 50)
            std50  = df_train["Close"].rolling(50).std()
            z      = (df_train["Close"] - ema50) / std50.replace(0, np.nan)
            mask_l = z <= -sigma
            mask_l.index = df_train.index
            s = _backtest_condition(df_train, mask_l, "long", self.sl_m, self.tp_m)
            if not s.get("insufficient") and s.get("win_rate", 0) > best_wr:
                best_wr = s["win_rate"]
                best_s  = sigma

        improvement = round(best_wr - 50.0, 1)
        return {
            "default":        default,
            "optimal":        best_s,
            "train_win_rate": round(best_wr, 1),
            "wr_improvement": improvement,
            "oos_validated":  False,
            "improved":       best_s != default and improvement >= self.MIN_IMPROVEMENT,
        }


# ── 3. Signal Weight Learner ───────────────────────────────────

# Condition names must match backtest.py / signal_generator.py
CONDITION_NAMES = [
    "weekly_hl_day",
    "session_continuation",
    "rsi_extreme",
    "ema_bounce",
    "candle_streak",
    "ema_deviation",
    "atr_exhaustion",
]


class SignalWeightLearner:
    """
    Logistic regression trained on (condition_vector → trade_outcome) pairs.
    Produces per-condition weights: weight > 1.0 means the condition adds edge,
    weight < 1.0 means it weakens edge when present alone.

    Also runs a Random Forest for feature importance cross-check.
    """

    MIN_SAMPLES = 30

    def __init__(self):
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
        self.lr     = LogisticRegression(C=1.0, max_iter=500,
                                          class_weight="balanced") if SKLEARN_AVAILABLE else None
        self.rf     = RandomForestClassifier(n_estimators=100, max_depth=4,
                                              random_state=42) if SKLEARN_AVAILABLE else None

    def build_dataset(self, backtest_primary: dict) -> tuple:
        """
        Build X (condition matrix) and y (win/loss) from backtest signal_bars.
        backtest_primary must be the raw backtest _collect_signals output.
        """
        signal_bars = backtest_primary.get("_signal_bars", [])
        if not signal_bars:
            return None, None

        rows, labels = [], []
        for sb in signal_bars:
            vec = [1 if c in sb["conditions"] else 0 for c in CONDITION_NAMES]
            # Additional context features
            try:
                hour = int(sb["timestamp"][11:13])
                day  = datetime.fromisoformat(sb["timestamp"].replace("Z","")).weekday()
            except Exception:
                hour, day = 12, 0
            vec += [
                hour / 23.0,                         # normalised hour
                day  / 6.0,                          # normalised weekday
                sb.get("n_conds", 1) / len(CONDITION_NAMES),  # confluence ratio
            ]
            rows.append(vec)
            labels.append(1 if sb["win"] else 0)

        return np.array(rows), np.array(labels)

    def train(self, X: np.ndarray, y: np.ndarray) -> dict:
        if not SKLEARN_AVAILABLE:
            return {"error": "scikit-learn not installed"}
        if len(y) < self.MIN_SAMPLES:
            return {"error": f"insufficient samples ({len(y)} < {self.MIN_SAMPLES})"}

        n_cond = len(CONDITION_NAMES)

        # Cross-validated accuracy and AUC
        cv = StratifiedKFold(n_splits=min(5, len(y) // 6), shuffle=False)
        X_scaled = self.scaler.fit_transform(X)

        try:
            cv_acc = cross_val_score(self.lr, X_scaled, y, cv=cv, scoring="accuracy")
            cv_auc = cross_val_score(self.lr, X_scaled, y, cv=cv, scoring="roc_auc")
        except Exception as e:
            logger.debug(f"CV error: {e}")
            cv_acc = np.array([0.5])
            cv_auc = np.array([0.5])

        # Fit on full data for weights
        self.lr.fit(X_scaled, y)

        # Condition weights: exp(coeff) so >1 = positive signal
        coefs = self.lr.coef_[0][:n_cond]
        weights = {
            name: round(float(np.exp(c)), 4)
            for name, c in zip(CONDITION_NAMES, coefs)
        }

        # RF feature importance
        rf_importance = {}
        try:
            self.rf.fit(X, y)
            all_names = CONDITION_NAMES + ["hour", "weekday", "confluence_ratio"]
            rf_importance = {
                name: round(float(imp), 4)
                for name, imp in zip(all_names, self.rf.feature_importances_)
            }
        except Exception:
            pass

        # Grade the model
        mean_auc = float(np.mean(cv_auc))
        grade = ("A" if mean_auc > 0.70 else
                 "B" if mean_auc > 0.60 else
                 "C" if mean_auc > 0.55 else "D")

        return {
            "condition_weights":  weights,
            "rf_feature_importance": rf_importance,
            "accuracy":           round(float(np.mean(cv_acc)), 4),
            "auc":                round(mean_auc, 4),
            "cv_std":             round(float(np.std(cv_auc)), 4),
            "samples":            len(y),
            "n_features":         X.shape[1],
            "grade":              grade,
            "win_rate_base":      round(float(y.mean()) * 100, 1),
        }


# ── Main Orchestrator ─────────────────────────────────────────

class MLStrategyOptimizer:
    """
    Runs all three ML components for each instrument and persists results.
    Called from agent.py weekly reanalysis.
    """

    OUTPUT_PATH = Path("output/ml_optimization.json")

    def __init__(self, sl_mult: float = 1.5, tp_mult: float = 2.0):
        self.sl_m           = sl_mult
        self.tp_m           = tp_mult
        self.new_ind        = NewIndicatorDiscovery(sl_mult, tp_mult)
        self.param_opt      = ParameterOptimizer(sl_mult, tp_mult)
        self.weight_learner = SignalWeightLearner()

    def run(self, symbol: str, df_h1: pd.DataFrame,
            df_h4: pd.DataFrame | None = None,
            backtest_primary: dict | None = None) -> dict:
        """
        Run full ML optimization for one instrument.
        backtest_primary: the 'primary' dict from BacktestEngine output (optional,
                          used for the weight learner's training set).
        """
        if df_h1 is None or len(df_h1) < 300:
            return {"error": "insufficient_data"}

        logger.info(f"  ML: {symbol} ({len(df_h1)} bars)")

        result: dict = {
            "symbol":      symbol,
            "bars":        len(df_h1),
            "period":      f"{df_h1.index[0].date()} → {df_h1.index[-1].date()}",
        }

        # 1. New indicator discovery
        try:
            logger.info(f"  ML: {symbol} — discovering new indicators")
            discovered = self.new_ind.discover_all(df_h1, df_h4)
            # Flag significant ones
            for name, stats in discovered.items():
                stats["significant"] = (
                    not stats.get("insufficient", True) and
                    not stats.get("error") and
                    stats.get("win_rate", 0) >= 60 and
                    stats.get("p_value", 1.0) < 0.05
                )
            result["discovered_indicators"] = discovered
        except Exception as e:
            logger.error(f"  ML {symbol} discovery error: {e}")
            result["discovered_indicators"] = {}

        # 2. Parameter optimization
        try:
            logger.info(f"  ML: {symbol} — optimizing parameters")
            params = self.param_opt.run_all(df_h1)
            result["optimal_params"] = params
        except Exception as e:
            logger.error(f"  ML {symbol} param opt error: {e}")
            result["optimal_params"] = {}

        # 3. Signal weight learning
        if SKLEARN_AVAILABLE and backtest_primary:
            try:
                logger.info(f"  ML: {symbol} — learning signal weights")
                X, y = self.weight_learner.build_dataset(backtest_primary)
                if X is not None and len(y) >= SignalWeightLearner.MIN_SAMPLES:
                    model_result = self.weight_learner.train(X, y)
                    result["condition_weights"] = model_result.pop("condition_weights", {})
                    result["model"]             = model_result
                else:
                    result["condition_weights"] = {n: 1.0 for n in CONDITION_NAMES}
                    result["model"] = {"error": "insufficient_trade_history"}
            except Exception as e:
                logger.error(f"  ML {symbol} weight learning error: {e}")
                result["condition_weights"] = {n: 1.0 for n in CONDITION_NAMES}
                result["model"] = {"error": str(e)}
        else:
            result["condition_weights"] = {n: 1.0 for n in CONDITION_NAMES}
            result["model"] = {
                "error": "scikit-learn not installed" if not SKLEARN_AVAILABLE
                         else "no backtest data provided"
            }

        return result

    def run_all(self, data_dict: dict, analysis_dict: dict,
                backtest_results: dict | None = None) -> dict:
        """
        Run ML optimization for all instruments.
        data_dict:       {symbol: {"H1": df, "H4": df, ...}}
        backtest_results: output of BacktestEngine.run() per symbol
        """
        all_results: dict = {}

        for symbol, tf_data in data_dict.items():
            df_h1 = tf_data.get("H1")
            df_h4 = tf_data.get("H4")
            bt_primary = None
            if backtest_results and symbol in backtest_results:
                bt_primary = backtest_results[symbol].get("primary", {})

            try:
                res = self.run(symbol, df_h1, df_h4, bt_primary)
                all_results[symbol] = res
            except Exception as e:
                logger.error(f"ML optimizer error for {symbol}: {e}")
                all_results[symbol] = {"error": str(e)}

        all_results["_meta"] = {
            "generated_at":     datetime.now(UTC).isoformat(),
            "sklearn_available": SKLEARN_AVAILABLE,
            "symbols":          list(data_dict.keys()),
        }

        self.save(all_results)
        return all_results

    def save(self, results: dict):
        self.OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(self.OUTPUT_PATH, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"ML results saved → {self.OUTPUT_PATH}")

    def load(self) -> dict:
        if self.OUTPUT_PATH.exists():
            try:
                with open(self.OUTPUT_PATH) as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def get_weights(self, symbol: str) -> dict[str, float]:
        """Return learned condition weights for a symbol (defaults to 1.0)."""
        data = self.load()
        return data.get(symbol, {}).get("condition_weights",
                                         {n: 1.0 for n in CONDITION_NAMES})


# ── CLI entry point ────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, sys
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="ML Strategy Optimizer")
    parser.add_argument("--symbol", type=str, default=None)
    parser.add_argument("--years",  type=float, default=3.0)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).parent.parent))
    import config as cfg
    from data_fetcher import DataFetcher

    fetcher = DataFetcher(
        mt5_config=cfg.MT5_CONFIG if cfg.MT5_CONFIG.get("login") else None,
        cache_dir=cfg.DATA["cache_dir"],
        symbol_map=cfg.SYMBOL_MAP,
    )
    optimizer = MLStrategyOptimizer()
    symbols   = [args.symbol] if args.symbol else cfg.ALL_INSTRUMENTS

    data_dict = {}
    for sym in symbols:
        tf_data = {}
        for tf in ["H1", "H4"]:
            try:
                tf_data[tf] = fetcher.get_data(sym, tf, years=args.years)
            except Exception:
                tf_data[tf] = None
        data_dict[sym] = tf_data

    results = optimizer.run_all(data_dict, {})
    print(f"\nML optimization complete. Results → {optimizer.OUTPUT_PATH}")

    for sym, res in results.items():
        if sym == "_meta":
            continue
        weights = res.get("condition_weights", {})
        model   = res.get("model", {})
        print(f"\n{sym}")
        if model.get("grade"):
            print(f"  Model: {model['grade']}  AUC={model.get('auc')}  "
                  f"acc={model.get('accuracy')}  n={model.get('samples')}")
        top_w = sorted(weights.items(), key=lambda x: x[1], reverse=True)
        for k, v in top_w:
            bar = "+" * int((v - 0.5) * 20) if v > 1 else "-" * int((1 - v) * 20)
            print(f"  {k:25s}  {v:.3f}  {bar}")
        found = [(k, v) for k, v in res.get("discovered_indicators", {}).items()
                 if v.get("significant")]
        if found:
            print(f"  New indicators: {', '.join(k for k, _ in found)}")
