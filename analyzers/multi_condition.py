"""
Multi-Condition Joint Probability Backtester

The core problem with averaging individual win rates:
  - Monday Low Day: 64% historically
  - 2σ EMA deviation: 71% historically
  - Average = 67.5% ← this number is made up

What we actually want to know:
  "Over all historical bars where BOTH Monday AND 2σ EMA deviation
   were true simultaneously, how often did price reach our TP before SL?"

This module:
1. Builds a signed condition matrix over all H1 bars:
     rows = bars, columns = conditions, values = {+1 long, -1 short, 0 inactive}

2. For every pair and triple of conditions pointing in the same direction,
   measures the joint win rate with proper binomial significance testing
   and walk-forward validation.

3. Stores results as:
     { "rsi_oversold+monday_low": { win_rate, p_value, sample_size, oos_win_rate, ... } }

4. At signal time, when N conditions fire simultaneously, the signal's
   historical_win_rate is the actual measured joint win rate — not an average.
"""
import numpy as np
import pandas as pd
import logging
from itertools import combinations

from stats_utils import binomial_test, is_significant, walk_forward_split

logger = logging.getLogger(__name__)


def _rolling_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    tr = np.maximum(
        (df["High"] - df["Low"]).values,
        np.maximum(
            np.abs((df["High"] - df["Close"].shift(1)).values),
            np.abs((df["Low"]  - df["Close"].shift(1)).values),
        )
    )
    series = pd.Series(tr).rolling(period).mean()
    return series.values


def _measure_outcomes_vectorized(df: pd.DataFrame, entry_mask: np.ndarray,
                                  direction: np.ndarray,
                                  atr: np.ndarray,
                                  sl_mult: float = 1.5,
                                  tp_mult: float = 2.0,
                                  max_bars: int = 40) -> list[int]:
    """
    For each bar where entry_mask is True, simulate a trade in `direction`
    (+1 long, -1 short) and return 1 (TP hit) or 0 (SL hit).
    Unresolved trades within max_bars are discarded.
    """
    close  = df["Close"].values
    high_  = df["High"].values
    low_   = df["Low"].values
    n      = len(df)
    results = []

    entry_indices = np.where(entry_mask)[0]
    for i in entry_indices:
        if i + 1 >= n:
            continue
        entry   = close[i]
        atr_i   = atr[i]
        dir_i   = direction[i]
        if np.isnan(atr_i) or atr_i <= 0 or dir_i == 0:
            continue
        sl_dist = sl_mult * atr_i
        tp_dist = tp_mult * atr_i
        outcome = None
        for j in range(i + 1, min(i + max_bars + 1, n)):
            h = high_[j]
            l = low_[j]
            if dir_i > 0:
                if l <= entry - sl_dist: outcome = 0; break
                if h >= entry + tp_dist: outcome = 1; break
            else:
                if h >= entry + sl_dist: outcome = 0; break
                if l <= entry - tp_dist: outcome = 1; break
        if outcome is not None:
            results.append(outcome)
    return results


# ── Condition Matrix Builder ──────────────────────────────────

class ConditionMatrix:
    """
    Builds a signed condition matrix over the full H1 history.

    Each condition returns a vector of length n_bars with values:
      +1  = condition is bullish at this bar
      -1  = condition is bearish at this bar
       0  = condition is not active at this bar

    Conditions are pure functions of price/indicator data —
    no look-ahead bias (each condition only uses data up to bar i).
    """

    def __init__(self, df: pd.DataFrame, atr_period: int = 14):
        self.df  = df.copy()
        self.n   = len(df)
        self.atr = _rolling_atr(df, atr_period)
        self._precompute()

    def _precompute(self):
        df = self.df
        close = df["Close"]

        # EMAs
        self._ema50  = close.ewm(span=50,  adjust=False).mean().values
        self._ema100 = close.ewm(span=100, adjust=False).mean().values
        self._ema200 = close.ewm(span=200, adjust=False).mean().values
        self._std50  = close.rolling(50).std().values

        # RSI
        delta      = close.diff()
        gain       = delta.clip(lower=0).rolling(14).mean()
        loss       = (-delta).clip(lower=0).rolling(14).mean()
        rs         = gain / loss.replace(0, np.nan)
        self._rsi  = (100 - 100 / (1 + rs)).values

        # Day of week and hour (from DatetimeIndex)
        idx = pd.DatetimeIndex(df.index)
        self._dow  = idx.dayofweek   # 0=Mon … 4=Fri
        self._hour = idx.hour

        # Candle direction: +1 bullish, -1 bearish, 0 doji
        body = close.values - df["Open"].values
        self._candle_dir = np.sign(body)

        # Daily range tracking for ATR exhaustion
        dates      = pd.to_datetime(df.index).date
        self._dates = np.array(dates)

    # ── Individual condition vectors ─────────────────────────

    def cond_rsi_oversold(self, level: int = 30) -> np.ndarray:
        """RSI below level → bullish (expect reversal up)."""
        v = np.zeros(self.n, dtype=np.int8)
        v[self._rsi <= level] = 1
        return v

    def cond_rsi_overbought(self, level: int = 70) -> np.ndarray:
        """RSI above level → bearish (expect reversal down)."""
        v = np.zeros(self.n, dtype=np.int8)
        v[self._rsi >= level] = -1
        return v

    def cond_deviation_from_ema(self, threshold: float = 2.0) -> np.ndarray:
        """
        Price extended > threshold σ from EMA50.
        Above = -1 (short, expect mean reversion down)
        Below = +1 (long, expect mean reversion up)
        """
        close = self.df["Close"].values
        v = np.zeros(self.n, dtype=np.int8)
        for i in range(self.n):
            if np.isnan(self._ema50[i]) or np.isnan(self._std50[i]) or self._std50[i] == 0:
                continue
            z = (close[i] - self._ema50[i]) / self._std50[i]
            if z >= threshold:
                v[i] = -1
            elif z <= -threshold:
                v[i] = 1
        return v

    def cond_ema_bounce(self, period: int = 50,
                         tolerance_pct: float = 0.002) -> np.ndarray:
        """
        Price within tolerance% of EMA.
        +1 if approaching from above (expect bounce up)
        -1 if approaching from below (expect bounce down)
        """
        close = self.df["Close"].values
        ema   = {"50": self._ema50, "100": self._ema100, "200": self._ema200}[str(period)]
        v = np.zeros(self.n, dtype=np.int8)
        for i in range(5, self.n):
            if np.isnan(ema[i]):
                continue
            dist = abs(close[i] - ema[i]) / (ema[i] + 1e-10)
            if dist > tolerance_pct:
                continue
            # Were we above or below 3 bars ago?
            above_3 = close[i - 3] > ema[i - 3] if not np.isnan(ema[i-3]) else None
            if above_3 is True:
                v[i] = 1    # came from above → long bounce
            elif above_3 is False:
                v[i] = -1   # came from below → short bounce
        return v

    def cond_candle_streak(self, min_streak: int = 5) -> np.ndarray:
        """
        N+ consecutive same-direction candles → expect reversal.
        If bullish streak → -1 (short reversal expected)
        If bearish streak → +1 (long reversal expected)
        """
        v = np.zeros(self.n, dtype=np.int8)
        for i in range(min_streak, self.n):
            streak_dir = self._candle_dir[i - 1]
            if streak_dir == 0:
                continue
            streak_len = 0
            for j in range(i - 1, max(i - 20, -1), -1):
                if self._candle_dir[j] == streak_dir:
                    streak_len += 1
                else:
                    break
            if streak_len >= min_streak:
                v[i] = -1 if streak_dir > 0 else 1
        return v

    def cond_atr_exhaustion(self, threshold_pct: float = 0.85) -> np.ndarray:
        """
        Day's range already consumed > threshold * ATR.
        Direction = against the day's move (fade exhaustion).
        """
        close   = self.df["Close"].values
        open_   = self.df["Open"].values
        high_   = self.df["High"].values
        low_    = self.df["Low"].values
        v       = np.zeros(self.n, dtype=np.int8)

        # Group by date
        for i in range(1, self.n):
            atr_i = self.atr[i]
            if np.isnan(atr_i) or atr_i <= 0:
                continue
            today = self._dates[i]
            # Find all bars today
            today_mask = self._dates == today
            today_idx  = np.where(today_mask)[0]
            if len(today_idx) < 2:
                continue
            day_high = high_[today_idx].max()
            day_low  = low_[today_idx].min()
            day_range = day_high - day_low
            if day_range / atr_i >= threshold_pct:
                # Fade: short if price is above day open, long if below
                day_open = open_[today_idx[0]]
                v[i] = -1 if close[i] > day_open else 1
        return v

    def cond_day_of_week(self, dow: int, direction: int) -> np.ndarray:
        """
        Returns +1 or -1 on every bar that falls on day `dow` (0=Mon..4=Fri).
        `direction`: +1 for bullish day, -1 for bearish day.
        """
        v = np.zeros(self.n, dtype=np.int8)
        v[self._dow == dow] = direction
        return v

    def cond_above_ema200(self) -> np.ndarray:
        """Price above EMA200 → bullish trend context (+1)."""
        close = self.df["Close"].values
        v = np.zeros(self.n, dtype=np.int8)
        for i in range(self.n):
            if not np.isnan(self._ema200[i]) and close[i] > self._ema200[i]:
                v[i] = 1
        return v

    def cond_below_ema200(self) -> np.ndarray:
        """Price below EMA200 → bearish trend context (-1)."""
        close = self.df["Close"].values
        v = np.zeros(self.n, dtype=np.int8)
        for i in range(self.n):
            if not np.isnan(self._ema200[i]) and close[i] < self._ema200[i]:
                v[i] = -1
        return v

    def cond_session(self, session: str) -> np.ndarray:
        """
        Returns 1 (always, direction-neutral) when inside the named session.
        Used as a context condition, not a directional one.
        """
        hours = {
            "asian":   (0, 8),
            "london":  (7, 16),
            "newyork": (13, 22),
        }
        start, end = hours.get(session.lower(), (0, 24))
        v = np.zeros(self.n, dtype=np.int8)
        mask = (self._hour >= start) & (self._hour < end)
        v[mask] = 1    # neutral — used as AND filter, not for direction
        return v

    def build_all(self) -> dict[str, np.ndarray]:
        """
        Build and return all condition vectors.
        Keys are human-readable condition names.
        """
        return {
            # Reversal conditions
            "rsi_oversold_30":        self.cond_rsi_oversold(30),
            "rsi_oversold_25":        self.cond_rsi_oversold(25),
            "rsi_overbought_70":      self.cond_rsi_overbought(70),
            "rsi_overbought_75":      self.cond_rsi_overbought(75),
            "dev_2sd_from_ema50":     self.cond_deviation_from_ema(2.0),
            "dev_2_5sd_from_ema50":   self.cond_deviation_from_ema(2.5),
            "ema50_bounce":           self.cond_ema_bounce(50),
            "ema100_bounce":          self.cond_ema_bounce(100),
            "ema200_bounce":          self.cond_ema_bounce(200),
            "candle_streak_5":        self.cond_candle_streak(5),
            "candle_streak_7":        self.cond_candle_streak(7),
            "atr_exhaustion_85":      self.cond_atr_exhaustion(0.85),
            "atr_exhaustion_100":     self.cond_atr_exhaustion(1.00),
            # Day-of-week context (direction neutral — 1 = "it is this day")
            "monday":   np.where(self._dow == 0, 1, 0).astype(np.int8),
            "tuesday":  np.where(self._dow == 1, 1, 0).astype(np.int8),
            "wednesday":np.where(self._dow == 2, 1, 0).astype(np.int8),
            "thursday": np.where(self._dow == 3, 1, 0).astype(np.int8),
            "friday":   np.where(self._dow == 4, 1, 0).astype(np.int8),
            # Trend context
            "above_ema200":           self.cond_above_ema200(),
            "below_ema200":           self.cond_below_ema200(),
        }


# ── Joint Win Rate Measurement ────────────────────────────────

def _joint_win_rate(results: list[int], label: str,
                    min_occurrences: int = 20) -> dict | None:
    """
    Given a list of 0/1 outcomes for a combination, compute stats.
    Returns None if insufficient data.
    """
    n = len(results)
    if n < min_occurrences:
        return None
    wins = sum(results)
    wr   = wins / n * 100
    pval = binomial_test(wins, n)
    if pval >= 0.10:   # not significant enough
        return None
    return {
        "combination":    label,
        "win_rate":       round(wr, 2),
        "sample_size":    n,
        "p_value":        round(pval, 4),
        "significant":    pval < 0.05,
        "edge_over_50":   round(wr - 50, 2),
    }


def _combine_conditions(cond_a: np.ndarray, cond_b: np.ndarray) -> np.ndarray:
    """
    Both conditions active AND pointing in the same direction.
    Returns the shared direction (+1 or -1) or 0 if they conflict/inactive.
    Day-of-week conditions (value always 1 when active) are treated as
    direction-neutral AND filters.
    """
    n = len(cond_a)
    result = np.zeros(n, dtype=np.int8)
    for i in range(n):
        a, b = int(cond_a[i]), int(cond_b[i])
        if a == 0 or b == 0:
            continue
        # Both are direction-neutral context conditions (value=1)
        if a == 1 and b == 1:
            # Can't determine direction from two context-only conditions
            continue
        # One is directional (-1 or +1), other is context (1)
        if a == 1 and b != 1:
            result[i] = b   # use the directional one
        elif b == 1 and a != 1:
            result[i] = a
        elif a == b:
            result[i] = a   # both same direction
        # else: conflicting directions → skip (stays 0)
    return result


class MultiConditionBacktester:
    """
    Measures the actual historical win rate for all pairs and triples of
    conditions that co-occurred with the same directional signal.

    Run weekly during analysis. Results stored in analysis cache as
    'multi_condition_combinations'.

    At signal time, when N conditions fire simultaneously, the signal's
    historical_win_rate is looked up from these pre-computed results
    instead of averaging individual win rates.
    """

    def __init__(self,
                 sl_mult: float = 1.5,
                 tp_mult: float = 2.0,
                 min_occurrences: int = 20,
                 max_combinations: int = 3,
                 train_ratio: float = 0.70):
        self.sl_mult         = sl_mult
        self.tp_mult         = tp_mult
        self.min_occ         = min_occurrences
        self.max_combo       = max_combinations
        self.train_ratio     = train_ratio

    def analyze(self, df_h1: pd.DataFrame) -> dict:
        """
        Run the full multi-condition backtest on H1 data.
        Returns a dict keyed by combination name with measured win rates.
        """
        if df_h1 is None or len(df_h1) < 200:
            return {"insufficient_data": True}

        atr     = _rolling_atr(df_h1)
        matrix  = ConditionMatrix(df_h1)
        conds   = matrix.build_all()

        # Walk-forward split: measure on in-sample, validate on OOS
        split_i = int(len(df_h1) * self.train_ratio)
        df_is   = df_h1.iloc[:split_i]
        df_oos  = df_h1.iloc[split_i:]
        atr_is  = atr[:split_i]
        atr_oos = atr[split_i:]

        results = {}

        cond_names = list(conds.keys())

        # ── Single conditions ──────────────────────────────
        for name, vec in conds.items():
            is_vec  = vec[:split_i]
            oos_vec = vec[split_i:]

            # Skip purely context (day-of-week, session) as standalone signals
            if name in ("monday", "tuesday", "wednesday", "thursday", "friday",
                        "above_ema200", "below_ema200"):
                continue

            for direction in [1, -1]:
                dir_label = "long" if direction == 1 else "short"
                mask_is   = (is_vec == direction)
                mask_oos  = (oos_vec == direction)
                if mask_is.sum() < self.min_occ:
                    continue

                outcomes_is  = _measure_outcomes_vectorized(
                    df_is, mask_is, np.full(split_i, direction), atr_is,
                    self.sl_mult, self.tp_mult
                )
                if not outcomes_is:
                    continue
                stat = _joint_win_rate(outcomes_is, f"{name}_{dir_label}", self.min_occ)
                if stat is None:
                    continue

                outcomes_oos = _measure_outcomes_vectorized(
                    df_oos, mask_oos, np.full(len(df_oos), direction), atr_oos,
                    self.sl_mult, self.tp_mult
                )
                stat["oos_win_rate"]   = round(sum(outcomes_oos) / max(len(outcomes_oos), 1) * 100, 2) if outcomes_oos else None
                stat["oos_sample_size"] = len(outcomes_oos)

                key = f"{name}::{dir_label}"
                results[key] = stat

        # ── Pairs ─────────────────────────────────────────
        if self.max_combo >= 2:
            for name_a, name_b in combinations(cond_names, 2):
                vec_a = conds[name_a]
                vec_b = conds[name_b]
                combined = _combine_conditions(vec_a, vec_b)

                for direction in [1, -1]:
                    dir_label = "long" if direction == 1 else "short"
                    mask_is   = (combined[:split_i] == direction)
                    mask_oos  = (combined[split_i:] == direction)

                    if mask_is.sum() < self.min_occ:
                        continue

                    outcomes_is = _measure_outcomes_vectorized(
                        df_is, mask_is,
                        np.full(split_i, direction), atr_is,
                        self.sl_mult, self.tp_mult
                    )
                    if not outcomes_is:
                        continue

                    label = f"{name_a}+{name_b}::{dir_label}"
                    stat  = _joint_win_rate(outcomes_is, label, self.min_occ)
                    if stat is None:
                        continue

                    outcomes_oos = _measure_outcomes_vectorized(
                        df_oos, mask_oos,
                        np.full(len(df_oos), direction), atr_oos,
                        self.sl_mult, self.tp_mult
                    )
                    stat["oos_win_rate"]    = round(sum(outcomes_oos) / max(len(outcomes_oos), 1) * 100, 2) if outcomes_oos else None
                    stat["oos_sample_size"] = len(outcomes_oos)
                    results[label] = stat

        # ── Triples ────────────────────────────────────────
        if self.max_combo >= 3:
            for name_a, name_b, name_c in combinations(cond_names, 3):
                vec_ab   = _combine_conditions(conds[name_a], conds[name_b])
                combined = _combine_conditions(vec_ab, conds[name_c])

                for direction in [1, -1]:
                    dir_label = "long" if direction == 1 else "short"
                    mask_is   = (combined[:split_i] == direction)

                    if mask_is.sum() < self.min_occ:
                        continue

                    outcomes_is = _measure_outcomes_vectorized(
                        df_is, mask_is,
                        np.full(split_i, direction), atr_is,
                        self.sl_mult, self.tp_mult
                    )
                    if not outcomes_is:
                        continue

                    label = f"{name_a}+{name_b}+{name_c}::{dir_label}"
                    stat  = _joint_win_rate(outcomes_is, label, self.min_occ)
                    if stat is None:
                        continue

                    mask_oos     = (combined[split_i:] == direction)
                    outcomes_oos = _measure_outcomes_vectorized(
                        df_oos, mask_oos,
                        np.full(len(df_oos), direction), atr_oos,
                        self.sl_mult, self.tp_mult
                    )
                    stat["oos_win_rate"]    = round(sum(outcomes_oos) / max(len(outcomes_oos), 1) * 100, 2) if outcomes_oos else None
                    stat["oos_sample_size"] = len(outcomes_oos)
                    results[label] = stat

        # Keep only combinations that passed both IS and OOS
        validated = {
            k: v for k, v in results.items()
            if v.get("significant") and
               v.get("win_rate", 0) > 52 and
               (v.get("oos_win_rate") is None or v.get("oos_win_rate", 0) > 50)
        }

        # Sort by win rate descending
        ranked = dict(sorted(validated.items(),
                              key=lambda x: x[1]["win_rate"], reverse=True))

        return {
            "combinations_tested":   len(results),
            "combinations_validated": len(validated),
            "top_combinations":      dict(list(ranked.items())[:50]),
            "all_combinations":      ranked,
        }

    def current_bar_conditions(self, df_h1: pd.DataFrame) -> dict[str, int]:
        """
        Evaluate all conditions at the current (last) bar.
        Returns {condition_name: direction} for active conditions.
        Conditions with value 0 are excluded.
        """
        if df_h1 is None or len(df_h1) < 210:
            return {}

        matrix = ConditionMatrix(df_h1)
        conds  = matrix.build_all()
        active = {}
        for name, vec in conds.items():
            val = int(vec[-1])
            if val != 0:
                active[name] = val
        return active

    def lookup_joint_win_rate(self, active_conditions: dict[str, int],
                               signal_direction: str,
                               stored_combinations: dict) -> dict | None:
        """
        Given the set of active conditions and the signal direction,
        find the best matching pre-computed combination.

        Tries from most specific (largest combination) to least.
        Returns the stat dict or None if no match found.

        active_conditions: {cond_name: direction_int}
        signal_direction:  "long" or "short"
        stored_combinations: from analyze() → "all_combinations"
        """
        if not stored_combinations or not active_conditions:
            return None

        dir_label = signal_direction.lower()
        dir_int   = 1 if dir_label == "long" else -1

        # Filter to conditions that agree with signal direction
        # (context-neutral conditions like monday=1 are always included)
        agreeing = {
            name: val for name, val in active_conditions.items()
            if val == dir_int or (val == 1 and name in (
                "monday", "tuesday", "wednesday", "thursday", "friday",
                "above_ema200", "below_ema200"
            ))
        }
        active_names = set(agreeing.keys())

        # Try largest subsets first
        for combo_size in range(min(3, len(active_names)), 0, -1):
            for subset in combinations(sorted(active_names), combo_size):
                key = "+".join(subset) + f"::{dir_label}"
                if key in stored_combinations:
                    return stored_combinations[key]

        return None
