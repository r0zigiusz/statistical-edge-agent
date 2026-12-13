"""
Correlation & Cross-Instrument Analyzer
- Rolling correlation matrix
- Divergence detection & scoring
- Lead-lag relationships
- Statistical arbitrage signals
- NEW: DXY proxy calculation (synthetic USD index)
- NEW: Risk-on / risk-off regime indicator
"""
import numpy as np
import pandas as pd
from itertools import combinations


# ── DXY proxy weights (approx ICE DXY basket + AUD proxy) ────
_DXY_WEIGHTS = {
    "EURUSD": -0.576,
    "USDJPY":  0.136,
    "GBPUSD": -0.119,
    "USDCAD":  0.091,
    "USDCHF":  0.036,
    "AUDUSD": -0.042,
}

# Risk-on assets (rise when risk appetite is high)
_RISK_ON  = ["NAS100", "SP500", "AUDUSD"]
# Risk-off / safe haven assets
_RISK_OFF = ["XAUUSD", "USDJPY", "USDCHF"]


class CorrelationAnalyzer:

    def analyze_all(self, data_dict):
        """
        data_dict: {symbol: DataFrame} for all instruments.
        """
        results = {}
        results["correlation_matrix"]   = self.correlation_matrix(data_dict)
        results["correlation_regime"]   = self.correlation_regimes(data_dict)
        results["lead_lag"]             = self.lead_lag_analysis(data_dict)
        results["divergence_signals"]   = self.divergence_analysis(data_dict)
        results["stat_arb_pairs"]       = self.stat_arb_screening(data_dict)
        results["dxy_proxy"]            = self.dxy_proxy(data_dict)
        results["risk_on_off_regime"]   = self.risk_on_off_regime(data_dict)
        return results

    # ── Internal Helpers ─────────────────────────────────────

    def _align_returns(self, data_dict):
        """Align all instruments to common timestamps and compute log returns."""
        returns = {}
        for symbol, df in data_dict.items():
            r = df["Close"].pct_change().dropna()
            r.name = symbol
            returns[symbol] = r
        return pd.DataFrame(returns).dropna()

    # ── Existing Methods ──────────────────────────────────────

    def correlation_matrix(self, data_dict, window=None):
        """Full correlation matrix — current and average."""
        returns_df = self._align_returns(data_dict)
        if window:
            corr = returns_df.tail(window).corr()
        else:
            corr = returns_df.corr()
        matrix = {}
        for sym1 in corr.columns:
            matrix[sym1] = {sym2: round(corr.loc[sym1, sym2], 3) for sym2 in corr.columns}
        return matrix

    def correlation_regimes(self, data_dict, windows=None):
        """How correlation changes over time between key pairs."""
        if windows is None:
            windows = [20, 50, 100]
        returns_df = self._align_returns(data_dict)
        symbols    = list(data_dict.keys())
        key_pairs  = [(s1, s2) for s1, s2 in combinations(symbols, 2)]
        results    = {}

        for s1, s2 in key_pairs[:15]:
            if s1 not in returns_df.columns or s2 not in returns_df.columns:
                continue
            pair_results = {}
            for w in windows:
                rolling_corr = returns_df[s1].rolling(w).corr(returns_df[s2]).dropna()
                if len(rolling_corr) < 50:
                    continue
                pair_results[f"window_{w}"] = {
                    "current":        round(float(rolling_corr.iloc[-1]), 3),
                    "mean":           round(float(rolling_corr.mean()), 3),
                    "std":            round(float(rolling_corr.std()), 3),
                    "min":            round(float(rolling_corr.min()), 3),
                    "max":            round(float(rolling_corr.max()), 3),
                    "current_zscore": round(
                        (float(rolling_corr.iloc[-1]) - float(rolling_corr.mean())) /
                        max(float(rolling_corr.std()), 0.01), 2
                    ),
                }
            if pair_results:
                results[f"{s1}/{s2}"] = pair_results
        return results

    def lead_lag_analysis(self, data_dict, max_lag=5):
        """Does movement in one instrument predict movement in another?"""
        returns_df = self._align_returns(data_dict)
        symbols    = list(returns_df.columns)
        results    = {}

        for s1, s2 in combinations(symbols, 2):
            best_lag = 0
            best_corr = 0.0
            for lag in range(-max_lag, max_lag + 1):
                if lag == 0:
                    continue
                if lag > 0:
                    corr = returns_df[s1].iloc[:-lag].reset_index(drop=True).corr(
                           returns_df[s2].iloc[lag:].reset_index(drop=True))
                else:
                    corr = returns_df[s1].iloc[-lag:].reset_index(drop=True).corr(
                           returns_df[s2].iloc[:lag].reset_index(drop=True))
                if abs(corr) > abs(best_corr):
                    best_corr = corr
                    best_lag  = lag

            if abs(best_corr) > 0.1:
                leader   = s1 if best_lag > 0 else s2
                follower = s2 if best_lag > 0 else s1
                results[f"{s1}/{s2}"] = {
                    "leader":              leader,
                    "follower":            follower,
                    "lag_bars":            abs(best_lag),
                    "correlation_at_lag":  round(float(best_corr), 3),
                    "tradeable":           abs(best_corr) > 0.2 and abs(best_lag) >= 1,
                }

        results = dict(sorted(results.items(), key=lambda x: abs(x[1]["correlation_at_lag"]), reverse=True))
        return results

    def divergence_analysis(self, data_dict, window=20, threshold=1.5):
        """
        Detect when normally correlated instruments diverge.
        These divergences often resolve back to normal — trading opportunity.
        """
        returns_df = self._align_returns(data_dict)
        symbols    = list(returns_df.columns)
        results    = {}

        for s1, s2 in combinations(symbols, 2):
            overall_corr = float(returns_df[s1].corr(returns_df[s2]))
            if abs(overall_corr) < 0.3:
                continue
            spread      = returns_df[s1].cumsum() - returns_df[s2].cumsum() * np.sign(overall_corr)
            spread_mean = spread.rolling(window * 5).mean()
            spread_std  = spread.rolling(window * 5).std()
            z_score     = (spread - spread_mean) / spread_std.replace(0, np.nan)
            z_score     = z_score.dropna()

            if len(z_score) < 100:
                continue
            extremes = z_score[z_score.abs() > threshold]
            if len(extremes) < 5:
                continue

            reversions = 0
            for idx in extremes.index:
                pos = z_score.index.get_loc(idx)
                if pos + window >= len(z_score):
                    continue
                if abs(float(z_score.iloc[pos + window])) < abs(float(z_score.iloc[pos])):
                    reversions += 1

            total = min(len(extremes), len(z_score) - window)
            results[f"{s1}/{s2}"] = {
                "normal_correlation":  round(overall_corr, 3),
                "current_z_score":     round(float(z_score.iloc[-1]), 2),
                "divergence_count":    len(extremes),
                "reversion_rate":      round(reversions / max(total, 1) * 100, 1),
                "currently_diverged":  abs(float(z_score.iloc[-1])) > threshold,
                "signal":              self._divergence_signal(float(z_score.iloc[-1]), overall_corr, s1, s2),
            }
        return results

    def _divergence_signal(self, z_score, corr, s1, s2):
        if abs(z_score) < 1.5:
            return "neutral"
        if corr > 0:
            return f"short {s1} / long {s2}" if z_score > 1.5 else f"long {s1} / short {s2}"
        else:
            return "short both or wait" if z_score > 1.5 else "long both or wait"

    def stat_arb_screening(self, data_dict, window=50):
        """Screen for statistical arbitrage opportunities."""
        returns_df   = self._align_returns(data_dict)
        opportunities = []

        for s1, s2 in combinations(returns_df.columns, 2):
            corr = float(returns_df[s1].corr(returns_df[s2]))
            if abs(corr) < 0.4:
                continue
            price_ratio = (returns_df[s1].cumsum()) / (returns_df[s2].cumsum() + 1e-10)
            ratio_mean  = price_ratio.rolling(window).mean()
            ratio_std   = price_ratio.rolling(window).std()
            z           = ((price_ratio - ratio_mean) / ratio_std.replace(0, np.nan)).dropna()
            if len(z) < 100:
                continue
            current_z = float(z.iloc[-1])

            # Half-life of mean reversion
            spread = price_ratio.dropna()
            lag    = spread.shift(1).dropna()
            spread_aligned = spread.iloc[1:]
            try:
                delta    = spread_aligned.values - lag.values[:len(spread_aligned)]
                lag_vals = lag.values[:len(spread_aligned)]
                beta     = np.polyfit(lag_vals, delta, 1)[0]
                half_life = -np.log(2) / beta if beta < 0 else float("inf")
            except Exception:
                half_life = float("inf")

            opportunities.append({
                "pair":             f"{s1}/{s2}",
                "correlation":      round(corr, 3),
                "current_z_score":  round(current_z, 2),
                "half_life_bars":   round(min(half_life, 999), 1),
                "signal_strength":  round(abs(current_z) * abs(corr), 2),
                "tradeable":        abs(current_z) > 1.5 and 0 < half_life < 100,
            })

        opportunities.sort(key=lambda x: x["signal_strength"], reverse=True)
        return opportunities[:10]

    # ── New Methods ───────────────────────────────────────────

    def dxy_proxy(self, data_dict, weights: dict = None):
        """
        Construct a synthetic DXY index from available USD pairs.
        Each pair's close price is weighted and combined to mimic USD strength.

        Returns: current level, recent trend, and trading filter recommendation.
        """
        if weights is None:
            weights = _DXY_WEIGHTS

        # Find which pairs are available
        available = {sym: w for sym, w in weights.items() if sym in data_dict}
        if len(available) < 3:
            return {"insufficient_data": True, "available_pairs": list(available.keys())}

        # Normalise each pair return series and apply weight
        aligned_returns = self._align_returns({s: data_dict[s] for s in available})
        dxy_returns = pd.Series(0.0, index=aligned_returns.index)
        for sym, w in available.items():
            if sym in aligned_returns.columns:
                dxy_returns += aligned_returns[sym] * w

        dxy_index   = (1 + dxy_returns).cumprod() * 100  # base = 100
        current_val = float(dxy_index.iloc[-1])
        ma20        = float(dxy_index.rolling(20).mean().iloc[-1])
        ma50        = float(dxy_index.rolling(50).mean().iloc[-1])
        trend_20    = dxy_index.pct_change(20).iloc[-1] * 100
        trend_5     = dxy_index.pct_change(5).iloc[-1] * 100

        # Strong trend filter: if DXY is strongly trending, USD-pair fade strategies underperform
        strong_trend = abs(trend_20) > 2.0
        trend_dir    = "up" if trend_20 > 0 else "down"

        return {
            "current_level":         round(current_val, 2),
            "ma20":                  round(ma20, 2),
            "ma50":                  round(ma50, 2),
            "trend_5bar_pct":        round(trend_5, 3),
            "trend_20bar_pct":       round(trend_20, 3),
            "trend_direction":       trend_dir,
            "strong_trend_detected": strong_trend,
            "above_ma20":            current_val > ma20,
            "above_ma50":            current_val > ma50,
            "pairs_used":            list(available.keys()),
            "filter_recommendation": (
                f"CAUTION: DXY strongly {'rising' if trend_dir == 'up' else 'falling'} "
                f"({trend_20:+.1f}% in 20 bars). Fade-USD strategies may underperform."
            ) if strong_trend else (
                "DXY trend is moderate — no special filter needed."
            ),
        }

    def risk_on_off_regime(self, data_dict, window: int = 20):
        """
        Detect the current risk-on / risk-off regime by tracking correlation
        between risk-on assets (NAS100, AUDUSD) and safe havens (XAUUSD, USDJPY).

        When risk-on and risk-off assets diverge in correlation structure,
        it signals a regime shift that can suppress or enhance certain strategies.
        """
        available_risk_on  = [s for s in _RISK_ON  if s in data_dict]
        available_risk_off = [s for s in _RISK_OFF if s in data_dict]

        if len(available_risk_on) < 1 or len(available_risk_off) < 1:
            return {
                "insufficient_data": True,
                "available_risk_on": available_risk_on,
                "available_risk_off": available_risk_off,
            }

        returns_df = self._align_returns(data_dict)

        # Build composite risk-on index (average of risk-on asset returns)
        risk_on_cols  = [s for s in available_risk_on  if s in returns_df.columns]
        risk_off_cols = [s for s in available_risk_off if s in returns_df.columns]

        # USDJPY is inverse risk-off (USD up = JPY down when risk-off)
        risk_off_returns = returns_df[risk_off_cols].copy()
        if "USDJPY" in risk_off_returns.columns:
            risk_off_returns["USDJPY"] = -risk_off_returns["USDJPY"]
        if "USDCHF" in risk_off_returns.columns:
            risk_off_returns["USDCHF"] = -risk_off_returns["USDCHF"]

        composite_on  = returns_df[risk_on_cols].mean(axis=1)
        composite_off = risk_off_returns.mean(axis=1)

        # In risk-on environments: risk-on assets rise, safe-havens fall → negative correlation
        # In risk-off: both diverge the other way
        rolling_corr  = composite_on.rolling(window).corr(composite_off)
        current_corr  = float(rolling_corr.iloc[-1]) if not rolling_corr.empty else 0.0
        mean_corr     = float(rolling_corr.mean())
        corr_zscore   = (current_corr - mean_corr) / max(float(rolling_corr.std()), 0.01)

        # Regime classification
        if corr_zscore > 1.5:
            regime = "risk_off_shift"
            description = "Correlation rising — possible shift to risk-off. Favour safe havens."
        elif corr_zscore < -1.5:
            regime = "risk_on_shift"
            description = "Correlation falling — possible shift to risk-on. Favour growth assets."
        elif current_corr > 0.3:
            regime = "risk_off"
            description = "Risk-off regime: safe havens and risk assets moving together (flight to safety)."
        elif current_corr < -0.3:
            regime = "risk_on"
            description = "Risk-on regime: equities rising, safe havens under pressure."
        else:
            regime = "neutral"
            description = "No clear risk regime — correlations within normal range."

        # Asset performance in current 20-bar window
        recent_performance = {}
        for sym in risk_on_cols + list(risk_off_cols):
            if sym in returns_df.columns:
                recent_ret = returns_df[sym].tail(window).sum() * 100
                recent_performance[sym] = round(float(recent_ret), 2)

        return {
            "regime":            regime,
            "description":       description,
            "current_correlation": round(current_corr, 3),
            "mean_correlation":  round(mean_corr, 3),
            "corr_z_score":      round(corr_zscore, 2),
            "regime_shift":      abs(corr_zscore) > 1.5,
            "window_bars":       window,
            "recent_performance_pct": recent_performance,
            "risk_on_assets":    risk_on_cols,
            "risk_off_assets":   list(risk_off_cols),
        }
