"""
Risk-Reward Optimizer & Position Sizing
- Backtest setups across a grid of SL/TP ATR multiples
- Walk-forward validation of R:R optimisation
- Breakeven trigger analysis
- Trailing stop analysis
- Position sizing from account balance and symbol info
- Regime-aware SL/TP adjustment (widens SL in high-volatility, narrows in compressed)
- Full strategy output dict matching the spec
"""
import numpy as np
import pandas as pd
import logging
from stats_utils import (
    full_backtest_metrics, sharpe_ratio, max_drawdown_r,
    profit_factor, expectancy_r, max_consecutive_losses,
    binomial_test, walk_forward_split,
)

logger = logging.getLogger(__name__)


# ── Position Sizing ───────────────────────────────────────────

def calculate_lot_size(account_balance: float, risk_pct: float,
                       sl_pips: float, symbol_info: dict | None,
                       pip_value_usd: float | None = None) -> float:
    """
    Calculate position size in lots.

    account_balance : USD account balance
    risk_pct        : percent of balance to risk (e.g. 1.0 = 1%)
    sl_pips         : stop loss distance in pips
    symbol_info     : dict from MT5 get_symbol_info(), or None
    pip_value_usd   : fallback pip value per standard lot (if symbol_info absent)

    Returns lot size rounded to broker minimum lot step.
    """
    risk_usd = account_balance * (risk_pct / 100.0)

    if symbol_info is not None:
        # pip value per standard lot = tick_value * (pip / tick_size)
        tick_size  = symbol_info.get("trade_tick_size", 0.0001)
        tick_value = symbol_info.get("trade_tick_value", 10.0)
        point      = symbol_info.get("point", 0.00001)
        # 1 pip = 10 points typically for 5-decimal brokers
        pip_size   = point * 10 if tick_size <= point * 2 else tick_size
        pip_val    = (pip_size / tick_size) * tick_value
        vol_min    = symbol_info.get("volume_min", 0.01)
        vol_step   = symbol_info.get("volume_step", 0.01)
        vol_max    = symbol_info.get("volume_max", 100.0)
    else:
        pip_val   = pip_value_usd or 10.0   # default: $10/pip per lot (EURUSD std)
        vol_min   = 0.01
        vol_step  = 0.01
        vol_max   = 100.0

    if sl_pips <= 0 or pip_val <= 0:
        return vol_min

    raw_lots  = risk_usd / (sl_pips * pip_val)
    # Round DOWN to nearest vol_step
    lots = max(vol_min, min(vol_max, round(raw_lots / vol_step) * vol_step))
    return round(lots, 2)


def atr_to_pips(atr_value: float, symbol_info: dict | None,
                pip_override: float | None = None) -> float:
    """Convert ATR (in price units) to pips."""
    if pip_override is not None:
        return atr_value / pip_override
    if symbol_info is not None:
        point = symbol_info.get("point", 0.00001)
        pip   = point * 10
        return atr_value / pip
    return atr_value / 0.0001   # default: EURUSD-like


# ── Core Backtesting Primitive ────────────────────────────────

def _backtest_entries(df: pd.DataFrame, entry_indices: list[int],
                      entry_direction: list[int],
                      sl_atr_mult: float, tp_atr_mult: float,
                      atr_col: str = "ATR",
                      max_bars_in_trade: int = 50) -> list[float]:
    """
    Simulate trade outcomes for a list of entry bars.

    entry_direction: +1 for long, -1 for short
    Returns a list of R-multiples (+tp_atr_mult for win, -1 for loss).
    """
    results = []
    for i, direction in zip(entry_indices, entry_direction):
        if i + 1 >= len(df):
            continue
        entry = df["Close"].iloc[i]
        atr   = df[atr_col].iloc[i]
        if pd.isna(atr) or atr <= 0:
            continue
        sl_dist = sl_atr_mult * atr
        tp_dist = tp_atr_mult * atr
        sl_hit  = False
        tp_hit  = False

        for j in range(i + 1, min(i + max_bars_in_trade + 1, len(df))):
            h = df["High"].iloc[j]
            l = df["Low"].iloc[j]
            if direction > 0:
                if l <= entry - sl_dist: sl_hit = True; break
                if h >= entry + tp_dist: tp_hit = True; break
            else:
                if h >= entry + sl_dist: sl_hit = True; break
                if l <= entry - tp_dist: tp_hit = True; break

        if tp_hit:
            results.append(tp_atr_mult)
        elif sl_hit:
            results.append(-1.0)
        # else: trade still open at max_bars — skip (conservative)
    return results


def _backtest_with_breakeven(df: pd.DataFrame, entry_indices: list[int],
                              entry_direction: list[int],
                              sl_atr_mult: float, tp_atr_mult: float,
                              be_trigger_r: float,
                              atr_col: str = "ATR",
                              max_bars: int = 50) -> list[float]:
    """
    Simulate trades with a breakeven rule:
    After price moves be_trigger_r × SL distance in our favour,
    move SL to entry (breakeven). Lose 0 instead of -1R on a pullback.
    """
    results = []
    for i, direction in zip(entry_indices, entry_direction):
        if i + 1 >= len(df):
            continue
        entry   = df["Close"].iloc[i]
        atr     = df[atr_col].iloc[i]
        if pd.isna(atr) or atr <= 0:
            continue
        sl_dist = sl_atr_mult * atr
        tp_dist = tp_atr_mult * atr
        be_move = be_trigger_r * sl_dist
        current_sl = entry - direction * sl_dist  # initial SL
        be_reached = False
        outcome    = None

        for j in range(i + 1, min(i + max_bars + 1, len(df))):
            h = df["High"].iloc[j]
            l = df["Low"].iloc[j]
            if direction > 0:
                if not be_reached and h >= entry + be_move:
                    current_sl  = entry
                    be_reached  = True
                if l <= current_sl:
                    outcome = 0.0 if be_reached else -1.0; break
                if h >= entry + tp_dist:
                    outcome = tp_atr_mult; break
            else:
                if not be_reached and l <= entry - be_move:
                    current_sl  = entry
                    be_reached  = True
                if h >= current_sl:
                    outcome = 0.0 if be_reached else -1.0; break
                if l <= entry - tp_dist:
                    outcome = tp_atr_mult; break

        if outcome is not None:
            results.append(outcome)
    return results


def _backtest_trailing_stop(df: pd.DataFrame, entry_indices: list[int],
                             entry_direction: list[int],
                             sl_atr_mult: float, trail_atr_mult: float,
                             atr_col: str = "ATR",
                             max_bars: int = 80) -> list[float]:
    """
    Trailing stop: SL follows at trail_atr_mult × ATR below the most
    favourable price seen. Initial SL = sl_atr_mult × ATR.
    """
    results = []
    for i, direction in zip(entry_indices, entry_direction):
        if i + 1 >= len(df):
            continue
        entry    = df["Close"].iloc[i]
        atr      = df[atr_col].iloc[i]
        if pd.isna(atr) or atr <= 0:
            continue
        sl_dist  = sl_atr_mult * atr
        trail    = trail_atr_mult * atr
        best_price  = entry
        current_sl  = entry - direction * sl_dist
        outcome_r   = None

        for j in range(i + 1, min(i + max_bars + 1, len(df))):
            h = df["High"].iloc[j]
            l = df["Low"].iloc[j]
            if direction > 0:
                if h > best_price:
                    best_price = h
                    current_sl = best_price - trail
                if l <= current_sl:
                    outcome_r = (current_sl - entry) / (sl_dist or 1); break
            else:
                if l < best_price:
                    best_price = l
                    current_sl = best_price + trail
                if h >= current_sl:
                    outcome_r = (entry - current_sl) / (sl_dist or 1); break

        if outcome_r is not None:
            results.append(outcome_r)
    return results


# ── R:R Optimizer ─────────────────────────────────────────────

class RiskManager:
    """
    Optimise risk-reward parameters for a given strategy's entry signals.
    """

    def __init__(self, config: dict = None):
        cfg = config or {}
        self.sl_multiples      = cfg.get("sl_atr_multiples", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5])
        self.rr_test_min       = cfg.get("rr_test_min", 0.5)
        self.rr_test_max       = cfg.get("rr_test_max", 5.0)
        self.rr_test_step      = cfg.get("rr_test_step", 0.25)
        self.be_levels         = [1.0, 1.5, 2.0]
        self.trail_multiples   = [1.0, 1.5, 2.0, 2.5]
        self.min_sample_size   = cfg.get("min_sample_size", 30)
        self.walk_forward_ratio = cfg.get("walk_forward_train_ratio", 0.70)

    def _tp_multiples(self) -> list[float]:
        r = []
        v = self.rr_test_min
        while v <= self.rr_test_max + 1e-9:
            r.append(round(v, 2))
            v += self.rr_test_step
        return r

    def optimize_rr(self, df: pd.DataFrame, entry_indices: list[int],
                    entry_direction: list[int],
                    atr_col: str = "ATR") -> dict:
        """
        Grid-search SL × TP multiples. Returns the top configurations
        ranked by expectancy, with all key metrics.
        """
        # Walk-forward split
        split_idx = int(len(entry_indices) * self.walk_forward_ratio)
        is_entries  = entry_indices[:split_idx]
        oos_entries = entry_indices[split_idx:]
        is_dirs     = entry_direction[:split_idx]
        oos_dirs    = entry_direction[split_idx:]

        results = []
        tp_multiples = self._tp_multiples()

        for sl_m in self.sl_multiples:
            for tp_m in tp_multiples:
                rr = round(tp_m / sl_m, 3)
                # In-sample
                is_trades = _backtest_entries(df, is_entries, is_dirs, sl_m, tp_m, atr_col)
                if len(is_trades) < self.min_sample_size:
                    continue
                is_metrics = full_backtest_metrics(is_trades)
                if is_metrics.get("insufficient_data"):
                    continue
                if not is_metrics.get("statistically_significant", False):
                    continue

                # Out-of-sample validation
                oos_trades  = _backtest_entries(df, oos_entries, oos_dirs, sl_m, tp_m, atr_col)
                oos_metrics = full_backtest_metrics(oos_trades) if len(oos_trades) >= 5 else {}

                results.append({
                    "sl_atr_mult":     sl_m,
                    "tp_atr_mult":     tp_m,
                    "risk_reward":     rr,
                    # In-sample
                    "is_win_rate":         is_metrics["win_rate"],
                    "is_expectancy_r":     is_metrics["expectancy_per_trade_r"],
                    "is_profit_factor":    is_metrics["profit_factor"],
                    "is_sharpe":           is_metrics["sharpe_ratio"],
                    "is_max_dd_r":         is_metrics["max_drawdown_r"],
                    "is_max_consec_losses": is_metrics["max_consecutive_losses"],
                    "is_sample_size":      is_metrics["sample_size"],
                    "is_p_value":          is_metrics["p_value"],
                    # Out-of-sample
                    "oos_win_rate":        oos_metrics.get("win_rate", None),
                    "oos_expectancy_r":    oos_metrics.get("expectancy_per_trade_r", None),
                    "oos_sample_size":     oos_metrics.get("sample_size", None),
                    "oos_significant":     oos_metrics.get("statistically_significant", False),
                })

        if not results:
            return {"no_valid_configurations": True}

        # Sort by OOS expectancy if available, else IS expectancy
        results.sort(
            key=lambda x: (x.get("oos_expectancy_r") or x["is_expectancy_r"]),
            reverse=True
        )
        return {
            "top_configurations": results[:10],
            "best":               results[0],
            "total_tested":       len(results),
        }

    def analyze_breakeven(self, df: pd.DataFrame, entry_indices: list[int],
                           entry_direction: list[int],
                           sl_atr_mult: float, tp_atr_mult: float,
                           atr_col: str = "ATR") -> dict:
        """
        Test moving SL to breakeven at different R thresholds.
        Returns which breakeven trigger maximises expectancy.
        """
        baseline = _backtest_entries(df, entry_indices, entry_direction,
                                      sl_atr_mult, tp_atr_mult, atr_col)
        baseline_exp = np.mean(baseline) if baseline else 0

        results = {
            "no_breakeven": {
                "expectancy_r":     round(baseline_exp, 4),
                "sample_size":      len(baseline),
                "win_rate":         round(sum(1 for t in baseline if t > 0) / max(len(baseline), 1) * 100, 1),
            }
        }
        for be_r in self.be_levels:
            trades = _backtest_with_breakeven(
                df, entry_indices, entry_direction,
                sl_atr_mult, tp_atr_mult, be_r, atr_col
            )
            if len(trades) < 10:
                continue
            exp = np.mean(trades)
            results[f"be_at_{be_r}R"] = {
                "be_trigger_r":   be_r,
                "expectancy_r":   round(exp, 4),
                "sample_size":    len(trades),
                "win_rate":       round(sum(1 for t in trades if t > 0) / max(len(trades), 1) * 100, 1),
                "breakeven_pct":  round(sum(1 for t in trades if t == 0) / max(len(trades), 1) * 100, 1),
                "improvement_vs_no_be": round(exp - baseline_exp, 4),
            }

        # Find best breakeven level
        best_key = max(results, key=lambda k: results[k]["expectancy_r"])
        return {"configurations": results, "best_trigger": best_key}

    def analyze_trailing_stop(self, df: pd.DataFrame, entry_indices: list[int],
                               entry_direction: list[int],
                               sl_atr_mult: float, tp_atr_mult: float,
                               atr_col: str = "ATR") -> dict:
        """
        Compare fixed TP vs trailing stop at different ATR multiples.
        """
        fixed_trades = _backtest_entries(df, entry_indices, entry_direction,
                                          sl_atr_mult, tp_atr_mult, atr_col)
        fixed_exp    = np.mean(fixed_trades) if fixed_trades else 0

        results = {
            "fixed_tp": {
                "tp_atr_mult":  tp_atr_mult,
                "expectancy_r": round(fixed_exp, 4),
                "sample_size":  len(fixed_trades),
                "win_rate":     round(sum(1 for t in fixed_trades if t > 0) / max(len(fixed_trades), 1) * 100, 1),
            }
        }
        for trail_m in self.trail_multiples:
            trades = _backtest_trailing_stop(df, entry_indices, entry_direction,
                                              sl_atr_mult, trail_m, atr_col)
            if len(trades) < 10:
                continue
            exp = np.mean(trades)
            results[f"trail_{trail_m}atr"] = {
                "trail_atr_mult": trail_m,
                "expectancy_r":   round(exp, 4),
                "sample_size":    len(trades),
                "avg_r_per_trade": round(exp, 4),
                "vs_fixed_tp":    round(exp - fixed_exp, 4),
            }

        best_key = max(results, key=lambda k: results[k]["expectancy_r"])
        return {"configurations": results, "best_approach": best_key}

    def full_strategy_report(
        self,
        strategy_name: str,
        entry_conditions: str,
        direction: str,
        df: pd.DataFrame,
        entry_indices: list[int],
        entry_direction: list[int],
        symbol: str,
        atr_col: str = "ATR",
        account_balance: float = 10000.0,
        risk_pct: float = 1.0,
        symbol_info: dict | None = None,
        avg_trades_per_week: float | None = None,
        regime: dict | None = None,
    ) -> dict:
        """
        Full risk-reward analysis for a strategy. Returns the canonical
        output dict matching the spec in the build instructions.
        """
        if len(entry_indices) < self.min_sample_size:
            return {
                "strategy_name": strategy_name,
                "symbol": symbol,
                "insufficient_data": True,
                "sample_size": len(entry_indices),
            }

        # Compute current ATR
        current_atr = float(df[atr_col].iloc[-1]) if atr_col in df.columns else None

        # Optimise R:R
        rr_result = self.optimize_rr(df, entry_indices, entry_direction, atr_col)
        if rr_result.get("no_valid_configurations"):
            return {
                "strategy_name": strategy_name,
                "symbol": symbol,
                "no_valid_rr": True,
                "sample_size": len(entry_indices),
            }

        best = rr_result["best"]
        sl_m  = best["sl_atr_mult"]
        tp_m  = best["tp_atr_mult"]
        rr    = best["risk_reward"]

        # Apply regime-aware adjustments on top of the optimised multiples
        sl_adj = regime.get("sl_multiplier_adjust", 1.0) if regime else 1.0
        tp_adj = regime.get("tp_multiplier_adjust", 1.0) if regime else 1.0
        sl_m_adj = round(sl_m * sl_adj, 3)
        tp_m_adj = round(tp_m * tp_adj, 3)

        # Compute pips from ATR using regime-adjusted multiples
        sl_pips = atr_to_pips(sl_m_adj * (current_atr or 0), symbol_info) if current_atr else None
        tp_pips = atr_to_pips(tp_m_adj * (current_atr or 0), symbol_info) if current_atr else None

        # Lot size
        lot_size = None
        if sl_pips and sl_pips > 0:
            lot_size = calculate_lot_size(account_balance, risk_pct, sl_pips, symbol_info)

        # Breakeven analysis
        be_result   = self.analyze_breakeven(df, entry_indices, entry_direction, sl_m, tp_m, atr_col)
        best_be     = be_result.get("best_trigger", "no_breakeven")

        # Trailing stop analysis
        trail_result = self.analyze_trailing_stop(df, entry_indices, entry_direction, sl_m, tp_m, atr_col)
        best_trail   = trail_result.get("best_approach", "fixed_tp")

        # Full backtest on all data
        all_trades = _backtest_entries(df, entry_indices, entry_direction, sl_m, tp_m, atr_col)
        all_metrics = full_backtest_metrics(all_trades)

        win_rate   = all_metrics.get("win_rate", 0)
        exp_r      = all_metrics.get("expectancy_per_trade_r", 0)
        sharpe     = all_metrics.get("sharpe_ratio", 0)
        pf         = all_metrics.get("profit_factor", 0)
        max_dd     = all_metrics.get("max_drawdown_r", 0)
        max_cl     = all_metrics.get("max_consecutive_losses", 0)
        sig        = all_metrics.get("statistically_significant", False)
        pvalue     = all_metrics.get("p_value", 1.0)

        return {
            "strategy_name":           f"{strategy_name} — {symbol}",
            "symbol":                  symbol,
            "entry_conditions":        entry_conditions,
            "direction":               direction,
            # Risk parameters (regime-adjusted)
            "sl_atr_multiplier":       sl_m_adj,
            "tp_atr_multiplier":       tp_m_adj,
            "sl_atr_multiplier_base":  sl_m,
            "sl_regime_adjustment":    sl_adj,
            "sl_pips":                 round(sl_pips, 1) if sl_pips else None,
            "tp_pips":                 round(tp_pips, 1) if tp_pips else None,
            "sl_price_distance":       round(sl_m_adj * current_atr, 5) if current_atr else None,
            "tp_price_distance":       round(tp_m_adj * current_atr, 5) if current_atr else None,
            # Regime context
            "regime":                  regime.get("regime") if regime else None,
            "vol_regime":              regime.get("vol_regime") if regime else None,
            # Performance
            "risk_reward":             rr,
            "win_rate":                win_rate,
            "expectancy_per_trade_R":  round(exp_r, 4),
            "profit_factor":           pf,
            "max_consecutive_losses":  max_cl,
            "max_drawdown_R":          max_dd,
            "sharpe_ratio":            sharpe,
            # Sizing
            "recommended_risk_pct":    risk_pct,
            "lot_size_for_{:.0f}k_account".format(account_balance / 1000): lot_size,
            "account_balance":         account_balance,
            # Trade management
            "breakeven_move_to_entry_at": best_be,
            "trailing_stop_approach":  best_trail,
            # Validity
            "sample_size":             len(all_trades),
            "avg_trades_per_week":     avg_trades_per_week,
            "statistical_significance": sig,
            "p_value":                 round(pvalue, 4),
            # Walk-forward
            "oos_win_rate":            best.get("oos_win_rate"),
            "oos_expectancy_r":        best.get("oos_expectancy_r"),
            # Raw optimization details
            "rr_optimization":         rr_result,
            "breakeven_analysis":      be_result,
            "trailing_stop_analysis":  trail_result,
        }
