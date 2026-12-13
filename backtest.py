"""
Backtest Engine
===============
Downloads historical data from MT5 (or uses Parquet cache) and replays
all signal detectors bar-by-bar.

For every historical H1 bar it asks: "which conditions were active at this
close?" — then simulates the resulting trade and records the R-multiple.

Aggregates win rates per:
  - individual detector
  - every 2-way and 3-way combination of detectors

The results are saved to output/backtest_results.json which the live signal
generator reads to show you MEASURED joint win rates instead of averages.

Usage
-----
    python backtest.py                        # all instruments, 3 years
    python backtest.py --symbol EURUSD        # single symbol
    python backtest.py --years 5              # more history
    python backtest.py --sl 1.5 --tp 2.0     # custom SL/TP ATR multiples
    python backtest.py --grid                 # grid-search best SL/TP combo
    python backtest.py --symbol EURUSD --grid --years 5
"""

import argparse
import json
import logging
import sys
import time
import warnings
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

UTC = timezone.utc
logger = logging.getLogger(__name__)


# ── Helpers (duplicated to keep backtest.py standalone) ───────

def _rolling_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"]  - df["Close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta    = close.diff()
    gain     = delta.clip(lower=0).rolling(period).mean()
    loss     = (-delta).clip(lower=0).rolling(period).mean()
    rs       = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _binomial_pvalue(wins: int, total: int, null_p: float = 0.5) -> float:
    if total < 1:
        return 1.0
    try:
        from scipy import stats
        return float(stats.binomtest(wins, total, null_p, alternative="two-sided").pvalue)
    except Exception:
        return 1.0


def _max_drawdown_r(outcomes: list) -> float:
    if len(outcomes) < 2:
        return 0.0
    equity = np.cumsum([0.0] + list(outcomes))
    peak   = np.maximum.accumulate(equity)
    return float(np.max(peak - equity))


def _profit_factor(outcomes: list) -> float:
    gains  = sum(r for r in outcomes if r > 0)
    losses = sum(abs(r) for r in outcomes if r < 0)
    if losses == 0:
        return float("inf") if gains > 0 else 1.0
    return round(gains / losses, 3)


# ── Condition Scanner ──────────────────────────────────────────

# Maps short internal names to SignalDetector methods.
# We import lazily so this file can be inspected without all deps loaded.
_DETECTOR_MAP: list[tuple[str, str]] = [
    # ── Existing detectors ─────────────────────────────────────
    ("weekly_hl_day",        "weekly_high_low_day"),
    ("session_continuation", "session_continuation"),
    ("rsi_extreme",          "rsi_extreme"),
    ("ema_bounce",           "ema_bounce"),
    ("candle_streak",        "candle_streak_reversal"),
    ("ema_deviation",        "deviation_from_ema"),
    ("atr_exhaustion",       "atr_exhaustion"),
    # ── Liquidity sweep / price-action detectors ───────────────
    ("asian_session_sweep",  "asian_session_sweep"),
    ("prev_day_hl_sweep",    "prev_day_hl_sweep"),
    ("london_open_reversal", "london_open_reversal"),
    ("fair_value_gap",       "fair_value_gap"),
    ("swing_liq_sweep",      "swing_liquidity_sweep"),
]


def _get_detectors():
    from signal_generator import SignalDetector
    return [(name, getattr(SignalDetector, method)) for name, method in _DETECTOR_MAP]


def scan_bar(df_slice: pd.DataFrame, analysis: dict) -> list[dict]:
    """
    Run every detector on a single bar (df_slice already trimmed to that bar).
    Returns a list of active condition dicts:
        {name, direction, win_rate, sample_size, p_value, factor}
    """
    if len(df_slice) < 50:
        return []

    results = []
    for name, detector in _get_detectors():
        try:
            r = detector(df_slice, analysis)
            if r is not None:
                results.append({
                    "name":        name,
                    "direction":   r["direction"],
                    "factor":      r.get("factor", name),
                    "win_rate":    r.get("win_rate", 50.0),
                    "sample_size": r.get("sample_size", 0),
                    "p_value":     r.get("p_value", 1.0),
                })
        except Exception:
            pass
    return results


# ── Trade Simulator ────────────────────────────────────────────

def simulate_trade(
    df: pd.DataFrame,
    entry_bar: int,
    direction: str,
    sl_mult: float,
    tp_mult: float,
    max_bars: int = 72,
) -> float | None:
    """
    Simulate a trade entered at close of entry_bar.
    Scans forward until SL or TP is hit.
    Returns R-multiple (+tp_mult for win, -1.0 for loss, None for timeout).
    """
    if entry_bar + 1 >= len(df):
        return None

    atr_series = _rolling_atr(df)
    atr        = float(atr_series.iloc[entry_bar])
    if atr <= 0 or np.isnan(atr):
        return None

    entry   = float(df["Close"].iloc[entry_bar])
    sl_dist = sl_mult * atr
    tp_dist = tp_mult * atr

    if direction == "long":
        sl_price = entry - sl_dist
        tp_price = entry + tp_dist
    else:
        sl_price = entry + sl_dist
        tp_price = entry - tp_dist

    end = min(entry_bar + max_bars + 1, len(df))
    for j in range(entry_bar + 1, end):
        h = float(df["High"].iloc[j])
        lo = float(df["Low"].iloc[j])
        if direction == "long":
            if lo  <= sl_price: return -1.0
            if h   >= tp_price: return tp_mult
        else:
            if h   >= sl_price: return -1.0
            if lo  <= tp_price: return tp_mult

    return None  # timeout — not counted


# ── Core Engine ────────────────────────────────────────────────

class BacktestEngine:
    """
    For one symbol:
      1. Scan every H1 bar for active conditions.
      2. Simulate the resulting trade.
      3. Aggregate: overall, per-detector, per 2/3-way combination.
      4. Walk-forward: split 70/30, compare IS vs OOS win rates.
      5. Optional grid search over SL × TP multiples.
    """

    SL_GRID = [0.75, 1.0, 1.25, 1.5, 2.0]
    TP_GRID = [1.0,  1.5, 2.0,  2.5, 3.0]

    def __init__(
        self,
        sl_mult:            float = 1.5,
        tp_mult:            float = 2.0,
        grid_search:        bool  = False,
        walk_forward_ratio: float = 0.70,
        min_combo_samples:  int   = 15,
        max_bars_in_trade:  int   = 72,
    ):
        self.sl_mult           = sl_mult
        self.tp_mult           = tp_mult
        self.grid_search       = grid_search
        self.wf_ratio          = walk_forward_ratio
        self.min_combo_samples = min_combo_samples
        self.max_bars          = max_bars_in_trade

    # ── Public entry point ─────────────────────────────────────

    def run(self, symbol: str, df: pd.DataFrame, analysis: dict) -> dict:
        if df is None or len(df) < 200:
            n = len(df) if df is not None else 0
            logger.warning(f"{symbol}: only {n} bars — skipping")
            return {"symbol": symbol, "error": "insufficient_data", "bars": n}

        split    = int(len(df) * self.wf_ratio)
        df_train = df.iloc[:split]
        df_test  = df.iloc[split:]

        logger.info(
            f"  {symbol}: {len(df)} bars | "
            f"IS {df_train.index[0].date()} → {df_train.index[-1].date()} | "
            f"OOS {df_test.index[0].date()} → {df_test.index[-1].date()}"
        )

        # Primary backtest on full data
        primary = self._run_pass(df, analysis, self.sl_mult, self.tp_mult)

        # Walk-forward IS / OOS
        is_pass  = self._run_pass(df_train, analysis, self.sl_mult, self.tp_mult)
        oos_pass = self._run_pass(df_test,  analysis, self.sl_mult, self.tp_mult)

        is_wr   = is_pass["overall"]["win_rate"]
        oos_wr  = oos_pass["overall"]["win_rate"]
        decay   = round((is_wr - oos_wr) / max(is_wr, 1) * 100, 1) if is_wr > 0 else 0.0

        walk_forward = {
            "train_bars":         len(df_train),
            "test_bars":          len(df_test),
            "is_win_rate":        is_wr,
            "oos_win_rate":       oos_wr,
            "is_expectancy":      is_pass["overall"]["expectancy"],
            "oos_expectancy":     oos_pass["overall"]["expectancy"],
            "win_rate_decay_pct": decay,
            "verdict":            (
                "ROBUST"   if decay < 10 else
                "MODERATE" if decay < 25 else
                "FRAGILE"
            ),
        }

        # Optional grid search
        grid = self._grid_search(df, analysis) if self.grid_search else {}

        return {
            "symbol":        symbol,
            "bars":          len(df),
            "period_start":  str(df.index[0].date()),
            "period_end":    str(df.index[-1].date()),
            "sl_mult":       self.sl_mult,
            "tp_mult":       self.tp_mult,
            "primary":       primary,
            "walk_forward":  walk_forward,
            "grid_search":   grid,
            "generated_at":  datetime.now(UTC).isoformat(),
        }

    # ── Single pass: scan + simulate + aggregate ───────────────

    def _run_pass(
        self, df: pd.DataFrame, analysis: dict,
        sl_m: float, tp_m: float,
    ) -> dict:
        signal_bars, bars_tried = self._collect_signals(df, analysis, sl_m, tp_m)
        if not signal_bars:
            return {
                "total_signals":  0,
                "bars_tried":     bars_tried,
                "bars_scanned":   max(0, len(df) - 51),
                "overall":        {"win_rate": 0, "expectancy": 0,
                                   "total_signals": 0, "significant": False},
                "by_condition":   {},
                "by_combination": {},
                "best_condition":  None,
                "best_combination": None,
            }
        return self._aggregate(signal_bars, bars_tried, len(df))

    def _collect_signals(
        self, df: pd.DataFrame, analysis: dict,
        sl_m: float, tp_m: float,
    ) -> list[dict]:
        """Scan every bar; simulate outcome; return list of signal records."""
        records    = []
        bars_tried = 0
        for i in range(50, len(df) - 1):
            df_slice = df.iloc[:i + 1]
            conds    = scan_bar(df_slice, analysis)
            if not conds:
                continue

            bars_tried += 1
            long_c  = [c for c in conds if c["direction"] == "long"]
            short_c = [c for c in conds if c["direction"] == "short"]

            if len(long_c) >= len(short_c) and long_c:
                direction    = "long"
                active_conds = long_c
            elif short_c:
                direction    = "short"
                active_conds = short_c
            else:
                continue

            outcome = simulate_trade(df, i, direction, sl_m, tp_m, self.max_bars)
            if outcome is None:
                continue

            records.append({
                "bar_idx":    i,
                "timestamp":  str(df.index[i]),
                "direction":  direction,
                "outcome_r":  outcome,
                "win":        outcome > 0,
                "conditions": [c["name"] for c in active_conds],
                "cond_details": active_conds,
                "n_conds":    len(active_conds),
            })
        return records, bars_tried

    # ── Aggregation ────────────────────────────────────────────

    def _aggregate(self, signal_bars: list[dict],
                   bars_tried: int = 0, bars_scanned: int = 0) -> dict:
        total    = len(signal_bars)
        wins     = sum(1 for s in signal_bars if s["win"])
        outcomes = [s["outcome_r"] for s in signal_bars]
        wr       = round(wins / total * 100, 1) if total > 0 else 0.0
        exp      = round(float(np.mean(outcomes)), 4) if outcomes else 0.0
        pv       = _binomial_pvalue(wins, total)

        overall = {
            "total_signals":  total,
            "wins":           wins,
            "win_rate":       wr,
            "expectancy":     exp,
            "profit_factor":  _profit_factor(outcomes),
            "max_drawdown_r": round(_max_drawdown_r(outcomes), 2),
            "p_value":        round(pv, 4),
            "significant":    pv < 0.05,
        }

        # ── Per detector ──────────────────────────────────────
        all_names = sorted({n for s in signal_bars for n in s["conditions"]})
        by_condition: dict = {}

        for name in all_names:
            matching = [s for s in signal_bars if name in s["conditions"]]
            if len(matching) < 5:
                continue
            m_wins = sum(1 for s in matching if s["win"])
            m_out  = [s["outcome_r"] for s in matching]
            m_wr   = round(m_wins / len(matching) * 100, 1)
            m_pv   = _binomial_pvalue(m_wins, len(matching))
            by_condition[name] = {
                "signals":     len(matching),
                "win_rate":    m_wr,
                "expectancy":  round(float(np.mean(m_out)), 4),
                "profit_factor": _profit_factor(m_out),
                "max_drawdown_r": round(_max_drawdown_r(m_out), 2),
                "p_value":     round(m_pv, 4),
                "significant": m_pv < 0.05,
            }

        # ── Per combination (2-way and 3-way) ─────────────────
        by_combination: dict = {}

        for r in [2, 3]:
            for combo in combinations(all_names, r):
                key      = "+".join(combo)
                matching = [s for s in signal_bars
                            if all(c in s["conditions"] for c in combo)]
                if len(matching) < self.min_combo_samples:
                    continue
                c_wins = sum(1 for s in matching if s["win"])
                c_out  = [s["outcome_r"] for s in matching]
                c_wr   = round(c_wins / len(matching) * 100, 1)
                c_pv   = _binomial_pvalue(c_wins, len(matching))
                by_combination[key] = {
                    "conditions":    list(combo),
                    "signals":       len(matching),
                    "win_rate":      c_wr,
                    "expectancy":    round(float(np.mean(c_out)), 4),
                    "profit_factor": _profit_factor(c_out),
                    "max_drawdown_r": round(_max_drawdown_r(c_out), 2),
                    "p_value":       round(c_pv, 4),
                    "significant":   c_pv < 0.05,
                }

        # Sort by expectancy descending
        by_combination = dict(
            sorted(by_combination.items(),
                   key=lambda x: x[1]["expectancy"], reverse=True)
        )

        # Best picks
        best_cond  = (
            max(by_condition.items(), key=lambda x: x[1]["expectancy"])[0]
            if by_condition else None
        )
        best_combo = next(
            (k for k, v in by_combination.items()
             if v["signals"] >= self.min_combo_samples and v["significant"]),
            None
        )

        return {
            "total_signals":    total,
            "bars_tried":       bars_tried,
            "bars_scanned":     max(0, bars_scanned - 51),
            "overall":          overall,
            "by_condition":     by_condition,
            "by_combination":   by_combination,
            "best_condition":   best_cond,
            "best_combination": best_combo,
            "_signal_bars":     signal_bars,   # raw list for ML weight learner
        }

    # ── Grid search ────────────────────────────────────────────

    def _grid_search(self, df: pd.DataFrame, analysis: dict) -> dict:
        rows = []
        for sl in self.SL_GRID:
            for tp in self.TP_GRID:
                pass_data = self._run_pass(df, analysis, sl, tp)
                ov        = pass_data.get("overall", {})
                n         = ov.get("total_signals", 0)
                if n < 20:
                    continue
                rows.append({
                    "sl_mult":     sl,
                    "tp_mult":     tp,
                    "rr":          round(tp / sl, 2),
                    "win_rate":    ov.get("win_rate", 0),
                    "expectancy":  ov.get("expectancy", 0),
                    "signals":     n,
                    "p_value":     ov.get("p_value", 1.0),
                    "significant": ov.get("significant", False),
                })

        rows.sort(key=lambda x: x["expectancy"], reverse=True)
        return {
            "tested":   len(rows),
            "all":      rows,
            "best":     rows[0] if rows else None,
            "best_70pct": next(
                (r for r in rows if r["win_rate"] >= 70 and r["significant"]), None
            ),
        }


# ── Backtest Runner ────────────────────────────────────────────

class BacktestRunner:
    """
    Orchestrates the full run: load data → run analysis → backtest → report.
    """

    def __init__(
        self,
        years:       float = 3.0,
        sl_mult:     float = 1.5,
        tp_mult:     float = 2.0,
        grid_search: bool  = False,
        max_history: bool  = False,
    ):
        import config as cfg
        from data_fetcher import DataFetcher

        mt5_config = cfg.MT5_CONFIG if cfg.MT5_CONFIG.get("login") else None
        self.fetcher = DataFetcher(
            mt5_config=mt5_config,
            cache_dir=cfg.DATA["cache_dir"],
            symbol_map=cfg.SYMBOL_MAP,
        )
        self.engine      = BacktestEngine(
            sl_mult=sl_mult, tp_mult=tp_mult, grid_search=grid_search
        )
        self.years       = years
        self.max_history = max_history
        self.cfg         = cfg

    def run(self, symbols: list[str]) -> dict:
        from agent import AnalysisEngine
        analysis_engine = AnalysisEngine()

        all_results:  dict = {}
        summary_rows: list = []
        run_start     = time.time()

        _sep = "─" * 60

        for symbol in symbols:
            sym_start = time.time()
            print(f"\n{_sep}")
            print(f"  {symbol}")
            print(_sep)

            # Load multi-timeframe data
            data: dict = {}
            for tf in ["M15", "H1", "H4", "D1"]:
                try:
                    if self.max_history and tf == "H1":
                        df = self.fetcher.get_max_data(symbol, tf)
                    else:
                        df = self.fetcher.get_data(symbol, tf, years=self.years)
                    if df is not None and len(df) > 0:
                        data[tf] = df
                        date_str = (f"{df.index[0].date()} → {df.index[-1].date()}"
                                    if self.max_history and tf == "H1" else "")
                        print(f"  [{tf}] {len(df):,} bars  {date_str}")
                except Exception as e:
                    logger.warning(f"  {symbol}/{tf}: {e}")
                    data[tf] = None

            df_h1 = data.get("H1")
            if df_h1 is None or len(df_h1) < 200:
                print(f"  SKIPPED — insufficient H1 data")
                continue

            # Run full analysis to get statistical parameters
            # (used by the detectors for pre-computed stats like EMA bounce %)
            print(f"  Running analysis for {symbol}...")
            try:
                analysis = analysis_engine.run_full_analysis(symbol, data)
            except Exception as e:
                logger.error(f"  {symbol} analysis error: {e}")
                analysis = {}

            # Run backtest
            result = self.engine.run(symbol, df_h1, analysis)
            elapsed_sym = round(time.time() - sym_start, 1)
            result["elapsed_seconds"] = elapsed_sym
            all_results[symbol] = result

            # Print per-symbol detail
            self._print_symbol(symbol, result)
            primary = result.get("primary", {})
            print(
                f"\n  Bars scanned: {primary.get('bars_scanned', 0):,}  |  "
                f"Bars with signal: {primary.get('bars_tried', 0):,}  |  "
                f"Trades simulated: {primary.get('total_signals', 0):,}  |  "
                f"Elapsed: {elapsed_sym}s"
            )

            # Row for final summary table
            ov  = result.get("primary", {}).get("overall", {})
            wf  = result.get("walk_forward", {})
            summary_rows.append({
                "symbol":        symbol,
                "bars":          result.get("bars", 0),
                "bars_scanned":  primary.get("bars_scanned", 0),
                "bars_tried":    primary.get("bars_tried", 0),
                "signals":       ov.get("total_signals", 0),
                "win_rate":      ov.get("win_rate", 0),
                "expectancy":    ov.get("expectancy", 0),
                "p_value":       ov.get("p_value", 1.0),
                "significant":   ov.get("significant", False),
                "oos_wr":        wf.get("oos_win_rate", 0),
                "verdict":       wf.get("verdict", "—"),
                "best_combo":    result.get("primary", {}).get("best_combination") or "—",
                "elapsed_s":     elapsed_sym,
            })

        total_elapsed = round(time.time() - run_start, 1)
        run_meta = {
            "generated_at":     datetime.now(UTC).isoformat(),
            "max_history_mode": self.max_history,
            "sl_mult":          self.engine.sl_mult,
            "tp_mult":          self.engine.tp_mult,
            "symbols_tested":   len(all_results),
            "total_bars":       sum(r.get("bars", 0) for r in all_results.values()),
            "total_trials":     sum(
                r.get("primary", {}).get("bars_tried", 0) for r in all_results.values()
            ),
            "total_signals":    sum(
                r.get("primary", {}).get("total_signals", 0) for r in all_results.values()
            ),
            "total_combinations_tested": sum(
                len(r.get("primary", {}).get("by_combination", {}))
                for r in all_results.values()
            ),
            "elapsed_seconds":  total_elapsed,
        }
        all_results["_meta"] = run_meta

        self._print_summary_table(summary_rows)
        print(
            f"\n  Total: {run_meta['symbols_tested']} symbols | "
            f"{run_meta['total_bars']:,} bars | "
            f"{run_meta['total_trials']:,} signal bars | "
            f"{run_meta['total_signals']:,} trades simulated | "
            f"{run_meta['total_combinations_tested']:,} combos | "
            f"{total_elapsed}s"
        )
        self._save(all_results)
        return all_results

    # ── Console output ─────────────────────────────────────────

    def _print_symbol(self, symbol: str, result: dict):
        primary = result.get("primary", {})
        overall = primary.get("overall", {})
        wf      = result.get("walk_forward", {})
        grid    = result.get("grid_search", {})

        print(f"\n  Overall ({result.get('period_start')} → {result.get('period_end')})")
        print(
            f"    Signals: {overall.get('total_signals', 0):4d}  |  "
            f"WR: {overall.get('win_rate', 0):5.1f}%  |  "
            f"E: {overall.get('expectancy', 0):+.3f}R  |  "
            f"PF: {overall.get('profit_factor', 0):.2f}  |  "
            f"MaxDD: {overall.get('max_drawdown_r', 0):.1f}R  |  "
            f"p={overall.get('p_value', 1.0):.3f}"
            + ("  *" if overall.get("significant") else "")
        )

        print(
            f"\n  Walk-forward  →  "
            f"IS: {wf.get('is_win_rate', 0):.1f}%  "
            f"OOS: {wf.get('oos_win_rate', 0):.1f}%  "
            f"(decay {wf.get('win_rate_decay_pct', 0):+.1f}%)  "
            f"[{wf.get('verdict', '?')}]"
        )

        # Top 5 individual conditions
        by_cond = primary.get("by_condition", {})
        if by_cond:
            print(f"\n  Conditions (sorted by expectancy):")
            top = sorted(by_cond.items(), key=lambda x: x[1]["expectancy"], reverse=True)
            for name, s in top[:5]:
                sig = " *" if s.get("significant") else ""
                print(
                    f"    {name:25s}  WR={s['win_rate']:5.1f}%  "
                    f"n={s['signals']:4d}  E={s['expectancy']:+.3f}R  "
                    f"p={s['p_value']:.3f}{sig}"
                )

        # Combinations that clear the 70% bar
        by_combo = primary.get("by_combination", {})
        elite = [
            (k, v) for k, v in by_combo.items()
            if v["win_rate"] >= 70 and v["signals"] >= 15 and v.get("significant")
        ]
        if elite:
            print(f"\n  QUALITY SETUPS  (WR >= 70%, n >= 15, p < 0.05):")
            for combo, s in elite[:8]:
                print(
                    f"    {combo:40s}  WR={s['win_rate']:5.1f}%  "
                    f"n={s['signals']:4d}  E={s['expectancy']:+.3f}R  "
                    f"p={s['p_value']:.3f}  *"
                )
        else:
            print(f"\n  No combinations reached 70% WR with >= 15 samples (p < 0.05).")

        # Grid search best
        if grid and grid.get("best"):
            b = grid["best"]
            print(
                f"\n  Grid search best:  "
                f"SL={b['sl_mult']}×ATR  TP={b['tp_mult']}×ATR  "
                f"R:R={b['rr']}  →  WR={b['win_rate']:.1f}%  E={b['expectancy']:+.3f}R"
            )
            b70 = grid.get("best_70pct")
            if b70 and b70 != b:
                print(
                    f"  Best 70%+ setup:   "
                    f"SL={b70['sl_mult']}×ATR  TP={b70['tp_mult']}×ATR  "
                    f"R:R={b70['rr']}  →  WR={b70['win_rate']:.1f}%  "
                    f"n={b70['signals']}  *"
                )

    def _print_summary_table(self, rows: list):
        if not rows:
            return
        W = 118
        print(f"\n{'═' * W}")
        print(f"  BACKTEST SUMMARY")
        print(f"{'═' * W}")
        hdr = (
            f"  {'Symbol':10s}  {'Bars':>8s}  {'Trials':>7s}  {'Trades':>7s}  "
            f"{'WR':>6s}  {'E/trade':>8s}  {'OOS_WR':>7s}  {'p-val':>6s}  "
            f"{'Sig':>3s}  {'WF':>8s}  Best Combination"
        )
        print(hdr)
        print(f"  {'─' * (W - 2)}")
        for r in sorted(rows, key=lambda x: x["expectancy"], reverse=True):
            sig   = " * " if r["significant"] else "   "
            combo = (r["best_combo"] or "—")[:28]
            print(
                f"  {r['symbol']:10s}  {r['bars']:8,d}  {r['bars_tried']:7,d}  "
                f"{r['signals']:7,d}  {r['win_rate']:5.1f}%  "
                f"{r['expectancy']:+8.3f}R  {r['oos_wr']:6.1f}%  "
                f"{r['p_value']:6.3f} {sig} {r['verdict']:8s}  {combo}"
            )
        print(f"{'═' * W}\n")

    # ── Persistence ────────────────────────────────────────────

    def _save(self, results: dict):
        out_dir = Path("output")
        out_dir.mkdir(exist_ok=True)

        # Full results — strip raw _signal_bars before serialising (kept in-memory for ML)
        import copy
        serialisable = copy.deepcopy(results)
        for sym_data in serialisable.values():
            if isinstance(sym_data, dict):
                primary = sym_data.get("primary", {})
                primary.pop("_signal_bars", None)

        full_path = out_dir / "backtest_results.json"
        with open(full_path, "w") as f:
            json.dump(serialisable, f, indent=2, default=str)
        print(f"Full results  → {full_path}")

        # Condensed combination lookup — this is what the live signal
        # generator reads via MultiConditionBacktester.lookup_joint_win_rate()
        combo_lookup: dict = {}
        for symbol, res in results.items():
            by_combo = res.get("primary", {}).get("by_combination", {})
            combo_lookup[symbol] = {
                combo: {
                    "win_rate":    v["win_rate"],
                    "sample_size": v["signals"],
                    "expectancy":  v["expectancy"],
                    "p_value":     v["p_value"],
                    "significant": v["significant"],
                    "conditions":  v["conditions"],
                }
                for combo, v in by_combo.items()
                if v["signals"] >= 15
            }

        combo_path = out_dir / "combination_win_rates.json"
        with open(combo_path, "w") as f:
            json.dump(combo_lookup, f, indent=2)
        print(f"Combo lookup  → {combo_path}")

        # Human-readable quality summary: only 70%+ setups
        quality: dict = {}
        for symbol, res in results.items():
            by_combo = res.get("primary", {}).get("by_combination", {})
            elite = {
                combo: v for combo, v in by_combo.items()
                if v["win_rate"] >= 70 and v["signals"] >= 15 and v.get("significant")
            }
            if elite:
                quality[symbol] = {
                    "count":  len(elite),
                    "setups": elite,
                    "best":   max(elite.items(), key=lambda x: x[1]["expectancy"]),
                }

        quality_path = out_dir / "quality_setups.json"
        with open(quality_path, "w") as f:
            json.dump(quality, f, indent=2)
        n_total = sum(v["count"] for v in quality.values())
        print(f"Quality (70%+) → {quality_path}  [{n_total} setups across {len(quality)} symbols]")


# ── CLI ────────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Market Statistical Backtest Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python backtest.py                        # all instruments
  python backtest.py --symbol EURUSD        # single symbol
  python backtest.py --symbol XAUUSD --years 5
  python backtest.py --sl 1.5 --tp 2.0 --grid
        """,
    )
    parser.add_argument("--symbol",  type=str,   default=None,
                        help="Single symbol to backtest (default: all)")
    parser.add_argument("--years",   type=float, default=3.0,
                        help="Years of history to download (default: 3)")
    parser.add_argument("--sl",      type=float, default=1.5,
                        help="Stop-loss ATR multiple (default: 1.5)")
    parser.add_argument("--tp",      type=float, default=2.0,
                        help="Take-profit ATR multiple (default: 2.0)")
    parser.add_argument("--grid",        action="store_true",
                        help="Grid-search over 25 SL×TP combinations")
    parser.add_argument("--max-history", action="store_true",
                        help="Download maximum available H1 history from MT5 (from 2000)")
    args = parser.parse_args()

    try:
        import config as cfg
        symbols = [args.symbol] if args.symbol else cfg.ALL_INSTRUMENTS
    except ImportError:
        print("ERROR: config.py not found. Run from the project root directory.")
        sys.exit(1)

    max_history = getattr(args, "max_history", False)
    W = 64
    print(f"\n{'═' * W}")
    print(f"  MARKET STATISTICAL BACKTEST ENGINE")
    print(f"{'═' * W}")
    print(f"  Instruments : {len(symbols)}")
    if max_history:
        print(f"  History     : MAX AVAILABLE (MT5 from 2000-01-01)")
    else:
        print(f"  History     : {args.years:.1f} years of H1 bars")
    print(f"  SL / TP     : {args.sl}× ATR  /  {args.tp}× ATR")
    print(f"  Grid search : {'YES (25 SL×TP combos)' if args.grid else 'NO'}")
    print(f"  Output      : output/backtest_results.json")
    print(f"{'═' * W}\n")

    runner = BacktestRunner(
        years=args.years,
        sl_mult=args.sl,
        tp_mult=args.tp,
        grid_search=args.grid,
        max_history=max_history,
    )
    runner.run(symbols)


if __name__ == "__main__":
    main()
