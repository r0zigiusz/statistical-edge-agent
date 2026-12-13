"""
Market Statistical Agent — Main Orchestrator
Runs as a persistent process and schedules:
  - Every H1 candle close: data update → analysis → signal scan → execution
  - Daily at 00:00 UTC: reset counters, log daily summary
  - Weekly Sunday 21:00 UTC: full re-analysis, weekly outlook report

Usage:
    python agent.py                 # start agent (paper trading)
    python agent.py --live          # live trading (after validation!)
    python agent.py --once          # run one cycle and exit (for testing)
    python agent.py --weekly        # run weekly re-analysis and exit
"""
import argparse
import logging
import logging.handlers
import os
import sys
import time
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Logging setup (must happen before any imports that log) ───

def _setup_logging(log_file: str, level: str = "INFO"):
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt  = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    root.addHandler(ch)
    # File with rotation
    fh = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5
    )
    fh.setFormatter(fmt)
    root.addHandler(fh)


# ── Imports ───────────────────────────────────────────────────
import config as cfg

_setup_logging(cfg.LOGGING["log_file"], cfg.LOGGING["level"])
logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd

from data_fetcher import DataFetcher
from signal_generator import SignalGenerator, M15Confirmer
from executor import Executor
from reporter import Reporter

from analyzers.time_structure  import TimeStructureAnalyzer
from analyzers.volatility      import VolatilityAnalyzer
from analyzers.mean_reversion  import MeanReversionAnalyzer
from analyzers.correlation     import CorrelationAnalyzer
from analyzers.strategy_scorer import StrategyScorer
from analyzers.regime           import RegimeDetector
from analyzers.price_structure  import PriceStructureAnalyzer
from analyzers.candle_patterns  import CandlePatternAnalyzer
from analyzers.cot_analyzer     import COTAnalyzer
from analyzers.multi_condition  import MultiConditionBacktester
from analyzers.ml_optimizer     import MLStrategyOptimizer
from analyzers.liquidity_sweep  import LiquiditySweepAnalyzer

UTC = timezone.utc


# ── Analysis Engine ───────────────────────────────────────────

class AnalysisEngine:
    """
    Runs all analyzers on a per-instrument basis.
    Caches results to avoid re-running on every scan.
    """

    def __init__(self):
        self.time_analyzer      = TimeStructureAnalyzer(sessions=cfg.SESSIONS)
        self.vol_analyzer       = VolatilityAnalyzer(sessions=cfg.SESSIONS)
        self.mr_analyzer        = MeanReversionAnalyzer()
        self.corr_analyzer      = CorrelationAnalyzer()
        self.scorer             = StrategyScorer()
        self.regime_detector    = RegimeDetector()
        self.price_struct_analyzer = PriceStructureAnalyzer()
        self.candle_analyzer    = CandlePatternAnalyzer()
        self.cot_analyzer           = COTAnalyzer(cache_dir=cfg.DATA.get("cache_dir", "data_cache") + "/cot")
        self.multi_cond_backtester  = MultiConditionBacktester()
        self.liquidity_analyzer     = LiquiditySweepAnalyzer()
        self.ml_optimizer           = MLStrategyOptimizer(
            sl_mult=cfg.RISK.get("sl_atr_mult", 1.5),
            tp_mult=cfg.RISK.get("tp_atr_mult", 2.0),
        )
        self._cache: dict           = {}
        self._cache_time: datetime | None = None

    def run_full_analysis(self, symbol: str, data: dict[str, pd.DataFrame]) -> dict:
        """
        Run all analyzers for one instrument.
        data: {timeframe: DataFrame}
        """
        df_h1 = data.get("H1")
        df_h4 = data.get("H4")
        df_d1 = data.get("D1")

        if df_h1 is None or len(df_h1) < 50:
            logger.warning(f"{symbol}: insufficient H1 data ({len(df_h1) if df_h1 is not None else 0} bars)")
            return {}

        try:
            time_r = self.time_analyzer.analyze_all(df_h1, df_d1)
        except Exception as e:
            logger.error(f"{symbol} time_structure error: {e}")
            time_r = {}

        try:
            vol_r = self.vol_analyzer.analyze_all(df_h1, df_d1)
        except Exception as e:
            logger.error(f"{symbol} volatility error: {e}")
            vol_r = {}

        try:
            mr_r = self.mr_analyzer.analyze_all(df_h1, df_h4)
        except Exception as e:
            logger.error(f"{symbol} mean_reversion error: {e}")
            mr_r = {}

        try:
            regime_r = self.regime_detector.detect(df_h1)
            regime_hist = self.regime_detector.analyze_historical_regimes(df_h1)
        except Exception as e:
            logger.error(f"{symbol} regime error: {e}")
            regime_r    = {}
            regime_hist = {}

        try:
            price_struct_r = self.price_struct_analyzer.analyze_all(df_h1)
        except Exception as e:
            logger.error(f"{symbol} price_structure error: {e}")
            price_struct_r = {}

        try:
            candle_r = self.candle_analyzer.analyze_all(df_h1)
        except Exception as e:
            logger.error(f"{symbol} candle_patterns error: {e}")
            candle_r = {}

        try:
            mc_r = self.multi_cond_backtester.analyze(df_h1)
            n_valid = mc_r.get("combinations_validated", 0)
            logger.debug(f"{symbol}: {n_valid} validated multi-condition combinations")
        except Exception as e:
            logger.error(f"{symbol} multi_condition error: {e}")
            mc_r = {}

        try:
            liq_r = self.liquidity_analyzer.analyze_all(df_h1)
            n_liq = sum(
                1 for v in liq_r.values()
                for stat in v.values()
                if isinstance(stat, dict) and stat.get("significant")
            )
            logger.debug(f"{symbol}: {n_liq} significant liquidity sweep stats")
        except Exception as e:
            logger.error(f"{symbol} liquidity_sweep error: {e}")
            liq_r = {}

        strategies = self.scorer.score_instrument(symbol, time_r, vol_r, mr_r)

        return {
            "symbol":           symbol,
            "analyzed_at":      datetime.now(UTC).isoformat(),
            "time_structure":   time_r,
            "volatility":       vol_r,
            "mean_reversion":   mr_r,
            "regime":                      regime_r,
            "regime_history":              regime_hist,
            "price_structure":             price_struct_r,
            "candle_patterns":             candle_r,
            "multi_condition_combinations": mc_r,
            "liquidity_sweep":             liq_r,
            "strategies":                  strategies,
            "grade":                       self.scorer.generate_report(symbol, strategies).get("overall_grade", "D"),
        }

    def run_correlation_analysis(self, data_dict: dict[str, pd.DataFrame]) -> dict:
        """Run correlation analysis across all instruments."""
        try:
            # Use H1 close prices
            h1_dict = {sym: tf_data.get("H1") for sym, tf_data in data_dict.items()
                       if tf_data.get("H1") is not None}
            if len(h1_dict) < 2:
                return {}
            return self.corr_analyzer.analyze_all(h1_dict)
        except Exception as e:
            logger.error(f"Correlation analysis error: {e}")
            return {}

    def should_refresh(self, max_age_hours: int = 168) -> bool:
        """Return True if analysis cache is stale (>max_age_hours old)."""
        if self._cache_time is None:
            return True
        age = (datetime.now(UTC) - self._cache_time).total_seconds() / 3600
        return age > max_age_hours


# ── Agent ─────────────────────────────────────────────────────

class Agent:
    """
    The main trading agent. Manages the full data→analysis→signal→execute cycle.
    """

    def __init__(self, live_trading: bool = False):
        self.live        = live_trading
        self.instruments = cfg.ALL_INSTRUMENTS

        # Data fetcher
        mt5_config = cfg.MT5_CONFIG if cfg.MT5_CONFIG.get("login") else None
        self.fetcher = DataFetcher(
            mt5_config=mt5_config,
            cache_dir=cfg.DATA["cache_dir"],
            symbol_map=cfg.SYMBOL_MAP,
        )

        # Analysis engine
        self.engine = AnalysisEngine()

        # Signal generator
        self.signal_gen = SignalGenerator(config={
            "min_confluence":         cfg.SIGNAL["min_confluence"],
            "account_balance":        cfg.RISK["account_balance"],
            "risk_per_trade_pct":     cfg.RISK["risk_per_trade_pct"],
            "min_rr_ratio":           cfg.RISK["min_rr_ratio"],
            "min_win_rate":           cfg.RISK["min_win_rate"],
            "min_sample_size":        cfg.RISK.get("min_sample_size", 20),
            "win_rate_source":        cfg.SIGNAL.get("win_rate_source", "averaged"),
            "use_regime_filter":      cfg.SIGNAL.get("use_regime_filter", True),
        })
        self.m15_confirmer = M15Confirmer(
            expire_bars=cfg.SIGNAL.get("m15_expire_bars", 16)
        )
        self._use_m15_confirmation = cfg.SIGNAL.get("require_m15_confirmation", False)

        # Executor
        self.executor = Executor(
            config=cfg.RISK,
            db_path=cfg.PAPER_LOG_FILE,
            live_trading=live_trading,
            mt5_connection=self.fetcher._mt5,
        )

        # Reporter
        self.reporter = Reporter(
            output_dir="output",
            telegram_config=cfg.TELEGRAM,
            live_mode=live_trading,
        )

        # In-memory state
        self._analysis_cache:   dict = {}
        self._data_cache:       dict = {}
        self._symbol_info_cache: dict = {}
        self._last_full_analysis: datetime | None = None
        # Pending signals awaiting M15 confirmation: symbol → signal dict
        self._pending_signals:  dict = {}
        # Deduplication: symbol → last H1 bar datetime when a signal was sent
        # Prevents re-firing the same signal 4× per hour during M15 scanning
        self._last_signal_h1_bar: dict[str, datetime] = {}

    # ── Startup ───────────────────────────────────────────────

    def start(self):
        logger.info("=" * 60)
        logger.info(f"Market Statistical Agent starting")
        logger.info(f"Mode: {'LIVE TRADING' if self.live else 'PAPER TRADING'}")
        logger.info(f"Instruments: {len(self.instruments)}")
        logger.info("=" * 60)

        if self.live:
            logger.warning("⚠ LIVE TRADING ENABLED — real money at risk!")

        # Try MT5 connection
        if cfg.MT5_CONFIG.get("login"):
            ok = self.fetcher.connect()
            logger.info(f"MT5 connection: {'OK' if ok else 'FAILED (using sample/cached data)'}")

        # Pre-load symbol info
        self._load_symbol_info()

        # Load persisted strategy weights from prior weekly run
        try:
            weights = self.reporter.load_strategy_weights()
            if weights:
                self.signal_gen.strategy_weights = weights
                logger.info(f"Loaded {len(weights)} persisted strategy weights")
        except Exception as e:
            logger.debug(f"Could not load strategy weights: {e}")

        # Initial full analysis
        logger.info("Running initial full analysis...")
        self._run_full_analysis_cycle()

    def shutdown(self):
        logger.info("Agent shutting down...")
        self.fetcher.disconnect()
        logger.info("Shutdown complete")

    # ── Scheduled Jobs ────────────────────────────────────────

    def m15_scan(self):
        """
        Called every 15 minutes. Fetches the latest H1 bar for each instrument
        and runs signal detection. Deduplication prevents the same setup from
        triggering more than once per H1 period (one signal per symbol per hour max).
        """
        now = datetime.now(UTC)
        logger.debug(f"M15 scan [{now.strftime('%H:%M UTC')}]")

        # 1. Fetch latest H1 data for all instruments
        self._update_data_incremental()

        # 2. Determine which instruments have a new H1 bar since last signal
        instruments_to_scan = []
        for symbol in self.instruments:
            df_h1 = self._data_cache.get(symbol, {}).get("H1")
            if df_h1 is None or len(df_h1) == 0:
                continue
            last_h1_ts = pd.Timestamp(df_h1.index[-1])
            if last_h1_ts.tzinfo is None:
                last_h1_ts = last_h1_ts.tz_localize("UTC")
            last_sent = self._last_signal_h1_bar.get(symbol)
            # Only scan if we haven't already sent a signal on this exact H1 bar
            if last_sent is None or last_sent < last_h1_ts:
                instruments_to_scan.append(symbol)

        if not instruments_to_scan:
            logger.debug("M15 scan: no new H1 bars — skipping signal detection")
            # Still manage open positions even when no new signals
            self.executor.manage_positions()
            return

        logger.info(f"M15 scan: {len(instruments_to_scan)} instrument(s) with new H1 bar")

        # 3. Run signal scan on instruments with fresh H1 data
        signals = self.signal_gen.run_scan(
            instruments=instruments_to_scan,
            data_dict={sym: self._data_cache.get(sym, {}).get("H1") for sym in instruments_to_scan},
            analysis_dict=self._analysis_cache,
            symbol_info_dict=self._symbol_info_cache,
            require_m15_confirmation=self._use_m15_confirmation,
        )

        # 4. Apply COT filter and route each signal
        cot_cache = self._analysis_cache.get("_cot", {})
        signals_acted = 0
        for signal in signals:
            symbol = signal["symbol"]

            # COT filter
            cot_data = cot_cache.get(symbol)
            if cot_data:
                from analyzers.cot_analyzer import COTAnalyzer as _COT
                cot_ok, cot_reason = _COT.filter_signal(signal, cot_data)
                signal["cot_filter"] = cot_reason
                if not cot_ok:
                    logger.info(f"[COT BLOCKED] {symbol}: {cot_reason}")
                    continue

            # Mark this H1 bar as "signal sent" so we don't resend on next M15
            df_h1 = self._data_cache.get(symbol, {}).get("H1")
            if df_h1 is not None:
                last_h1_ts = pd.Timestamp(df_h1.index[-1])
                if last_h1_ts.tzinfo is None:
                    last_h1_ts = last_h1_ts.tz_localize("UTC")
                self._last_signal_h1_bar[symbol] = last_h1_ts

            if signal.get("status") == "pending_m15":
                self._pending_signals[symbol] = signal
                logger.info(f"[PENDING M15] {symbol} {signal['direction']} — awaiting M15 confirm")
            else:
                self.reporter.on_signal(signal)
                result = self.executor.execute_signal(signal)
                if result.get("status") in ("paper_logged", "live_placed"):
                    self.reporter.on_trade_open(signal)
                    signals_acted += 1

        # 5. Manage open positions on every M15 tick
        self.executor.manage_positions()

        if signals_acted > 0 or signals:
            summary = self.executor.get_daily_summary()
            logger.info(
                f"M15 scan done: {signals_acted} signal(s) acted. "
                f"Daily: {summary['trades_today']}/{summary['max_trades']} trades | "
                f"P&L: {summary['daily_pnl_r']:+.2f}R | Open: {summary['open_positions']}"
            )

    # Keep as alias so --once still works
    def hourly_scan(self):
        self.m15_scan()

    def m15_confirmation_scan(self):
        """
        Called every 15 minutes when M15 confirmation mode is enabled.
        Checks pending H1 signals against current M15 price action.
        Executes any that are confirmed; discards expired ones.
        """
        if not self._pending_signals:
            return

        logger.debug(f"M15 check: {len(self._pending_signals)} pending signal(s)")
        confirmed_symbols = []
        expired_symbols   = []

        for symbol, pending_sig in list(self._pending_signals.items()):
            # Fetch latest M15 data
            df_m15 = self._data_cache.get(symbol, {}).get("M15")
            if df_m15 is None:
                try:
                    df_m15 = self.fetcher.get_data(symbol, "M15", years=0.25)
                    if symbol not in self._data_cache:
                        self._data_cache[symbol] = {}
                    self._data_cache[symbol]["M15"] = df_m15
                except Exception as e:
                    logger.debug(f"M15 fetch error for {symbol}: {e}")
                    continue

            result = self.m15_confirmer.check(pending_sig, df_m15)
            status = result.get("status")

            if status == "confirmed":
                logger.info(f"[M15 CONFIRMED] {symbol} {result['direction']} — executing")
                self.reporter.on_signal(result)
                exec_result = self.executor.execute_signal(result)
                if exec_result.get("status") in ("paper_logged", "live_placed"):
                    self.reporter.on_trade_open(result)
                confirmed_symbols.append(symbol)

            elif status == "expired":
                logger.info(f"[M15 EXPIRED] {symbol} signal discarded")
                expired_symbols.append(symbol)

        for sym in confirmed_symbols + expired_symbols:
            self._pending_signals.pop(sym, None)

    def daily_reset(self):
        """Called at 00:00 UTC daily."""
        logger.info("=== DAILY RESET ===")
        summary = self.executor.get_daily_summary()
        self.reporter.on_daily_summary(summary)
        self.executor.reset_daily_counters()

        # Save portfolio report
        portfolio = self.reporter.portfolio_summary(self.executor)
        self.reporter.save_report(portfolio, "portfolio.json")
        logger.info(f"Daily summary: {summary['trades_today']} trades | {summary['daily_pnl_r']:+.2f}R")

    def weekly_reanalysis(self):
        """Called Sunday 21:00 UTC — before Asian session opens."""
        logger.info("=== WEEKLY RE-ANALYSIS ===")
        self._run_full_analysis_cycle()

        # Generate weekly outlook
        outlook = self.reporter.weekly_outlook(self._analysis_cache)
        self.reporter.save_report({"outlook": outlook, "generated_at": datetime.now(UTC).isoformat()},
                                   "weekly_outlook.json")
        # Strategy performance report
        perf = self.reporter.strategy_performance(self.executor)
        self.reporter.save_report(perf, "strategy_performance.json")

        # Recompute and persist performance-based strategy weights
        try:
            weights = self.reporter.compute_strategy_weights(self.executor)
            if weights:
                self.signal_gen.strategy_weights = weights
                self.reporter.save_strategy_weights(weights)
                logger.info(f"Strategy weights updated: {len(weights)} strategies")
        except Exception as e:
            logger.error(f"Strategy weight computation error: {e}")

        # ML optimization: parameter tuning + weight learning + new indicator discovery
        try:
            logger.info("Running ML optimizer...")
            # Run a lightweight in-memory backtest to generate raw signal_bars for the
            # weight learner (the saved JSON has _signal_bars stripped to save disk space).
            bt_results = {}
            try:
                from backtest import BacktestEngine
                for sym in self.instruments:
                    tf_data   = self._data_cache.get(sym, {})
                    df_h1     = tf_data.get("H1")
                    analysis  = self._analysis_cache.get(sym, {})
                    if df_h1 is not None and len(df_h1) >= 200:
                        engine = BacktestEngine(
                            sl_mult=cfg.RISK.get("sl_atr_mult", 1.5),
                            tp_mult=cfg.RISK.get("tp_atr_mult", 2.0),
                            grid_search=False,
                        )
                        bt_results[sym] = engine.run(sym, df_h1, analysis)
            except Exception as bt_err:
                logger.warning(f"In-memory backtest for ML skipped: {bt_err}")

            ml_results = self.engine.ml_optimizer.run_all(
                data_dict=self._data_cache,
                analysis_dict=self._analysis_cache,
                backtest_results=bt_results,
            )

            # Apply learned weights to signal generator
            for symbol in self.instruments:
                sym_weights = ml_results.get(symbol, {}).get("condition_weights", {})
                if sym_weights:
                    # Merge into signal generator's global weights dict
                    self.signal_gen.strategy_weights.update(sym_weights)

            n_syms = len([k for k in ml_results if k != "_meta"])
            logger.info(f"ML optimization complete: {n_syms} instruments processed")
        except Exception as e:
            logger.error(f"ML optimization error: {e}")

        logger.info("Weekly re-analysis complete. Reports saved.")

    # ── Internal Helpers ──────────────────────────────────────

    def _load_symbol_info(self):
        """Pre-fetch symbol info from MT5 for all instruments."""
        if not self.fetcher._mt5:
            return
        for symbol in self.instruments:
            try:
                info = self.fetcher.get_symbol_info(symbol)
                if info:
                    self._symbol_info_cache[symbol] = info
            except Exception as e:
                logger.debug(f"Symbol info error for {symbol}: {e}")
        logger.info(f"Loaded symbol info for {len(self._symbol_info_cache)} instruments")

    def _update_data_incremental(self) -> int:
        """Fetch latest H1 bars for all instruments. Returns count updated."""
        count = 0
        for symbol in self.instruments:
            try:
                df = self.fetcher.get_data(symbol, "H1", years=cfg.DATA["years_history"])
                if df is not None and len(df) > 0:
                    if symbol not in self._data_cache:
                        self._data_cache[symbol] = {}
                    self._data_cache[symbol]["H1"] = df
                    count += 1
            except Exception as e:
                logger.error(f"Data update error for {symbol}: {e}")
        return count

    def _update_analysis_light(self):
        """
        Quick indicator refresh on H1 data.
        Does NOT re-run expensive full analysis (that's weekly).
        Just updates the data reference so signal detectors use fresh data.
        """
        # The signal generator reads from self._data_cache directly —
        # no explicit "light analysis" step needed. The heavy stats
        # (win rates, EMA bounce rates, etc.) come from _analysis_cache
        # which is refreshed weekly.
        pass

    def _run_full_analysis_cycle(self):
        """Full analysis: all instruments, all timeframes, all analyzers."""
        logger.info(f"Full analysis starting for {len(self.instruments)} instruments...")
        all_data = {}

        for symbol in self.instruments:
            logger.info(f"  Loading {symbol}...")
            sym_data = {}
            for tf in ["M15", "H1", "H4", "D1"]:
                try:
                    df = self.fetcher.get_data(symbol, tf, years=cfg.DATA["years_history"])
                    sym_data[tf] = df
                except Exception as e:
                    logger.error(f"  {symbol}/{tf} load error: {e}")
                    sym_data[tf] = None
            all_data[symbol] = sym_data
            self._data_cache[symbol] = sym_data

        # Run per-instrument analysis
        for symbol in self.instruments:
            logger.info(f"  Analysing {symbol}...")
            try:
                result = self.engine.run_full_analysis(symbol, all_data[symbol])
                if result:
                    self._analysis_cache[symbol] = result
                    grade = result.get("grade", "?")
                    n_strats = len(result.get("strategies", []))
                    logger.info(f"  {symbol}: Grade={grade}, {n_strats} strategies")
            except Exception as e:
                logger.error(f"  {symbol} analysis error: {e}")

        # Correlation analysis
        try:
            corr = self.engine.run_correlation_analysis(all_data)
            self._analysis_cache["_correlations"] = corr
        except Exception as e:
            logger.error(f"Correlation analysis error: {e}")

        # COT analysis (weekly, fetches latest CFTC data)
        try:
            logger.info("  Fetching COT data from CFTC...")
            cot_results = self.engine.cot_analyzer.analyze_all(
                symbols=list(cfg.SYMBOL_MAP.keys())
            )
            self._analysis_cache["_cot"] = cot_results
            if cot_results:
                logger.info(f"  COT analysis complete: {len(cot_results)} instruments")
        except Exception as e:
            logger.error(f"COT analysis error: {e}")

        self._last_full_analysis = datetime.now(UTC)

        # Save results
        self.reporter.save_full_analysis(self._analysis_cache)
        logger.info(f"Full analysis complete. Results saved.")

    # ── Scheduler Runner ──────────────────────────────────────

    def run_scheduled(self):
        """
        Main blocking loop using the `schedule` library.
        Runs indefinitely until interrupted.
        """
        try:
            import schedule
        except ImportError:
            logger.error("'schedule' library not installed. pip install schedule")
            return

        # Schedule jobs
        scan_interval = cfg.SCHEDULE.get("scan_interval_minutes", 15)
        schedule.every(scan_interval).minutes.do(self.m15_scan)
        schedule.every().day.at("00:00").do(self.daily_reset)
        schedule.every().sunday.at("21:00").do(self.weekly_reanalysis)

        # M15 confirmation check runs on same interval when enabled
        if self._use_m15_confirmation:
            schedule.every(scan_interval).minutes.do(self.m15_confirmation_scan)

        logger.info("Scheduler running. Press Ctrl+C to stop.")
        logger.info(f"  - Signal scan: every {scan_interval} minutes (H1-bar deduplication active)")
        logger.info("  - Daily reset: 00:00 UTC")
        logger.info("  - Weekly re-analysis: Sunday 21:00 UTC")

        try:
            while True:
                schedule.run_pending()
                time.sleep(15)
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self.shutdown()

    def run_once(self):
        """Run a single hourly scan cycle and exit. Useful for testing."""
        self.start()
        self.hourly_scan()
        daily_sum = self.executor.get_daily_summary()
        logger.info(f"Single scan complete: {daily_sum}")
        self.shutdown()

    def run_weekly(self):
        """Run weekly re-analysis and exit."""
        self.start()
        self.weekly_reanalysis()
        self.shutdown()


# ── Entry Point ───────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Market Statistical Agent")
    parser.add_argument("--live",    action="store_true", help="Enable live trading (dangerous!)")
    parser.add_argument("--once",    action="store_true", help="Run one scan cycle and exit")
    parser.add_argument("--weekly",  action="store_true", help="Run weekly re-analysis and exit")
    args = parser.parse_args()

    live = args.live or cfg.LIVE_TRADING
    if live:
        logger.warning("=" * 50)
        logger.warning("WARNING: LIVE TRADING ENABLED")
        logger.warning("Real money will be at risk.")
        logger.warning("Only proceed after paper trading validation.")
        logger.warning("=" * 50)
        confirm = input("Type 'LIVE' to confirm: ")
        if confirm.strip() != "LIVE":
            logger.info("Live trading cancelled.")
            return

    agent = Agent(live_trading=live)

    try:
        if args.once:
            agent.run_once()
        elif args.weekly:
            agent.run_weekly()
        else:
            agent.start()
            agent.run_scheduled()
    except Exception as e:
        logger.exception(f"Agent crashed: {e}")
        agent.shutdown()
        sys.exit(1)


if __name__ == "__main__":
    main()
