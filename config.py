"""
Market Statistical Agent - Configuration
All parameters loaded here. Override via environment variables for security.
"""
import os

# ── Trading Mode ──────────────────────────────────────────────
LIVE_TRADING = False          # MUST be False until weeks of paper validation
PAPER_LOG_FILE = "output/paper_trades.db"

# ── Instruments ──────────────────────────────────────────────
INSTRUMENTS = {
    "forex": [
        "EURUSD", "GBPUSD", "USDJPY", "USDCHF",
        "AUDUSD", "USDCAD", "NZDUSD", "EURGBP"
    ],
    "metals": ["XAUUSD", "XAGUSD"],
    "indices": ["US30", "NAS100", "SP500", "DE40"]
}

ALL_INSTRUMENTS = []
for _group in INSTRUMENTS.values():
    ALL_INSTRUMENTS.extend(_group)

# Broker symbol mapping: clean name → broker-specific name
# Edit this to match your broker's symbol names (suffixes, etc.)
SYMBOL_MAP = {
    "EURUSD": "EURUSD",
    "GBPUSD": "GBPUSD",
    "USDJPY": "USDJPY",
    "USDCHF": "USDCHF",
    "AUDUSD": "AUDUSD",
    "USDCAD": "USDCAD",
    "NZDUSD": "NZDUSD",
    "EURGBP": "EURGBP",
    "XAUUSD": "XAUUSD",
    "XAGUSD": "XAGUSD",
    "US30":   "US30",
    "NAS100": "NAS100",
    "SP500":  "SP500",
    "DE40":   "DE40",
}

# Instruments that gap on open (don't trade as 24h)
GAPPING_INSTRUMENTS = ["US30", "NAS100", "SP500", "DE40"]

# DXY proxy weights (approximate ICE DXY basket)
DXY_WEIGHTS = {
    "EURUSD": -0.576,   # EUR is biggest weight, inverse (USD/EUR)
    "USDJPY":  0.136,
    "GBPUSD": -0.119,
    "USDCAD":  0.091,
    "USDCHF":  0.036,
    "AUDUSD": -0.045,   # approx, AUD not in official DXY but useful proxy
}

# Risk-on assets (positive correlation with risk appetite)
RISK_ON_ASSETS  = ["NAS100", "SP500", "AUDUSD"]
# Risk-off / safe haven assets
RISK_OFF_ASSETS = ["XAUUSD", "USDJPY", "USDCHF"]

# ── Timeframes ───────────────────────────────────────────────
TIMEFRAMES = {
    "M15": 15,
    "H1":  60,
    "H4":  240,
    "D1":  1440,
}

PRIMARY_TF   = "H1"
HIGHER_TF    = "H4"
EXECUTION_TF = "M15"

# ── Session Definitions (UTC) ────────────────────────────────
SESSIONS = {
    "Asian":              {"start": 0,  "end": 8},
    "London":             {"start": 7,  "end": 16},
    "NewYork":            {"start": 13, "end": 22},
    "Asian_London_Overlap": {"start": 7,  "end": 8},
    "London_NY_Overlap":  {"start": 13, "end": 16},
}

# ── Analysis Parameters ─────────────────────────────────────
ANALYSIS = {
    # Time structure
    "candle_streak_max": 15,
    "weekly_hl_granularity": "H1",

    # Volatility
    "atr_periods": [14, 20, 50],
    "atr_exhaustion_thresholds": [0.5, 0.7, 0.85, 1.0, 1.2],
    "compression_days": [3, 5, 7],

    # Mean reversion
    "ema_periods": [20, 50, 100, 200],
    "rsi_period": 14,
    "rsi_extremes": [20, 25, 30, 70, 75, 80],
    "correction_ratios": [0.236, 0.382, 0.5, 0.618, 0.786, 1.0, 1.272, 1.618],

    # Correlation
    "correlation_window": 20,
    "divergence_threshold": 0.3,

    # Risk management (R:R optimizer range)
    "rr_test_min": 0.5,
    "rr_test_max": 5.0,
    "rr_test_step": 0.25,
    "sl_atr_multiples": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5],
    "risk_reward_ratios": [1.0, 1.5, 2.0, 2.5, 3.0],

    # Statistical significance
    "min_sample_size": 30,
    "confidence_level": 0.95,
    "significance_alpha": 0.05,

    # Walk-forward validation
    "walk_forward_train_ratio": 0.70,  # 70% in-sample, 30% out-of-sample
}

# ── Data Settings ─────────────────────────────────────────────
DATA = {
    "years_history": 3,
    "min_candles_h1": 3 * 252 * 24,
    "cache_dir": "data_cache",          # Parquet cache directory
    "max_gap_hours": 48,                # warn if gap > this many hours
}

# ── MT5 Connection ────────────────────────────────────────────
# Credentials loaded from environment variables first, then fall back to defaults
MT5_CONFIG = {
    "path":     os.environ.get("MT5_PATH",     r"C:\Program Files\MetaTrader 5\terminal64.exe"),
    "server":   os.environ.get("MT5_SERVER",   ""),
    "login":    int(os.environ.get("MT5_LOGIN", "0") or "0"),
    "password": os.environ.get("MT5_PASSWORD", ""),
    "timeout":  60000,          # ms
    "max_retries": 3,
    "retry_delay": 5,           # seconds between retries
}

# ── Risk Management ──────────────────────────────────────────
RISK = {
    "account_balance":      10000.0,   # USD — update to real balance
    "risk_per_trade_pct":   1.0,       # % of balance risked per trade
    "max_daily_trades":     3,         # low frequency — quality over quantity
    "max_daily_loss_pct":   3.0,       # stop trading if daily loss > 3%
    "max_open_positions":   3,
    "max_positions_per_symbol": 1,
    "correlation_limit":    0.70,      # treat corr > 0.7 as same exposure
    "news_blackout_minutes": 30,       # no new trades within 30 min of events
    "breakeven_trigger_r":  1.0,       # move SL to BE after 1.0R in favour
    "sl_atr_mult":          1.5,       # stop-loss: 1.5× ATR
    "tp_atr_mult":          2.0,       # take-profit: 2.0× ATR
    "min_rr_ratio":         1.0,       # minimum 1:1 R:R (at 70%+ WR this is very profitable)
    "min_win_rate":         70.0,      # only trade historically 70%+ setups
    "min_expectancy":       0.20,      # minimum +0.20R expectancy per trade
    "min_sample_size":      20,        # minimum occurrences in history to trust a WR figure
}

# ── Signal Scoring ───────────────────────────────────────────
SIGNAL = {
    "weak_threshold":     1,    # confluence factors for WEAK
    "moderate_threshold": 2,    # confluence factors for MODERATE
    "strong_threshold":   3,    # confluence factors for STRONG
    "min_confluence":     2,    # require at least 2 confirming conditions
    # Win-rate source preference:
    # "measured"  → only accept signals where the exact combination was backtested
    #               jointly in history. Fewer signals, highest quality.
    # "averaged"  → fall back to averaging individual condition win rates when
    #               joint measurement not available. More signals, less precise.
    "win_rate_source":            "averaged",   # switch to "measured" once history builds up
    # Regime filter: suppress detectors mismatched with current regime
    "use_regime_filter":          True,
    # M15 confirmation: if True, H1 signals wait for M15 confirmation before execution
    "require_m15_confirmation":   False,
    "m15_expire_bars":            16,     # discard pending signal after 16 M15 bars (4 hours)
}

# ── Scheduling ───────────────────────────────────────────────
SCHEDULE = {
    "scan_interval_minutes": 15,    # scan every M15 bar; H1 deduplication prevents double-signals
    "daily_reset_utc": "00:00",
    "weekly_reanalysis_day": "sunday",
    "weekly_reanalysis_time": "21:00",  # UTC, before Asian open
}

# ── Logging ──────────────────────────────────────────────────
LOGGING = {
    "level":    "INFO",
    "log_file": "logs/agent.log",
    "max_bytes": 10 * 1024 * 1024,   # 10 MB
    "backup_count": 5,
}

# ── Telegram Notifications (optional) ───────────────────────
TELEGRAM = {
    "enabled":  bool(os.environ.get("TELEGRAM_TOKEN", "")),
    "token":    os.environ.get("TELEGRAM_TOKEN",  ""),
    "chat_id":  os.environ.get("TELEGRAM_CHAT_ID", ""),
    "notify_on": ["signal", "trade_open", "trade_close", "daily_summary", "risk_limit"],
}

# ── Recurring News Events (UTC times) ───────────────────────
# Format: list of dicts with "name", "weekday" (0=Mon), "hour", "minute"
# For variable dates (FOMC, ECB), supplement with a CSV file at runtime.
NEWS_RECURRING = [
    # NFP: first Friday of each month at 13:30 UTC
    {"name": "NFP",         "type": "first_friday_month", "hour": 13, "minute": 30},
    # US CPI: ~2nd Tuesday/Wednesday monthly — treat as manual CSV
    # FOMC: 8 times/year — use CSV override
    # ECB: ~8 times/year — use CSV override
    # BOE: ~8 times/year — use CSV override
    # Weekly recurring
    {"name": "US_Jobless",  "type": "weekly", "weekday": 3, "hour": 13, "minute": 30},  # Thu
    {"name": "US_PMI",      "type": "monthly_3rd_friday", "hour": 14, "minute": 45},
]
NEWS_CSV_FILE = "config/news_events.csv"   # optional: date,time_utc,name,impact
