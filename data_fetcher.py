"""
Data Fetcher
- MT5 connection with auto-reconnect and health checks
- Parquet-based local cache (incremental updates)
- Data validation (gaps, zero volume, bad OHLC)
- Symbol mapping for broker-specific names
- Falls back to SampleDataGenerator when MT5 unavailable
"""
import os
import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

import pytz

logger = logging.getLogger(__name__)

# Try importing MT5 — only works on Windows with MT5 installed
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    logger.debug("MetaTrader5 package not available — sample data only")

# Try importing pyarrow for Parquet
try:
    import pyarrow  # noqa: F401
    PARQUET_AVAILABLE = True
except ImportError:
    PARQUET_AVAILABLE = False
    logger.warning("pyarrow not installed — cache will use CSV fallback")

UTC = pytz.UTC

MT5_TF_MAP = {
    "M1":  1,
    "M5":  5,
    "M15": 15,
    "M30": 30,
    "H1":  16385,
    "H4":  16388,
    "D1":  16408,
    "W1":  32769,
    "MN1": 49153,
}


# ── Parquet Cache ─────────────────────────────────────────────

class ParquetCache:
    """
    Store and load OHLCV DataFrames as Parquet files.
    One file per (symbol, timeframe). Append new bars on each update.
    """

    def __init__(self, cache_dir: str = "data_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, symbol: str, timeframe: str) -> Path:
        return self.cache_dir / f"{symbol}_{timeframe}.parquet"

    def exists(self, symbol: str, timeframe: str) -> bool:
        return self._path(symbol, timeframe).exists()

    def last_timestamp(self, symbol: str, timeframe: str) -> datetime | None:
        """Return the last bar's open time in the cache, or None if empty."""
        path = self._path(symbol, timeframe)
        if not path.exists():
            return None
        try:
            df = self._load_raw(symbol, timeframe)
            if df is None or len(df) == 0:
                return None
            ts = df.index[-1]
            if ts.tzinfo is None:
                ts = ts.tz_localize(UTC)
            return ts.to_pydatetime()
        except Exception as e:
            logger.warning(f"Cache read error for {symbol}/{timeframe}: {e}")
            return None

    def load(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        """Load cached data; returns None if not cached."""
        return self._load_raw(symbol, timeframe)

    def _load_raw(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        path = self._path(symbol, timeframe)
        if not path.exists():
            return None
        try:
            if PARQUET_AVAILABLE:
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path, parse_dates=["time"], index_col="time")
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index, utc=True)
            elif df.index.tz is None:
                df.index = df.index.tz_localize(UTC)
            return df
        except Exception as e:
            logger.error(f"Failed to load cache {path}: {e}")
            return None

    def save(self, symbol: str, timeframe: str, df: pd.DataFrame) -> None:
        """Save DataFrame to cache, replacing any existing file."""
        if df is None or len(df) == 0:
            return
        path = self._path(symbol, timeframe)
        try:
            df_save = df.copy()
            if df_save.index.tz is None:
                df_save.index = df_save.index.tz_localize(UTC)
            if PARQUET_AVAILABLE:
                df_save.to_parquet(path, engine="pyarrow", compression="snappy")
            else:
                df_save.to_csv(path.with_suffix(".csv"))
        except Exception as e:
            logger.error(f"Failed to save cache {path}: {e}")

    def append(self, symbol: str, timeframe: str, new_df: pd.DataFrame) -> pd.DataFrame:
        """
        Append new bars to the cache (deduplicating by index).
        Returns the full merged DataFrame.
        """
        existing = self.load(symbol, timeframe)
        if existing is None or len(existing) == 0:
            self.save(symbol, timeframe, new_df)
            return new_df
        combined = pd.concat([existing, new_df])
        combined = combined[~combined.index.duplicated(keep="last")]
        combined.sort_index(inplace=True)
        self.save(symbol, timeframe, combined)
        return combined


# ── MT5 Connection Manager ────────────────────────────────────

class MT5Connection:
    """
    Manages a MetaTrader 5 connection with auto-reconnect.
    All public methods are safe to call even if MT5 is unavailable.
    """

    def __init__(self, config: dict):
        self.config = config
        self.connected = False
        self._max_retries = config.get("max_retries", 3)
        self._retry_delay = config.get("retry_delay", 5)

    def connect(self) -> bool:
        if not MT5_AVAILABLE:
            logger.warning("MetaTrader5 package not installed (Windows only)")
            return False
        for attempt in range(1, self._max_retries + 1):
            try:
                path = self.config.get("path", "")
                if path:
                    ok = mt5.initialize(path=path, timeout=self.config.get("timeout", 60000))
                else:
                    ok = mt5.initialize(timeout=self.config.get("timeout", 60000))
                if not ok:
                    logger.warning(f"MT5 init attempt {attempt}: {mt5.last_error()}")
                    time.sleep(self._retry_delay)
                    continue
                login = self.config.get("login", 0)
                password = self.config.get("password", "")
                server = self.config.get("server", "")
                if login and password and server:
                    auth = mt5.login(login=login, password=password, server=server)
                    if not auth:
                        logger.warning(f"MT5 login failed: {mt5.last_error()}")
                        mt5.shutdown()
                        time.sleep(self._retry_delay)
                        continue
                self.connected = True
                info = mt5.account_info()
                if info:
                    logger.info(f"MT5 connected: {info.login} @ {info.server} | Balance: {info.balance}")
                return True
            except Exception as e:
                logger.error(f"MT5 connect error (attempt {attempt}): {e}")
                time.sleep(self._retry_delay)
        return False

    def disconnect(self) -> None:
        if self.connected and MT5_AVAILABLE:
            mt5.shutdown()
            self.connected = False
            logger.info("MT5 disconnected")

    def health_check(self) -> bool:
        if not self.connected or not MT5_AVAILABLE:
            return False
        try:
            info = mt5.terminal_info()
            return info is not None and info.connected
        except Exception:
            return False

    def ensure_connected(self) -> bool:
        if self.health_check():
            return True
        logger.info("MT5 connection lost — reconnecting...")
        self.connected = False
        return self.connect()

    def get_account_info(self) -> dict | None:
        if not self.ensure_connected():
            return None
        try:
            info = mt5.account_info()
            if info is None:
                return None
            return {
                "balance":  info.balance,
                "equity":   info.equity,
                "margin":   info.margin,
                "free_margin": info.margin_free,
                "leverage": info.leverage,
                "currency": info.currency,
            }
        except Exception as e:
            logger.error(f"get_account_info error: {e}")
            return None

    def get_symbol_info(self, broker_symbol: str) -> dict | None:
        if not self.ensure_connected():
            return None
        try:
            si = mt5.symbol_info(broker_symbol)
            if si is None:
                logger.warning(f"Symbol not found: {broker_symbol}")
                return None
            return {
                "digits":        si.digits,
                "point":         si.point,
                "trade_contract_size": si.trade_contract_size,
                "volume_min":    si.volume_min,
                "volume_max":    si.volume_max,
                "volume_step":   si.volume_step,
                "trade_tick_size":  si.trade_tick_size,
                "trade_tick_value": si.trade_tick_value,
                "currency_base": si.currency_base,
                "currency_profit": si.currency_profit,
                "spread":        si.spread,
            }
        except Exception as e:
            logger.error(f"get_symbol_info error for {broker_symbol}: {e}")
            return None

    def fetch_rates_range(self, broker_symbol: str, timeframe: str,
                          date_from: datetime, date_to: datetime) -> pd.DataFrame | None:
        if not self.ensure_connected():
            return None
        tf_const = self._tf_const(timeframe)
        if tf_const is None:
            logger.error(f"Unknown timeframe: {timeframe}")
            return None
        try:
            # MT5 requires timezone-aware UTC datetimes
            if date_from.tzinfo is None:
                date_from = UTC.localize(date_from)
            if date_to.tzinfo is None:
                date_to = UTC.localize(date_to)
            rates = mt5.copy_rates_range(broker_symbol, tf_const, date_from, date_to)
            if rates is None or len(rates) == 0:
                logger.debug(f"No rates for {broker_symbol}/{timeframe} {date_from}–{date_to}")
                return None
            return self._rates_to_df(rates)
        except Exception as e:
            logger.error(f"fetch_rates_range error: {e}")
            return None

    def fetch_rates_from_pos(self, broker_symbol: str, timeframe: str,
                             count: int = 10000) -> pd.DataFrame | None:
        if not self.ensure_connected():
            return None
        tf_const = self._tf_const(timeframe)
        if tf_const is None:
            return None
        try:
            rates = mt5.copy_rates_from_pos(broker_symbol, tf_const, 0, count)
            if rates is None or len(rates) == 0:
                return None
            return self._rates_to_df(rates)
        except Exception as e:
            logger.error(f"fetch_rates_from_pos error: {e}")
            return None

    @staticmethod
    def _rates_to_df(rates) -> pd.DataFrame:
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.set_index("time", inplace=True)
        df.rename(columns={
            "open": "Open", "high": "High",
            "low": "Low", "close": "Close",
            "tick_volume": "Volume",
        }, inplace=True)
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        return df[cols]

    @staticmethod
    def _tf_const(timeframe: str):
        if not MT5_AVAILABLE:
            return None
        const_name = f"TIMEFRAME_{timeframe}"
        val = getattr(mt5, const_name, None)
        if val is None:
            # Fallback numeric map
            fallback = {
                "M1": 1, "M5": 5, "M15": 15, "M30": 30,
                "H1": 16385, "H4": 16388, "D1": 16408,
            }
            val = fallback.get(timeframe)
        return val


# ── Data Validator ────────────────────────────────────────────

class DataValidator:
    """Validate and clean OHLCV DataFrames."""

    @staticmethod
    def validate(df: pd.DataFrame, symbol: str, timeframe: str) -> pd.DataFrame:
        if df is None or len(df) == 0:
            logger.warning(f"Empty DataFrame for {symbol}/{timeframe}")
            return df

        original_len = len(df)

        # 1. Remove rows with zero or negative prices
        price_cols = ["Open", "High", "Low", "Close"]
        bad_price = (df[price_cols] <= 0).any(axis=1)
        if bad_price.sum() > 0:
            logger.warning(f"{symbol}/{timeframe}: removing {bad_price.sum()} rows with non-positive prices")
            df = df[~bad_price]

        # 2. Remove bars with zero volume (if Volume column exists)
        if "Volume" in df.columns:
            zero_vol = df["Volume"] == 0
            if zero_vol.sum() > 0:
                logger.debug(f"{symbol}/{timeframe}: removing {zero_vol.sum()} zero-volume bars")
                df = df[~zero_vol]

        # 3. Remove bars where OHLC are all identical (bad/placeholder data)
        if len(df) > 0:
            identical = (
                (df["Open"] == df["High"]) &
                (df["High"] == df["Low"]) &
                (df["Low"] == df["Close"])
            )
            if identical.sum() > 0:
                logger.debug(f"{symbol}/{timeframe}: removing {identical.sum()} identical OHLC bars")
                df = df[~identical]

        # 4. Ensure High >= Low
        if len(df) > 0:
            inverted = df["High"] < df["Low"]
            if inverted.sum() > 0:
                logger.warning(f"{symbol}/{timeframe}: fixing {inverted.sum()} inverted High/Low bars")
                df.loc[inverted, ["High", "Low"]] = df.loc[inverted, ["Low", "High"]].values

        # 5. Check for large gaps in time index
        if len(df) > 1:
            tf_minutes = {"M15": 15, "H1": 60, "H4": 240, "D1": 1440}.get(timeframe, 60)
            expected_gap = pd.Timedelta(minutes=tf_minutes)
            time_diffs = df.index.to_series().diff().dropna()
            # Exclude weekends (48h gap for forex) and larger expected gaps
            large_gaps = time_diffs[time_diffs > expected_gap * 5]
            # Filter out weekend/holiday gaps (Saturday/Sunday)
            suspicious = large_gaps[
                large_gaps.index.map(lambda t: t.weekday() not in (0,))  # not Monday (after weekend)
            ]
            if len(suspicious) > 0:
                logger.debug(
                    f"{symbol}/{timeframe}: {len(suspicious)} suspicious time gaps "
                    f"(max: {large_gaps.max()})"
                )

        # 6. Drop NaN rows in price columns
        df = df.dropna(subset=["Open", "High", "Low", "Close"])

        if len(df) < original_len:
            logger.info(f"{symbol}/{timeframe}: cleaned {original_len - len(df)} bad rows → {len(df)} bars remain")

        return df

    @staticmethod
    def remove_weekends(df: pd.DataFrame) -> pd.DataFrame:
        """Remove Saturday/Sunday bars (for forex data that may include them)."""
        return df[df.index.dayofweek < 5]


# ── Main Data Fetcher ─────────────────────────────────────────

class DataFetcher:
    """
    Production data fetcher:
    - Tries MT5 first; falls back to cache, then sample data
    - Downloads full history on first run, then incremental updates
    - Validates and cleans all data before returning
    """

    def __init__(self, mt5_config: dict = None, cache_dir: str = "data_cache",
                 symbol_map: dict = None):
        self.cache = ParquetCache(cache_dir)
        self.validator = DataValidator()
        self.symbol_map = symbol_map or {}
        self._mt5 = None
        if mt5_config:
            self._mt5 = MT5Connection(mt5_config)

    def connect(self) -> bool:
        if self._mt5 is None:
            return False
        return self._mt5.connect()

    def disconnect(self) -> None:
        if self._mt5:
            self._mt5.disconnect()

    def broker_symbol(self, symbol: str) -> str:
        return self.symbol_map.get(symbol, symbol)

    def get_data(self, symbol: str, timeframe: str,
                 years: int = 3, force_refresh: bool = False) -> pd.DataFrame | None:
        """
        Get OHLCV data for symbol/timeframe.
        1. If MT5 available: download new bars since last cache timestamp
        2. If cache exists: load from cache
        3. Otherwise: generate sample data
        Returns a DataFrame with DatetimeIndex (UTC).
        """
        broker_sym = self.broker_symbol(symbol)

        # Try MT5 update
        if self._mt5 and self._mt5.ensure_connected():
            df = self._mt5_update(symbol, broker_sym, timeframe, years, force_refresh)
            if df is not None and len(df) > 0:
                return df

        # Load from cache
        cached = self.cache.load(symbol, timeframe)
        if cached is not None and len(cached) > 0:
            logger.debug(f"Loaded {symbol}/{timeframe} from cache ({len(cached)} bars)")
            return cached

        # Fall back to sample data
        logger.info(f"No MT5/cache for {symbol}/{timeframe} — using sample data")
        return self._generate_sample(symbol, timeframe, years)

    def _mt5_update(self, symbol: str, broker_sym: str, timeframe: str,
                    years: int, force_refresh: bool) -> pd.DataFrame | None:
        last_ts = None if force_refresh else self.cache.last_timestamp(symbol, timeframe)

        if last_ts is None:
            # Full historical download
            date_from = datetime.now(UTC) - timedelta(days=years * 365)
            date_to   = datetime.now(UTC)
            logger.info(f"Full download: {symbol}/{timeframe} from {date_from.date()}")
            df = self._mt5.fetch_rates_range(broker_sym, timeframe, date_from, date_to)
        else:
            # Incremental: fetch since last bar (add one bar overlap to handle partial candles)
            tf_minutes = {"M15": 15, "H1": 60, "H4": 240, "D1": 1440}.get(timeframe, 60)
            fetch_from = last_ts - timedelta(minutes=tf_minutes * 2)
            date_to    = datetime.now(UTC)
            logger.debug(f"Incremental update: {symbol}/{timeframe} since {fetch_from}")
            df = self._mt5.fetch_rates_range(broker_sym, timeframe, fetch_from, date_to)

        if df is None or len(df) == 0:
            return self.cache.load(symbol, timeframe)

        df = self.validator.validate(df, symbol, timeframe)
        full_df = self.cache.append(symbol, timeframe, df)
        logger.info(f"Updated {symbol}/{timeframe}: {len(df)} new bars, {len(full_df)} total")
        return full_df

    def update_all(self, instruments: list, timeframes: list = None) -> dict:
        """Bulk update all instruments × timeframes. Returns {symbol: {tf: df}}."""
        if timeframes is None:
            timeframes = ["M15", "H1", "H4", "D1"]
        results = {}
        total_new = 0
        for symbol in instruments:
            results[symbol] = {}
            for tf in timeframes:
                try:
                    df = self.get_data(symbol, tf)
                    results[symbol][tf] = df
                    if df is not None:
                        total_new += 1
                except Exception as e:
                    logger.error(f"Error fetching {symbol}/{tf}: {e}")
                    results[symbol][tf] = None
        logger.info(f"Bulk update complete: {len(instruments)} instruments × {len(timeframes)} timeframes")
        return results

    def get_max_data(self, symbol: str, timeframe: str = "H1",
                     force_refresh: bool = False) -> pd.DataFrame | None:
        """
        Download the maximum available historical data for a symbol from MT5.
        Requests from 2000-01-01 — MT5 returns as far back as it has data
        (typically 10–20 years of H1 depending on the broker).
        Results are cached to Parquet; subsequent calls are incremental.
        Falls back to cached data if MT5 is unavailable.
        """
        broker_sym = self.broker_symbol(symbol)

        if self._mt5 and self._mt5.ensure_connected():
            last_ts = None if force_refresh else self.cache.last_timestamp(symbol, timeframe)

            if last_ts is None:
                date_from = datetime(2000, 1, 1, tzinfo=UTC)
                date_to   = datetime.now(UTC)
                logger.info(f"MAX history download: {symbol}/{timeframe} from {date_from.date()}")
                df = self._mt5.fetch_rates_range(broker_sym, timeframe, date_from, date_to)
            else:
                tf_minutes = {"M15": 15, "H1": 60, "H4": 240, "D1": 1440}.get(timeframe, 60)
                fetch_from = last_ts - timedelta(minutes=tf_minutes * 2)
                date_to    = datetime.now(UTC)
                logger.debug(f"Incremental update: {symbol}/{timeframe} since {fetch_from}")
                df = self._mt5.fetch_rates_range(broker_sym, timeframe, fetch_from, date_to)

            if df is not None and len(df) > 0:
                df       = self.validator.validate(df, symbol, timeframe)
                full_df  = self.cache.append(symbol, timeframe, df)
                logger.info(
                    f"MAX data {symbol}/{timeframe}: {len(df)} new bars, "
                    f"{len(full_df)} total ({full_df.index[0].date()} → {full_df.index[-1].date()})"
                )
                return full_df

        # Fall back to cache if MT5 unavailable
        cached = self.cache.load(symbol, timeframe)
        if cached is not None and len(cached) > 0:
            logger.info(f"Loaded {symbol}/{timeframe} from cache ({len(cached)} bars)")
            return cached

        logger.warning(f"No MT5 or cache for {symbol}/{timeframe} — using sample data")
        return self._generate_sample(symbol, timeframe, years=3)

    def get_symbol_info(self, symbol: str) -> dict | None:
        if self._mt5 and self._mt5.ensure_connected():
            return self._mt5.get_symbol_info(self.broker_symbol(symbol))
        return None

    def get_account_info(self) -> dict | None:
        if self._mt5 and self._mt5.ensure_connected():
            return self._mt5.get_account_info()
        return None

    @staticmethod
    def _generate_sample(symbol: str, timeframe: str, years: int) -> pd.DataFrame:
        gen = SampleDataGenerator()
        tf_min = {"M15": 15, "H1": 60, "H4": 240, "D1": 1440}.get(timeframe, 60)
        df = gen.generate(symbol, tf_min, years, seed=hash(symbol) % 2**31)
        # Ensure UTC timezone
        if df.index.tz is None:
            df.index = df.index.tz_localize(UTC)
        return df


# ── Sample Data Generator (unchanged, kept for fallback) ─────

class SampleDataGenerator:
    """
    Generate realistic OHLCV data for testing/development.
    Regime-switching model with intraday and day-of-week patterns.
    """

    PROFILES = {
        "EURUSD":  {"base": 1.0800, "daily_vol": 0.0060, "pip": 0.0001},
        "GBPUSD":  {"base": 1.2600, "daily_vol": 0.0080, "pip": 0.0001},
        "USDJPY":  {"base": 150.00, "daily_vol": 0.80,   "pip": 0.01},
        "USDCHF":  {"base": 0.8800, "daily_vol": 0.0050, "pip": 0.0001},
        "AUDUSD":  {"base": 0.6500, "daily_vol": 0.0055, "pip": 0.0001},
        "USDCAD":  {"base": 1.3600, "daily_vol": 0.0060, "pip": 0.0001},
        "NZDUSD":  {"base": 0.6100, "daily_vol": 0.0055, "pip": 0.0001},
        "EURGBP":  {"base": 0.8600, "daily_vol": 0.0045, "pip": 0.0001},
        "XAUUSD":  {"base": 2400.0, "daily_vol": 25.0,   "pip": 0.01},
        "XAGUSD":  {"base": 28.50,  "daily_vol": 0.55,   "pip": 0.001},
        "US30":    {"base": 39000,  "daily_vol": 350,    "pip": 1.0},
        "NAS100":  {"base": 17500,  "daily_vol": 250,    "pip": 0.1},
        "SP500":   {"base": 5200,   "daily_vol": 50,     "pip": 0.1},
        "DE40":    {"base": 18000,  "daily_vol": 160,    "pip": 0.1},
    }

    INTRADAY_PATTERN = {
        0: 0.3, 1: 0.25, 2: 0.3, 3: 0.4, 4: 0.35, 5: 0.3,
        6: 0.5, 7: 0.8,  8: 1.2, 9: 1.3, 10: 1.1, 11: 1.0,
        12: 0.9, 13: 1.3, 14: 1.5, 15: 1.4, 16: 1.1, 17: 0.8,
        18: 0.6, 19: 0.5, 20: 0.5, 21: 0.4, 22: 0.35, 23: 0.3,
    }

    DOW_PATTERN = {0: 0.85, 1: 1.0, 2: 1.05, 3: 1.1, 4: 1.0}

    def generate(self, symbol: str, timeframe_minutes: int = 60,
                 years: int = 3, seed: int = None) -> pd.DataFrame:
        if seed is not None:
            np.random.seed(seed)

        profile = self.PROFILES.get(symbol, self.PROFILES["EURUSD"])
        bars_per_day = 1440 // timeframe_minutes
        trading_days = int(years * 252)
        is_index = symbol in ["US30", "NAS100", "SP500", "DE40"]
        total_bars = trading_days * (bars_per_day if not is_index else int(bars_per_day * 0.6))

        # Regime switching
        regime = np.zeros(total_bars)
        current_regime = 0
        for i in range(total_bars):
            r = np.random.random()
            if current_regime == 0:
                if r < 0.02:   current_regime = 1
                elif r < 0.04: current_regime = 2
            else:
                if r < 0.05:   current_regime = 0
            regime[i] = current_regime

        hourly_vol = profile["daily_vol"] / np.sqrt(bars_per_day) / profile["base"]
        drift = np.where(regime == 1,  hourly_vol * 0.15,
                np.where(regime == 2, -hourly_vol * 0.15, 0))
        returns = drift + np.random.normal(0, hourly_vol, total_bars)
        returns = np.clip(returns, -0.05, 0.05)

        # Build dates
        start_date = datetime.now(UTC) - timedelta(days=years * 365)
        dates = []
        d = start_date
        bar_idx = 0
        while bar_idx < total_bars:
            if d.weekday() < 5:
                hour = d.hour
                dow = d.weekday()
                vol_mult = self.INTRADAY_PATTERN.get(hour, 0.5) * self.DOW_PATTERN.get(dow, 1.0)
                returns[bar_idx] *= vol_mult
                dates.append(d)
                bar_idx += 1
            d += timedelta(minutes=timeframe_minutes)
            if d.weekday() == 5:
                d += timedelta(days=2)

        prices = np.zeros(total_bars)
        prices[0] = profile["base"]
        for i in range(1, total_bars):
            prices[i] = prices[i - 1] * (1 + returns[i])

        opens  = np.zeros(total_bars)
        highs  = np.zeros(total_bars)
        lows   = np.zeros(total_bars)
        closes = prices.copy()

        opens[0] = prices[0]
        for i in range(1, total_bars):
            opens[i] = closes[i - 1] + np.random.normal(0, hourly_vol * profile["base"] * 0.1)
            bar_range = abs(closes[i] - opens[i])
            wick_up   = abs(np.random.exponential(bar_range * 0.3))
            wick_down = abs(np.random.exponential(bar_range * 0.3))
            highs[i] = max(opens[i], closes[i]) + wick_up
            lows[i]  = min(opens[i], closes[i]) - wick_down

        highs[0] = opens[0] * 1.001
        lows[0]  = opens[0] * 0.999

        base_vol = 1000
        volumes = np.random.poisson(base_vol, total_bars).astype(float)
        for i, dt in enumerate(dates):
            volumes[i] *= self.INTRADAY_PATTERN.get(dt.hour, 0.5) * (1 + abs(returns[i]) * 50)

        df = pd.DataFrame({
            "Open": opens, "High": highs, "Low": lows,
            "Close": closes, "Volume": volumes.astype(int),
        }, index=pd.DatetimeIndex(dates[:total_bars], name="time"))

        return df


# ── Public API (backwards-compatible) ─────────────────────────

_fetcher_instance: DataFetcher = None


def _get_fetcher(mt5_config: dict = None, symbol_map: dict = None,
                 cache_dir: str = "data_cache") -> DataFetcher:
    global _fetcher_instance
    if _fetcher_instance is None:
        _fetcher_instance = DataFetcher(
            mt5_config=mt5_config,
            cache_dir=cache_dir,
            symbol_map=symbol_map or {},
        )
    return _fetcher_instance


def load_data(symbol: str, timeframe: str = "H1", source: str = "sample",
              years: int = 3, csv_path: str = None,
              mt5_config: dict = None, symbol_map: dict = None) -> pd.DataFrame:
    """
    Universal data loader (backwards-compatible).
    source: 'mt5' | 'sample' | 'csv'
    """
    if source == "csv" and csv_path:
        df = pd.read_csv(csv_path, parse_dates=["time"], index_col="time")
        if df.index.tz is None:
            df.index = df.index.tz_localize(UTC)
        return df

    if source == "mt5":
        fetcher = _get_fetcher(mt5_config, symbol_map)
        if mt5_config and not fetcher._mt5:
            fetcher._mt5 = MT5Connection(mt5_config)
        df = fetcher.get_data(symbol, timeframe, years)
        if df is not None and len(df) > 0:
            return df
        logger.info(f"MT5 failed for {symbol}/{timeframe} — falling back to sample data")

    # Sample data
    gen = SampleDataGenerator()
    tf_min = {"M15": 15, "H1": 60, "H4": 240, "D1": 1440}.get(timeframe, 60)
    df = gen.generate(symbol, tf_min, years, seed=hash(symbol) % 2**31)
    if df.index.tz is None:
        df.index = df.index.tz_localize(UTC)
    return df


def load_multi_timeframe(symbol: str, source: str = "sample", years: int = 3,
                         mt5_config: dict = None, symbol_map: dict = None) -> dict:
    """Load data for all standard timeframes. Returns {tf: DataFrame}."""
    data = {}
    for tf in ["M15", "H1", "H4", "D1"]:
        data[tf] = load_data(symbol, tf, source, years, mt5_config=mt5_config, symbol_map=symbol_map)
    return data
