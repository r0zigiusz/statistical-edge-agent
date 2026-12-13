"""
COT (Commitment of Traders) Analyzer
Data source: CFTC — free weekly publication every Friday ~15:30 ET.

Two fetch methods (tried in order):
  1. `cot-reports` library (pip install cot-reports) — wraps CFTC downloads
  2. Direct CFTC CSV download (no dependencies beyond requests + pandas)

Relevant contracts mapped to our instruments:
  EURUSD → "EURO FX"
  GBPUSD → "BRITISH POUND"
  USDJPY → "JAPANESE YEN"
  USDCHF → "SWISS FRANC"
  AUDUSD → "AUSTRALIAN DOLLAR"
  USDCAD → "CANADIAN DOLLAR"
  NZDUSD → "NEW ZEALAND DOLLAR"
  XAUUSD → "GOLD - CHICAGO MERCANTILE EXCHANGE"
  XAGUSD → "SILVER - CHICAGO MERCANTILE EXCHANGE"

What we compute:
  - Net non-commercial (speculative) position: longs - shorts
  - Net position as % of open interest (normalised positioning)
  - 52-week z-score of net position (extreme positioning detector)
  - Positioning bias: EXTREME_LONG (>1.5σ), LONG_LEANING, NEUTRAL, SHORT_LEANING, EXTREME_SHORT
  - Flip signal: net position crossed zero in last 2 weeks (positioning reversal)
"""
import logging
import os
import io
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
UTC = timezone.utc

# ── Contract name mapping ─────────────────────────────────────
# Maps our symbol → COT market name (as it appears in CFTC data)
COT_SYMBOL_MAP = {
    "EURUSD": "EURO FX",
    "GBPUSD": "BRITISH POUND",
    "USDJPY": "JAPANESE YEN",
    "USDCHF": "SWISS FRANC",
    "AUDUSD": "AUSTRALIAN DOLLAR",
    "USDCAD": "CANADIAN DOLLAR",
    "NZDUSD": "NEW ZEALAND DOLLAR",
    "XAUUSD": "GOLD",
    "XAGUSD": "SILVER",
    # Indices have no direct COT equivalent; skip
}

# Columns in the CFTC legacy financial futures CSV we need
_COT_COLS = {
    "Market_and_Exchange_Names": "market",
    "As_of_Date_in_Form_YYMMDD": "date_str",
    "NonComm_Positions_Long_All": "nc_long",
    "NonComm_Positions_Short_All": "nc_short",
    "Open_Interest_All": "open_interest",
}

# CFTC URL for current-year disaggregated financial futures CSV (legacy format)
_CFTC_FIN_URL = "https://www.cftc.gov/files/dea/history/fin_fut_txt_{year}.zip"
_CFTC_CURRENT_URL = "https://www.cftc.gov/dea/futures/deacmesf.htm"   # landing page, not direct CSV

# Direct CSV download URL (legacy futures, current year)
_CFTC_CSV_URL = "https://www.cftc.gov/files/dea/history/fut_disagg_txt_{year}.zip"


def _fetch_via_cot_library() -> pd.DataFrame | None:
    """
    Try to fetch COT data via the cot-reports library.
    Returns a raw DataFrame or None if the library is not installed.
    """
    try:
        import cot_reports as cot
        # "legacy_fut" = legacy futures, "FIN" = financial futures
        df = cot.cot_year(cot_report_type="legacy_fut")
        if df is not None and len(df) > 0:
            logger.info(f"COT data fetched via cot-reports library: {len(df)} rows")
            return df
    except ImportError:
        logger.debug("cot-reports not installed. pip install cot-reports")
    except Exception as e:
        logger.debug(f"cot-reports fetch error: {e}")
    return None


def _fetch_via_direct_download(year: int | None = None,
                                cache_dir: str = "data_cache/cot") -> pd.DataFrame | None:
    """
    Download the COT legacy futures CSV directly from CFTC.
    Falls back to cached file if download fails.
    """
    try:
        import requests
    except ImportError:
        logger.debug("requests not installed — cannot fetch COT data directly")
        return None

    year = year or datetime.now(UTC).year
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    zip_file = cache_path / f"cot_legacy_{year}.zip"
    csv_file = cache_path / f"cot_legacy_{year}.csv"

    # Check if we have a fresh cached file (< 7 days old)
    if csv_file.exists():
        age_days = (datetime.now(UTC) - datetime.fromtimestamp(
            csv_file.stat().st_mtime, tz=UTC)).days
        if age_days < 7:
            logger.debug(f"COT: using cached CSV ({age_days} days old)")
            return _load_cot_csv(csv_file)

    url = _CFTC_CSV_URL.format(year=year)
    logger.info(f"Downloading COT data from CFTC: {url}")
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        zip_file.write_bytes(resp.content)

        import zipfile
        with zipfile.ZipFile(zip_file) as zf:
            names = zf.namelist()
            txt_files = [n for n in names if n.lower().endswith(".txt")]
            if not txt_files:
                logger.warning(f"COT ZIP has no .txt files: {names}")
                return None
            with zf.open(txt_files[0]) as f:
                content = f.read()
            csv_file.write_bytes(content)

        logger.info(f"COT data saved to {csv_file}")
        return _load_cot_csv(csv_file)

    except Exception as e:
        logger.warning(f"COT download failed: {e}")
        # Fallback to last year's cached data
        if not csv_file.exists():
            prev_csv = cache_path / f"cot_legacy_{year - 1}.csv"
            if prev_csv.exists():
                logger.info(f"Using prior year COT data: {prev_csv}")
                return _load_cot_csv(prev_csv)
        return None


def _load_cot_csv(path: Path) -> pd.DataFrame | None:
    """Load and minimally clean a CFTC legacy COT CSV file."""
    try:
        df = pd.read_csv(path, low_memory=False)
        return df
    except Exception as e:
        logger.error(f"Failed to parse COT CSV {path}: {e}")
        return None


def _extract_symbol_series(raw_df: pd.DataFrame, cot_market_name: str) -> pd.DataFrame | None:
    """
    From the raw COT DataFrame, extract the time series for a specific market.
    Returns a DataFrame with columns: date, net_nc, net_nc_pct_oi, open_interest
    """
    if raw_df is None or len(raw_df) == 0:
        return None

    # Try to find the market name column (varies slightly across file versions)
    name_col = None
    for col in raw_df.columns:
        if "market" in col.lower() or "name" in col.lower():
            name_col = col
            break
    if name_col is None:
        logger.warning("COT: cannot find market name column")
        return None

    # Filter to matching market
    mask = raw_df[name_col].str.upper().str.contains(
        cot_market_name.upper(), na=False
    )
    subset = raw_df[mask].copy()
    if len(subset) == 0:
        logger.debug(f"COT: no rows found for '{cot_market_name}'")
        return None

    # Find date column
    date_col = None
    for col in raw_df.columns:
        c = col.lower()
        if "date" in c or "as_of" in c:
            date_col = col
            break

    # Find non-commercial long/short columns
    nc_long_col = nc_short_col = oi_col = None
    for col in raw_df.columns:
        c = col.lower()
        if "noncomm" in c and "long" in c and "all" in c:
            nc_long_col = col
        elif "noncomm" in c and "short" in c and "all" in c:
            nc_short_col = col
        elif "open_interest" in c or ("open" in c and "interest" in c):
            oi_col = col

    if not all([date_col, nc_long_col, nc_short_col]):
        logger.warning(f"COT: missing required columns in data")
        return None

    result = pd.DataFrame()

    try:
        # Parse dates — CFTC uses YYMMDD or YYYY-MM-DD format
        raw_dates = subset[date_col].astype(str)
        parsed    = pd.to_datetime(raw_dates, errors="coerce",
                                   format="%y%m%d" if len(raw_dates.iloc[0]) == 6 else None)
        if parsed.isna().all():
            parsed = pd.to_datetime(raw_dates, errors="coerce")
        result["date"] = parsed.values
    except Exception:
        result["date"] = pd.to_datetime(subset[date_col], errors="coerce").values

    result["nc_long"]       = pd.to_numeric(subset[nc_long_col].values,  errors="coerce")
    result["nc_short"]      = pd.to_numeric(subset[nc_short_col].values, errors="coerce")
    result["open_interest"] = (pd.to_numeric(subset[oi_col].values, errors="coerce")
                                if oi_col else np.nan)

    result = result.dropna(subset=["date", "nc_long", "nc_short"])
    result = result.sort_values("date").reset_index(drop=True)

    result["net_nc"]       = result["nc_long"] - result["nc_short"]
    result["net_nc_pct_oi"] = np.where(
        result["open_interest"] > 0,
        result["net_nc"] / result["open_interest"] * 100,
        np.nan
    )
    return result


# ── COT Signal Computation ────────────────────────────────────

def _classify_positioning(z_score: float) -> str:
    if z_score >=  1.5: return "EXTREME_LONG"
    if z_score >=  0.75: return "LONG_LEANING"
    if z_score <= -1.5: return "EXTREME_SHORT"
    if z_score <= -0.75: return "SHORT_LEANING"
    return "NEUTRAL"


def compute_cot_signal(series: pd.DataFrame,
                        lookback_weeks: int = 52) -> dict:
    """
    Given the time series for a single market, compute:
    - Current net non-commercial position
    - Net as % of OI
    - 52-week z-score
    - Positioning bias label
    - Whether there was a net-position sign flip in last 2 weeks
    - Contrarian signal: is positioning so extreme that a reversal is likely?

    Returns a dict suitable for use as a signal filter.
    """
    if series is None or len(series) < 5:
        return {"insufficient_data": True}

    series = series.tail(lookback_weeks).copy()
    net    = series["net_nc"]
    pct_oi = series["net_nc_pct_oi"]

    current_net    = float(net.iloc[-1])
    current_pct_oi = float(pct_oi.iloc[-1]) if not pd.isna(pct_oi.iloc[-1]) else None
    current_date   = series["date"].iloc[-1]

    # Z-score of current net position vs trailing 52 weeks
    mean_net = float(net.mean())
    std_net  = float(net.std())
    z_score  = (current_net - mean_net) / std_net if std_net > 0 else 0.0

    positioning_bias = _classify_positioning(z_score)

    # Flip: net changed sign in last 2 data points
    flip = False
    if len(series) >= 3:
        prev_net  = float(net.iloc[-2])
        prev2_net = float(net.iloc[-3])
        flip = (np.sign(current_net) != np.sign(prev_net) or
                np.sign(prev_net) != np.sign(prev2_net))

    # Contrarian signal: extreme positioning suggests the trade is crowded;
    # fade the crowd when z-score is beyond 2σ in either direction
    contrarian_direction = None
    if z_score >= 2.0:
        contrarian_direction = "short"   # crowd is max long → fade
    elif z_score <= -2.0:
        contrarian_direction = "long"    # crowd is max short → fade

    # COT filter: should we allow long or short signals on this instrument?
    # Extreme long positioning suppresses further longs (crowded)
    allow_long  = positioning_bias not in ("EXTREME_LONG",)
    allow_short = positioning_bias not in ("EXTREME_SHORT",)

    return {
        "as_of_date":           str(current_date)[:10] if current_date is not None else None,
        "net_nc_position":      int(current_net),
        "net_nc_pct_oi":        round(current_pct_oi, 2) if current_pct_oi else None,
        "z_score_52w":          round(z_score, 2),
        "positioning_bias":     positioning_bias,
        "flip_detected":        flip,
        "contrarian_direction": contrarian_direction,
        "allow_long_signals":   allow_long,
        "allow_short_signals":  allow_short,
        "52w_mean_net":         round(mean_net, 0),
        "52w_std_net":          round(std_net, 0),
    }


# ── Main Analyzer Class ───────────────────────────────────────

class COTAnalyzer:
    """
    Fetches, parses, and analyzes CFTC Commitment of Traders data.
    Produces per-symbol positioning signals used to filter or add confluence.

    Usage:
        analyzer = COTAnalyzer(cache_dir="data_cache/cot")
        cot_dict = analyzer.analyze_all()
        # cot_dict["EURUSD"] → {z_score_52w, positioning_bias, allow_long_signals, …}

    Fetch priority:
      1. cot-reports Python library (pip install cot-reports)
      2. Direct CFTC CSV download
      3. Stale cached file from prior week
    """

    def __init__(self,
                 symbol_map: dict[str, str] | None = None,
                 cache_dir: str = "data_cache/cot",
                 lookback_weeks: int = 52):
        self.symbol_map    = symbol_map or COT_SYMBOL_MAP
        self.cache_dir     = cache_dir
        self.lookback_weeks = lookback_weeks
        self._raw_df: pd.DataFrame | None = None
        self._fetched_at: datetime | None = None

    def fetch(self) -> bool:
        """
        Fetch raw COT data. Returns True on success.
        Data is cached internally for the lifetime of the session.
        """
        # Avoid re-fetching if data is < 24 hours old
        if (self._raw_df is not None and self._fetched_at is not None and
                (datetime.now(UTC) - self._fetched_at).total_seconds() < 86400):
            return True

        # Try library first
        df = _fetch_via_cot_library()

        # Fall back to direct download
        if df is None:
            df = _fetch_via_direct_download(cache_dir=self.cache_dir)

        # Also try prior year if current year download fails early in the year
        if df is None:
            current_year = datetime.now(UTC).year
            df = _fetch_via_direct_download(year=current_year - 1,
                                             cache_dir=self.cache_dir)

        if df is not None:
            self._raw_df     = df
            self._fetched_at = datetime.now(UTC)
            logger.info(f"COT data loaded: {len(df)} rows")
            return True

        logger.warning("COT data unavailable — all fetch methods failed")
        return False

    def analyze_symbol(self, symbol: str) -> dict:
        """
        Analyze COT positioning for a single instrument.
        Returns a positioning signal dict.
        """
        cot_name = self.symbol_map.get(symbol)
        if not cot_name:
            return {"not_tracked": True, "reason": f"{symbol} has no COT contract mapping"}

        if self._raw_df is None:
            if not self.fetch():
                return {"unavailable": True}

        series = _extract_symbol_series(self._raw_df, cot_name)
        if series is None or len(series) == 0:
            return {"unavailable": True, "reason": f"No COT data found for {cot_name}"}

        return compute_cot_signal(series, self.lookback_weeks)

    def analyze_all(self, symbols: list[str] | None = None) -> dict[str, dict]:
        """
        Analyze COT data for all tracked instruments.
        Returns {symbol: cot_signal_dict}.
        """
        if not self.fetch():
            logger.warning("COT analysis skipped: data unavailable")
            return {}

        targets = symbols or list(self.symbol_map.keys())
        results = {}
        for symbol in targets:
            try:
                results[symbol] = self.analyze_symbol(symbol)
            except Exception as e:
                logger.error(f"COT analysis error for {symbol}: {e}")
                results[symbol] = {"error": str(e)}

        # Summary statistics
        n_extreme_long  = sum(1 for r in results.values()
                              if r.get("positioning_bias") == "EXTREME_LONG")
        n_extreme_short = sum(1 for r in results.values()
                              if r.get("positioning_bias") == "EXTREME_SHORT")
        if n_extreme_long > 0 or n_extreme_short > 0:
            logger.info(
                f"COT: {n_extreme_long} instruments with extreme long positioning, "
                f"{n_extreme_short} with extreme short positioning"
            )

        return results

    @staticmethod
    def filter_signal(signal: dict, cot_data: dict | None) -> tuple[bool, str]:
        """
        Given a signal dict and the COT data for the same symbol,
        return (allow: bool, reason: str).

        Blocks the signal if:
        - COT shows extreme positioning in the same direction as the signal
          (crowd is already max positioned — risk of reversal)
        Adds information if COT shows:
        - Contrarian setup (COT direction matches signal)
        - Flip (potential trend change)
        """
        if not cot_data or cot_data.get("unavailable") or cot_data.get("not_tracked"):
            return True, "COT data unavailable — not filtered"

        direction = signal.get("direction", "").upper()
        bias      = cot_data.get("positioning_bias", "NEUTRAL")

        # Block if crowd is maximally positioned in same direction as our signal
        if direction == "LONG" and bias == "EXTREME_LONG":
            return False, f"COT EXTREME_LONG positioning (z={cot_data.get('z_score_52w')}) — crowd overextended"

        if direction == "SHORT" and bias == "EXTREME_SHORT":
            return False, f"COT EXTREME_SHORT positioning (z={cot_data.get('z_score_52w')}) — crowd overextended"

        # Allow signal, add context
        reason = f"COT: {bias} (z={cot_data.get('z_score_52w', 0):.1f})"
        if cot_data.get("flip_detected"):
            reason += " | positioning flip detected"
        return True, reason
