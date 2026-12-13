"""
Statistical Utilities
- Binomial significance testing
- Multiple comparison corrections (Bonferroni, FDR/Benjamini-Hochberg)
- Walk-forward train/test split
- Sharpe ratio, max drawdown, profit factor
- Expectancy calculation
"""
import numpy as np
import pandas as pd
from scipy import stats


# ── Significance Testing ──────────────────────────────────────

def binomial_test(wins: int, total: int, null_p: float = 0.5) -> float:
    """
    Two-sided binomial test against null hypothesis that true win rate = null_p.
    Returns p-value. Lower = more statistically significant.
    """
    if total < 1:
        return 1.0
    result = stats.binomtest(wins, total, null_p, alternative="two-sided")
    return float(result.pvalue)


def is_significant(wins: int, total: int, null_p: float = 0.5,
                   alpha: float = 0.05) -> bool:
    """Return True if result is statistically significant (p < alpha)."""
    if total < 30:
        return False
    return binomial_test(wins, total, null_p) < alpha


def z_score_edge(win_rate_pct: float, sample_size: int,
                 null_p: float = 0.50) -> float:
    """
    Z-score of observed win rate vs null hypothesis.
    Useful for quick confidence estimation.
    """
    if sample_size < 1:
        return 0.0
    p_obs = win_rate_pct / 100.0
    se = np.sqrt(null_p * (1 - null_p) / sample_size)
    if se == 0:
        return 0.0
    return (p_obs - null_p) / se


def confidence_from_z(z: float) -> int:
    """Convert z-score to qualitative confidence (0–100)."""
    z = abs(z)
    if z > 3.5: return 99
    if z > 3.0: return 95
    if z > 2.5: return 88
    if z > 2.0: return 78
    if z > 1.65: return 65
    if z > 1.0: return 45
    return 25


def confidence_score(edge_pct: float, sample_size: int,
                     min_samples: int = 30) -> int:
    """
    Combined confidence score 0-100 based on edge size and sample size.
    Returns 0 if sample_size < min_samples.
    """
    if sample_size < min_samples:
        return max(5, int(sample_size / min_samples * 25))
    z = z_score_edge(50 + edge_pct, sample_size)
    return confidence_from_z(z)


# ── Multiple Comparison Corrections ──────────────────────────

def bonferroni_correction(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """
    Bonferroni correction: adjusted threshold = alpha / n_tests.
    Returns list of booleans (True = significant after correction).
    """
    n = len(p_values)
    if n == 0:
        return []
    adjusted_alpha = alpha / n
    return [p < adjusted_alpha for p in p_values]


def fdr_correction(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """
    Benjamini-Hochberg FDR correction.
    Less conservative than Bonferroni; suitable for strategy screening.
    Returns list of booleans (True = significant after FDR correction).
    """
    n = len(p_values)
    if n == 0:
        return []
    # Sort p-values with original indices
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    significant = [False] * n
    for rank, (orig_idx, p) in enumerate(indexed, start=1):
        bh_threshold = (rank / n) * alpha
        if p <= bh_threshold:
            significant[orig_idx] = True
    # BH: once rejected, all lower p-values also rejected (step-up)
    # Implement proper step-up procedure
    accepted = False
    for rank in range(n, 0, -1):
        orig_idx, p = indexed[rank - 1]
        bh_threshold = (rank / n) * alpha
        if p <= bh_threshold:
            accepted = True
        if accepted:
            significant[indexed[rank - 1][0]] = True
    return significant


def filter_strategies_by_significance(strategies: list[dict],
                                       alpha: float = 0.05,
                                       use_fdr: bool = True) -> list[dict]:
    """
    Given a list of strategy dicts with 'win_rate' and 'sample_size',
    filter out those that don't survive multiple-comparison correction.
    """
    if not strategies:
        return []
    p_values = [
        binomial_test(
            int(s.get("win_rate", 50) / 100 * s.get("sample_size", 0)),
            s.get("sample_size", 0)
        )
        for s in strategies
    ]
    if use_fdr:
        significant = fdr_correction(p_values, alpha)
    else:
        significant = bonferroni_correction(p_values, alpha)
    return [s for s, sig in zip(strategies, significant) if sig]


# ── Walk-Forward Validation ───────────────────────────────────

def walk_forward_split(df: pd.DataFrame,
                       train_ratio: float = 0.70) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame into in-sample (train) and out-of-sample (test) sets.
    Split is time-based (no shuffling).
    Returns (train_df, test_df).
    """
    if df is None or len(df) == 0:
        return df, df
    split_idx = int(len(df) * train_ratio)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def walk_forward_windows(df: pd.DataFrame, n_windows: int = 4,
                         train_ratio: float = 0.70) -> list[tuple]:
    """
    Expanding-window walk-forward analysis.
    Yields (train_df, test_df) for each window.
    """
    window_size = len(df) // n_windows
    windows = []
    for i in range(1, n_windows + 1):
        end_idx = i * window_size
        if end_idx > len(df):
            break
        chunk = df.iloc[:end_idx]
        train, test = walk_forward_split(chunk, train_ratio)
        windows.append((train, test))
    return windows


def validate_out_of_sample(is_results: dict, oos_results: dict,
                            tolerance: float = 0.20) -> dict:
    """
    Compare in-sample vs out-of-sample strategy metrics.
    Returns validation summary with pass/fail for each strategy.
    """
    validation = {}
    for strat_name, is_data in is_results.items():
        oos_data = oos_results.get(strat_name)
        if oos_data is None:
            validation[strat_name] = {"pass": False, "reason": "not_found_in_oos"}
            continue
        is_wr  = is_data.get("win_rate", 50)
        oos_wr = oos_data.get("win_rate", 50)
        is_exp  = is_data.get("expectancy", 0)
        oos_exp = oos_data.get("expectancy", 0)
        # Strategy passes if OOS win rate is within tolerance of IS win rate
        # and OOS expectancy is positive
        wr_diff = abs(is_wr - oos_wr) / max(is_wr, 1)
        passes = (wr_diff <= tolerance) and (oos_exp > 0)
        validation[strat_name] = {
            "pass": passes,
            "is_win_rate": is_wr,
            "oos_win_rate": oos_wr,
            "win_rate_decay_pct": round(wr_diff * 100, 1),
            "is_expectancy": is_exp,
            "oos_expectancy": oos_exp,
            "reason": "ok" if passes else (
                "negative_oos_expectancy" if oos_exp <= 0 else "excessive_decay"
            ),
        }
    return validation


# ── Performance Metrics ───────────────────────────────────────

def sharpe_ratio(trade_returns_r: list[float], risk_free_r: float = 0.0) -> float:
    """
    Sharpe ratio from a list of trade returns expressed in R multiples.
    risk_free_r: expected return per trade under risk-free conditions (usually 0).
    """
    if len(trade_returns_r) < 2:
        return 0.0
    arr = np.array(trade_returns_r, dtype=float)
    excess = arr - risk_free_r
    std = np.std(excess, ddof=1)
    if std == 0:
        return 0.0
    return float(np.mean(excess) / std)


def annualized_sharpe(trade_returns_r: list[float],
                      trades_per_year: float = 52.0) -> float:
    """Annualized Sharpe ratio (scaled by sqrt of trades per year)."""
    sr = sharpe_ratio(trade_returns_r)
    return sr * np.sqrt(trades_per_year)


def max_drawdown_r(trade_returns_r: list[float]) -> float:
    """
    Maximum drawdown expressed in R units.
    Measures the worst peak-to-trough equity drop in R multiples.
    """
    if len(trade_returns_r) < 2:
        return 0.0
    equity = np.cumsum([0.0] + list(trade_returns_r))
    peak = np.maximum.accumulate(equity)
    drawdown = peak - equity
    return float(np.max(drawdown))


def profit_factor(trade_returns_r: list[float]) -> float:
    """
    Profit factor = gross wins / gross losses.
    > 1.0 is profitable; > 1.5 is good; > 2.0 is excellent.
    """
    gains  = sum(r for r in trade_returns_r if r > 0)
    losses = sum(abs(r) for r in trade_returns_r if r < 0)
    if losses == 0:
        return float("inf") if gains > 0 else 1.0
    return round(gains / losses, 3)


def expectancy_r(win_rate: float, rr_ratio: float) -> float:
    """
    Expected return per trade in R multiples.
    win_rate: fraction (0.0–1.0), rr_ratio: TP/SL multiple.
    """
    return (win_rate * rr_ratio) - ((1 - win_rate) * 1.0)


def max_consecutive_losses(trade_results: list[bool]) -> int:
    """Return the maximum number of consecutive losing trades."""
    max_consec = 0
    current = 0
    for win in trade_results:
        if not win:
            current += 1
            max_consec = max(max_consec, current)
        else:
            current = 0
    return max_consec


def full_backtest_metrics(trade_returns_r: list[float],
                          trades_per_year: float = 52.0) -> dict:
    """
    Compute all key metrics for a list of trade R-multiples.
    Returns a dict suitable for JSON output.
    """
    if len(trade_returns_r) < 5:
        return {"insufficient_data": True, "sample_size": len(trade_returns_r)}

    arr = np.array(trade_returns_r, dtype=float)
    wins = [r for r in arr if r > 0]
    losses = [r for r in arr if r < 0]
    win_rate = len(wins) / len(arr)
    wins_bool = [r > 0 for r in arr]

    pvalue = binomial_test(len(wins), len(arr))

    return {
        "sample_size":             len(arr),
        "win_rate":                round(win_rate * 100, 1),
        "avg_win_r":               round(np.mean(wins), 3) if wins else 0.0,
        "avg_loss_r":              round(np.mean(losses), 3) if losses else 0.0,
        "expectancy_per_trade_r":  round(float(np.mean(arr)), 4),
        "profit_factor":           profit_factor(list(arr)),
        "sharpe_ratio":            round(sharpe_ratio(list(arr)), 3),
        "annualized_sharpe":       round(annualized_sharpe(list(arr), trades_per_year), 3),
        "max_drawdown_r":          round(max_drawdown_r(list(arr)), 2),
        "max_consecutive_losses":  max_consecutive_losses(wins_bool),
        "total_return_r":          round(float(np.sum(arr)), 2),
        "p_value":                 round(pvalue, 4),
        "statistically_significant": pvalue < 0.05,
    }
