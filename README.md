# Statistical Edge Agent

A research project on **statistical edge discovery in intraday markets**: can simple,
rule-based market conditions (session behaviour, RSI extremes, distance from moving
averages, volatility exhaustion, day-of-week effects) predict short-term outcomes
better than chance, and do those results survive significance testing and
out-of-sample validation?

The project is built as a long-running agent on top of MetaTrader 5 price data. It
measures historical conditional probabilities, filters them through a statistical
pipeline, and logs the resulting hypothetical signals to a paper-trading database so
that backtested numbers can be compared with forward (unseen) data.

> **Research only. Not investment advice.** This code is an educational/research tool
> for studying significance testing and validation on financial time series. It runs
> in **paper mode by default** — no orders are sent unless live execution is explicitly
> enabled in both config and CLI. Historical statistics, even significant ones, do not
> imply future results. Use at your own risk.

---

## Research question and method

Instead of hard-coding trading rules, the agent asks of historical data:
*"When condition X has occurred, what happened next — and is that outcome
distinguishable from chance?"*

A condition (or combination of conditions) is kept only if it passes all of:

- **Minimum sample size** — at least 30 historical occurrences.
- **Binomial test** — p < 0.05 against the null hypothesis that the hit rate is 50%.
- **Multiple-comparison control** — Benjamini–Hochberg FDR (and Bonferroni) when
  screening many parameter combinations, to limit false discoveries
  (`stats_utils.py`).
- **Walk-forward validation** — chronological 70% in-sample / 30% out-of-sample split
  (no shuffling). The out-of-sample "decay" of the hit rate is reported and used to
  label results as ROBUST (< 10%), MODERATE (10–25%) or FRAGILE (> 25%).

Joint probabilities of combinations are **measured directly** by replaying history
(`analyzers/multi_condition.py`, `backtest.py`) rather than estimated by averaging
the individual conditions, which would overstate confidence.

### Null-hypothesis sandbox

Without an MT5 connection or cached data, the data layer generates **synthetic
random-walk OHLCV series** (`data_fetcher.py`, `_generate_sample`). This is useful as a
sanity check of the pipeline itself: on data with no structure, nothing should survive
the filters, and whatever does is a direct estimate of the pipeline's false-positive
rate.

---

## Architecture

```
MetaTrader 5 terminal (or synthetic data)
    │  copy_rates_range() — incremental, only bars since last cache timestamp
    ▼
Parquet cache (data_cache/)
    │  H1 / H4 / D1 frames
    ▼
Analyzers (analyzers/*)  ── weekly re-analysis builds the statistical parameters
    ▼
Signal detectors (7 independent conditions per instrument)
    │  one evaluation per closed H1 bar (de-duplicated)
    ▼
Confluence scoring (≥ 2 independent conditions)
    ▼
Quality gate (measured joint hit rate, sample size, p-value)
    ▼
Risk filters (event blackout, daily limits, correlation, position count)
    ▼
Paper log → SQLite          (default)
Live MT5 order              (only with LIVE_TRADING=True and --live)
    ▼
Reports (JSON), optional Telegram notifications, local Flask dashboard
```

### The seven conditions studied

| Condition | Hypothesis tested |
|---|---|
| **Weekly high/low day** | Is the weekly high/low more likely to form on specific weekdays than the uniform 20% baseline? |
| **Session continuation** | Does the active session (Asia / London / New York) continue or reverse the prior session's direction more often than chance? |
| **RSI extreme** | Do RSI extremes precede reversals more often than 50%? |
| **EMA bounce** | Does price touching EMA50/100/200 in the direction of the trend bounce more often than chance? |
| **Candle streak reversal** | Do long streaks of same-direction candles tend to reverse? |
| **Deviation from EMA** | Does a > 2σ stretch from EMA50 mean-revert reliably? |
| **ATR exhaustion** | After the day's range exceeds the average ATR, is further extension less likely? |

### Risk model (for the simulation)

For every candidate setup, `analyzers/risk_manager.py` evaluates a grid of stop/target
multiples of ATR (stop 0.5–2.5×, target 0.5–5.0× in 0.25 steps), breakeven triggers and
trailing stops, selecting by **out-of-sample** expectancy. Position size is derived from
a fixed fractional risk per trade. Defaults live in `config.py` (`RISK`).

---

## Project structure

```
├── agent.py              Orchestrator: scheduling, scan loop, weekly re-analysis
├── backtest.py           Bar-by-bar replay; per-condition and 2-/3-way combination stats
├── config.py             Instruments, risk limits, schedule; credentials via env vars
├── data_fetcher.py       MT5 connection, Parquet cache, incremental updates, synthetic data
├── stats_utils.py        Binomial tests, FDR/Bonferroni, walk-forward, Sharpe, drawdown
├── signal_generator.py   Condition detectors, confluence scoring, signal construction
├── executor.py           Paper/live execution, filters, position management (SQLite)
├── reporter.py           JSON reports and notifications
├── dashboard.py          Local Flask dashboard over the paper-trade database
├── fast_run.py, main.py  Batch analysis runners
├── templates/            Dashboard HTML
└── analyzers/
    ├── time_structure.py   Weekly/daily highs-lows, sessions, streaks, seasonality
    ├── volatility.py       ATR exhaustion, intraday profile, gaps
    ├── mean_reversion.py   EMA bounce, RSI extremes, multi-timeframe confluence
    ├── correlation.py      Cross-instrument correlation, risk-on/off proxy
    ├── regime.py           Market regime detection
    ├── price_structure.py  Swing structure
    ├── liquidity_sweep.py  Sweeps of prior highs/lows
    ├── candle_patterns.py  Candle pattern statistics
    ├── cot_analyzer.py     Commitment of Traders positioning
    ├── multi_condition.py  Measured joint probabilities of condition combinations
    ├── setup_templates.py  Named multi-condition setups
    ├── ml_optimizer.py     Optional scikit-learn optimizer (degrades gracefully)
    ├── risk_manager.py     Stop/target optimisation, breakeven/trailing, sizing
    └── strategy_scorer.py  Ranks candidate strategies
```

---

## Setup

Requirements: Python 3.11+. The `MetaTrader5` package (and a running MT5 terminal) is
**Windows-only**; on macOS/Linux the project runs on cached or synthetic data.

```bash
pip install -r requirements.txt
```

Credentials are read from environment variables only:

```bash
# Windows (MT5 data source)
set MT5_LOGIN=<your-login>
set MT5_PASSWORD=<your-password>
set MT5_SERVER=<your-broker-server>
set MT5_PATH=C:\Program Files\MetaTrader 5\terminal64.exe

# Optional notifications
set TELEGRAM_TOKEN=<bot-token>
set TELEGRAM_CHAT_ID=<chat-id>
```

If your broker uses symbol suffixes (e.g. `EURUSD.a`), adjust `SYMBOL_MAP` in
`config.py`.

## Usage

```bash
python backtest.py --symbol EURUSD          # one instrument
python backtest.py --years 5 --grid         # all instruments, stop/target grid search
python agent.py --weekly                    # rebuild statistical parameters and reports
python agent.py --once                      # single scan cycle, paper mode
python agent.py                             # persistent paper-mode agent
python dashboard.py                         # local dashboard on 127.0.0.1:5000
```

Backtest output has this format (values below are placeholders, not results):

```
  EURUSD
  Overall (<start> → <end>)
    Signals: <n>  |  WR: <x>%  |  E: <x>R  |  PF: <x>  |  MaxDD: <x>R  |  p=<x>
  Walk-forward  →  IS: <x>%  OOS: <x>%  (decay <x>%)  [ROBUST|MODERATE|FRAGILE]
  Conditions (sorted by expectancy):
    rsi_extreme      WR=<x>%  n=<n>  E=<x>R  p=<x>
```

| Field | Meaning |
|---|---|
| `WR` | Share of historical cases where the target was hit before the stop |
| `n` | Number of historical occurrences |
| `E` | Expectancy in R-multiples (risk units) |
| `p` | Binomial p-value vs. a 50% hit rate |
| `IS / OOS` | In-sample vs. out-of-sample hit rate |
| `decay` | Drop of the hit rate out of sample |

Outputs are written to `output/` (JSON reports, `paper_trades.db`) and `logs/`.

Live execution exists in `executor.py` for completeness but is disabled by default
(`LIVE_TRADING = False` in `config.py`) and additionally requires the `--live` flag and an
interactive confirmation. It is not the purpose of this project.

---

## Limitations

- **Multiple testing remains the main risk.** Even with FDR control, screening many
  conditions × instruments × parameters inflates false discoveries; the synthetic-data
  mode exists to measure this.
- **A single 70/30 split is a weak out-of-sample test.** Regime changes can make a
  "ROBUST" label stale; rolling/anchored walk-forward would be stronger.
- **Overlapping, correlated signals** (same session, correlated FX pairs) violate the
  independence assumption of the binomial test, so p-values are optimistic.
- **Execution is simplified**: spreads, slippage, swaps and gaps are modelled coarsely
  or not at all; broker data and server time zones differ.
- **Hit rate ≠ profitability.** Results should be judged by out-of-sample expectancy
  after costs, not by win rate.
- **Data quality** depends on the broker's MT5 history; all times are UTC and DST is not
  adjusted.

## License

No license is granted at this time; the code is published for reading and educational
reference.
