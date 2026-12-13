"""
Market Statistical Analyzer - Main Runner
Orchestrates data loading, analysis, and report generation.
"""
import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_fetcher import load_data, SampleDataGenerator
from analyzers import (
    TimeStructureAnalyzer, VolatilityAnalyzer,
    MeanReversionAnalyzer, CorrelationAnalyzer, StrategyScorer
)
from config import ALL_INSTRUMENTS, SESSIONS


def analyze_instrument(symbol, source="sample", years=3):
    """Run full analysis suite on a single instrument"""
    print(f"  ▸ Loading {symbol} data...")
    df_h1 = load_data(symbol, "H1", source, years)
    df_h4 = load_data(symbol, "H4", source, years)

    print(f"  ▸ Analyzing time structure...")
    time_analyzer = TimeStructureAnalyzer(SESSIONS)
    time_results = time_analyzer.analyze_all(df_h1)

    print(f"  ▸ Analyzing volatility...")
    vol_analyzer = VolatilityAnalyzer(SESSIONS)
    vol_results = vol_analyzer.analyze_all(df_h1)

    print(f"  ▸ Analyzing mean reversion / momentum...")
    mr_analyzer = MeanReversionAnalyzer()
    mr_results = mr_analyzer.analyze_all(df_h1, df_h4)

    print(f"  ▸ Scoring strategies...")
    scorer = StrategyScorer()
    strategies = scorer.score_instrument(symbol, time_results, vol_results, mr_results)
    report = scorer.generate_report(symbol, strategies)

    return {
        "report": report,
        "time_structure": time_results,
        "volatility": vol_results,
        "mean_reversion": mr_results
    }


def analyze_correlations(data_dict):
    """Run correlation analysis across all instruments"""
    print("  ▸ Analyzing cross-instrument correlations...")
    corr_analyzer = CorrelationAnalyzer()
    return corr_analyzer.analyze_all(data_dict)


def run_full_analysis(instruments=None, source="sample", years=3):
    """Run complete analysis suite"""
    if instruments is None:
        instruments = ALL_INSTRUMENTS

    print(f"╔═══════════════════════════════════════════════╗")
    print(f"║  Market Statistical Analyzer                  ║")
    print(f"║  Instruments: {len(instruments):3d}                            ║")
    print(f"║  Source: {source:<10s}                         ║")
    print(f"╚═══════════════════════════════════════════════╝")
    print()

    results = {}
    data_dict = {}

    for i, symbol in enumerate(instruments):
        print(f"[{i+1}/{len(instruments)}] Analyzing {symbol}...")
        results[symbol] = analyze_instrument(symbol, source, years)

        # Also load data for correlation analysis
        data_dict[symbol] = load_data(symbol, "H1", source, years)
        print(f"  ✓ {symbol} complete — Grade: {results[symbol]['report']['overall_grade']}")
        print()

    # Cross-instrument analysis
    if len(instruments) > 1:
        print(f"[CROSS] Running correlation analysis...")
        corr_results = analyze_correlations(data_dict)
        results["_correlations"] = corr_results
        print(f"  ✓ Correlation analysis complete")
        print()

    # Summary
    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)
    for symbol in instruments:
        r = results[symbol]["report"]
        top_strat = r["top_strategies"][0] if r["top_strategies"] else None
        top_name = top_strat["name"] if top_strat else "N/A"
        top_edge = top_strat["edge_pct"] if top_strat else 0
        print(f"  {symbol:8s}  Grade: {r['overall_grade']}  |  "
              f"Best: {top_name} (edge: {top_edge}%)")

    return results


def save_results(results, path="output/analysis_results.json"):
    """Save results to JSON for dashboard consumption"""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Clean up non-serializable values
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean(v) for v in obj]
        elif isinstance(obj, (int, float)):
            if obj != obj:  # NaN check
                return None
            if abs(obj) == float('inf'):
                return None
            return obj
        else:
            return obj

    cleaned = clean(results)

    with open(path, 'w') as f:
        json.dump(cleaned, f, indent=2, default=str)

    print(f"\n✓ Results saved to {path}")
    return path


if __name__ == "__main__":
    # Run analysis on selected instruments
    instruments = [
        "EURUSD", "GBPUSD", "USDJPY", "USDCHF",
        "XAUUSD", "XAGUSD",
        "US30", "NAS100", "SP500", "DE40"
    ]

    results = run_full_analysis(instruments, source="sample", years=3)
    save_results(results)
