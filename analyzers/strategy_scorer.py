"""
Strategy Scorer & Signal Generator
Combines all analysis modules into composite scores and actionable signals.
"""
import numpy as np
from datetime import datetime


class StrategyScorer:

    def score_instrument(self, symbol, time_results, vol_results, mr_results):
        """
        Generate composite strategy scores for a single instrument.
        Returns ranked strategies with expected edge.
        """
        strategies = []

        # ── Strategy 1: Session-Based Direction ──
        session = time_results.get("session_behavior", {})
        for sess_name, data in session.items():
            if "continuation_rate" in data:
                edge = data["continuation_rate"] - 50
                if abs(edge) > 5:
                    strategies.append({
                        "name": f"Session {'Continuation' if edge > 0 else 'Correction'} - {sess_name}",
                        "type": "time_structure",
                        "description": f"{sess_name} {'continues' if edge > 0 else 'corrects'} previous session {abs(edge):.1f}% more often than random",
                        "edge_pct": round(abs(edge), 1),
                        "win_rate": round(max(data["continuation_rate"], data["correction_rate"]), 1),
                        "sample_size": data.get("total_days", 0),
                        "action": "trade_with_trend" if edge > 0 else "fade_previous_session",
                        "confidence": self._confidence(abs(edge), data.get("total_days", 0))
                    })

        # ── Strategy 2: Weekly High/Low Day ──
        weekly = time_results.get("weekly_hl", {})
        high_dist = weekly.get("high_day_distribution", {})
        low_dist = weekly.get("low_day_distribution", {})
        for day, data in high_dist.items():
            if data["pct"] > 25:  # significantly above 20% (random)
                strategies.append({
                    "name": f"Weekly High on {day}",
                    "type": "time_structure",
                    "description": f"Weekly high occurs on {day} in {data['pct']}% of weeks (random=20%)",
                    "edge_pct": round(data["pct"] - 20, 1),
                    "win_rate": data["pct"],
                    "sample_size": weekly.get("total_weeks", 0),
                    "action": f"look_for_shorts_on_{day.lower()}",
                    "confidence": self._confidence(data["pct"] - 20, weekly.get("total_weeks", 0))
                })

        # ── Strategy 3: ATR Exhaustion ──
        atr_exh = vol_results.get("atr_exhaustion", {})
        for level, data in atr_exh.items():
            if data.get("reversal_rate", 0) > 55:
                strategies.append({
                    "name": f"ATR Exhaustion Fade ({level})",
                    "type": "volatility",
                    "description": f"After {level} ATR used, reversal occurs {data['reversal_rate']}% of the time",
                    "edge_pct": round(data["reversal_rate"] - 50, 1),
                    "win_rate": data["reversal_rate"],
                    "sample_size": data.get("sample_size", 0),
                    "action": "fade_after_atr_exhaustion",
                    "confidence": self._confidence(data["reversal_rate"] - 50, data.get("sample_size", 0)),
                    "avg_remaining_move": data.get("avg_remaining_move_atr", 0)
                })

        # ── Strategy 4: Volatility Compression Breakout ──
        compression = vol_results.get("compression_expansion", {})
        for period, data in compression.items():
            if data.get("expansion_probability", 0) > 55:
                strategies.append({
                    "name": f"Compression Breakout ({period})",
                    "type": "volatility",
                    "description": f"After {period} compression, expansion probability: {data['expansion_probability']}%",
                    "edge_pct": round(data["expansion_probability"] - 50, 1),
                    "win_rate": data["expansion_probability"],
                    "sample_size": data.get("occurrences", 0),
                    "action": "trade_breakout_after_compression",
                    "confidence": self._confidence(data["expansion_probability"] - 50, data.get("occurrences", 0))
                })

        # ── Strategy 5: EMA Bounce ──
        ema = mr_results.get("ema_bounce", {})
        for ema_name, data in ema.items():
            if isinstance(data, dict) and "bounce_rate" in data:
                if data["bounce_rate"] > 55:
                    strategies.append({
                        "name": f"{ema_name} Bounce",
                        "type": "mean_reversion",
                        "description": f"Price bounces off {ema_name} in {data['bounce_rate']}% of touches",
                        "edge_pct": round(data["bounce_rate"] - 50, 1),
                        "win_rate": data["bounce_rate"],
                        "sample_size": data.get("total_touches", 0),
                        "action": "buy_at_ema_in_uptrend",
                        "confidence": self._confidence(data["bounce_rate"] - 50, data.get("total_touches", 0))
                    })

        # ── Strategy 6: RSI Extremes ──
        rsi = mr_results.get("rsi_extremes", {})
        for level, data in rsi.items():
            if data.get("reversal_rate", 0) > 55:
                strategies.append({
                    "name": f"RSI Reversal ({level})",
                    "type": "mean_reversion",
                    "description": f"At {level}, reversal rate: {data['reversal_rate']}%",
                    "edge_pct": round(data["reversal_rate"] - 50, 1),
                    "win_rate": data["reversal_rate"],
                    "sample_size": data.get("occurrences", 0),
                    "action": data.get("signal_type", ""),
                    "confidence": self._confidence(data["reversal_rate"] - 50, data.get("occurrences", 0))
                })

        # ── Strategy 7: Correction Ratio Trading ──
        correction = mr_results.get("correction_ratios", {})
        if not correction.get("insufficient_data"):
            reaches = correction.get("reaches_level", {})
            median_ratio = correction.get("median_correction_ratio", 0)
            if median_ratio > 0:
                closest_fib = min([0.382, 0.5, 0.618, 0.786, 1.0], key=lambda x: abs(x - median_ratio))
                strategies.append({
                    "name": f"Correction to {closest_fib*100:.1f}% Level",
                    "type": "mean_reversion",
                    "description": f"Median correction depth is {median_ratio:.1%}. Closest fib: {closest_fib:.1%}",
                    "edge_pct": round(abs(median_ratio - 0.5) * 100, 1),
                    "win_rate": reaches.get(f"{closest_fib*100:.1f}%", {}).get("probability", 50),
                    "sample_size": correction.get("total_moves", 0),
                    "action": f"enter_at_{closest_fib*100:.0f}pct_correction",
                    "confidence": self._confidence(10, correction.get("total_moves", 0))
                })

        # ── Strategy 8: Momentum Follow-Through ──
        momentum = mr_results.get("momentum_followthrough", {})
        if not momentum.get("insufficient_data"):
            if momentum.get("continuation_3bar", 0) > 55:
                strategies.append({
                    "name": "Large Candle Momentum",
                    "type": "momentum",
                    "description": f"After large candle, {momentum['continuation_3bar']}% continue in 3 bars",
                    "edge_pct": round(momentum["continuation_3bar"] - 50, 1),
                    "win_rate": momentum["continuation_3bar"],
                    "sample_size": momentum.get("total_large_candles", 0),
                    "action": "enter_with_momentum_after_large_candle",
                    "confidence": self._confidence(
                        momentum["continuation_3bar"] - 50,
                        momentum.get("total_large_candles", 0)
                    )
                })

        # ── Strategy 9: Candle Streak Reversal ──
        streaks = time_results.get("candle_streaks", {})
        for direction in ["bullish", "bearish"]:
            dir_data = streaks.get(direction, {})
            for length, data in dir_data.items():
                if int(length) >= 5 and data.get("reversal_rate", 0) > 55:
                    strategies.append({
                        "name": f"{length}-Candle {direction.title()} Streak Reversal",
                        "type": "time_structure",
                        "description": f"After {length} {direction} H1 candles, reversal rate: {data['reversal_rate']}%",
                        "edge_pct": round(data["reversal_rate"] - 50, 1),
                        "win_rate": data["reversal_rate"],
                        "sample_size": data.get("occurrences", 0),
                        "action": f"fade_after_{length}_{direction}_streak",
                        "confidence": self._confidence(data["reversal_rate"] - 50, data.get("occurrences", 0))
                    })

        # Sort by composite score (edge * confidence)
        for s in strategies:
            s["composite_score"] = round(s["edge_pct"] * s["confidence"] / 100, 2)

        strategies.sort(key=lambda x: x["composite_score"], reverse=True)
        return strategies

    def _confidence(self, edge, sample_size, min_samples=30):
        """
        Confidence score 0-100 based on edge size and sample size.
        Uses simplified statistical significance.
        """
        if sample_size < min_samples:
            return max(10, min(30, sample_size))

        # Z-score approximation for binomial test
        p = (50 + edge) / 100
        se = np.sqrt(0.25 / max(sample_size, 1))  # SE under H0: p=0.5
        z = abs(p - 0.5) / se

        # Convert to confidence
        if z > 3.0:
            return 95
        elif z > 2.5:
            return 85
        elif z > 2.0:
            return 75
        elif z > 1.5:
            return 60
        elif z > 1.0:
            return 45
        else:
            return 25

    def generate_report(self, symbol, strategies, top_n=10):
        """Generate summary report for an instrument"""
        top = strategies[:top_n]
        if not top:
            return {"symbol": symbol, "strategies": [], "overall_grade": "D"}

        avg_edge = np.mean([s["edge_pct"] for s in top])
        avg_confidence = np.mean([s["confidence"] for s in top])
        max_edge = max(s["edge_pct"] for s in top)

        # Overall grade
        score = avg_edge * avg_confidence / 100
        if score > 5:
            grade = "A"
        elif score > 3:
            grade = "B"
        elif score > 1.5:
            grade = "C"
        else:
            grade = "D"

        return {
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            "overall_grade": grade,
            "avg_edge": round(avg_edge, 1),
            "avg_confidence": round(avg_confidence, 1),
            "max_edge": round(max_edge, 1),
            "num_strategies": len(strategies),
            "top_strategies": top,
            "strategy_types": list(set(s["type"] for s in top))
        }
