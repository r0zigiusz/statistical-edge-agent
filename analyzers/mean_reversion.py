"""
Mean Reversion vs Momentum Analyzer
- Correction ratio analysis (Fibonacci levels)
- EMA bounce/rejection stats
- RSI extreme reversal rates
- Momentum continuation analysis
- NEW: Multi-timeframe confluence (H1 + H4 combined signals)
- NEW: Supply/demand zones (historical reversal clusters)
- NEW: Fibonacci extension targets
"""
import numpy as np
import pandas as pd


class MeanReversionAnalyzer:

    def analyze_all(self, df_h1, df_h4=None):
        results = {}
        results["correction_ratios"]          = self.correction_ratio_analysis(df_h1)
        results["ema_bounce"]                 = self.ema_bounce_analysis(df_h1)
        results["rsi_extremes"]               = self.rsi_extreme_analysis(df_h1)
        results["mean_reversion_by_deviation"] = self.deviation_reversion(df_h1)
        results["momentum_followthrough"]     = self.momentum_followthrough(df_h1)
        results["supply_demand_zones"]        = self.supply_demand_zones(df_h1)
        results["fibonacci_extensions"]       = self.fibonacci_extension_targets(df_h1)
        if df_h4 is not None:
            results["mtf_confluence"]         = self.multi_timeframe_confluence(df_h1, df_h4)
        return results

    # ── Internal Helpers ─────────────────────────────────────

    def _find_swings(self, df, lookback=5):
        """Detect swing highs and swing lows."""
        highs, lows = [], []
        for i in range(lookback, len(df) - lookback):
            if df["High"].iloc[i] == df["High"].iloc[i - lookback:i + lookback + 1].max():
                highs.append({"idx": i, "price": df["High"].iloc[i], "time": df.index[i]})
            if df["Low"].iloc[i] == df["Low"].iloc[i - lookback:i + lookback + 1].min():
                lows.append({"idx": i, "price": df["Low"].iloc[i], "time": df.index[i]})
        return highs, lows

    def _compute_rsi(self, close: pd.Series, period: int = 14) -> pd.Series:
        delta    = close.diff()
        gain     = delta.clip(lower=0)
        loss     = (-delta).clip(lower=0)
        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()
        rs       = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    def _build_swing_sequence(self, df, lookback=5):
        """Return filtered alternating swing sequence."""
        highs, lows = self._find_swings(df, lookback)
        all_swings  = (
            [{"type": "high", **h} for h in highs] +
            [{"type": "low",  **l} for l in lows]
        )
        all_swings.sort(key=lambda x: x["idx"])
        filtered = []
        for s in all_swings:
            if not filtered or filtered[-1]["type"] != s["type"]:
                filtered.append(s)
            elif s["type"] == "high" and s["price"] > filtered[-1]["price"]:
                filtered[-1] = s
            elif s["type"] == "low" and s["price"] < filtered[-1]["price"]:
                filtered[-1] = s
        return filtered

    # ── Existing Methods ──────────────────────────────────────

    def correction_ratio_analysis(self, df, swing_lookback=5):
        """After an impulse move, how often does correction reach various Fib/ratio levels?"""
        highs, lows = self._find_swings(df, swing_lookback)
        all_swings  = (
            [{"type": "high", **h} for h in highs] +
            [{"type": "low",  **l} for l in lows]
        )
        all_swings.sort(key=lambda x: x["idx"])
        filtered = []
        for s in all_swings:
            if not filtered or filtered[-1]["type"] != s["type"]:
                filtered.append(s)
            elif s["type"] == "high" and s["price"] > filtered[-1]["price"]:
                filtered[-1] = s
            elif s["type"] == "low" and s["price"] < filtered[-1]["price"]:
                filtered[-1] = s

        ratios    = [0.236, 0.382, 0.5, 0.618, 0.786, 1.0, 1.272, 1.618]
        ratio_hits = {r: 0 for r in ratios}
        total_moves = 0
        correction_depths = []

        for i in range(2, len(filtered)):
            impulse_start  = filtered[i - 2]["price"]
            impulse_end    = filtered[i - 1]["price"]
            correction_end = filtered[i]["price"]
            impulse_size   = abs(impulse_end - impulse_start)
            if impulse_size == 0:
                continue
            correction_size = abs(correction_end - impulse_end)
            ratio           = correction_size / impulse_size
            total_moves    += 1
            correction_depths.append(ratio)
            for r in ratios:
                if ratio >= r:
                    ratio_hits[r] += 1

        if total_moves < 20:
            return {"insufficient_data": True, "total_moves": total_moves}

        return {
            "reaches_level": {
                f"{int(r * 1000) / 10}%": {
                    "probability": round(ratio_hits[r] / total_moves * 100, 1),
                    "occurrences": ratio_hits[r],
                } for r in ratios
            },
            "avg_correction_ratio":    round(np.mean(correction_depths), 3),
            "median_correction_ratio": round(np.median(correction_depths), 3),
            "correction_distribution": {
                "p25": round(np.percentile(correction_depths, 25), 3),
                "p50": round(np.percentile(correction_depths, 50), 3),
                "p75": round(np.percentile(correction_depths, 75), 3),
            },
            "total_moves": total_moves,
        }

    def ema_bounce_analysis(self, df, periods=None):
        """How often does price bounce off vs break through an EMA?"""
        if periods is None:
            periods = [20, 50, 100, 200]
        results = {}
        for period in periods:
            ema      = df["Close"].ewm(span=period, adjust=False).mean()
            df_copy  = df.copy()
            df_copy["EMA"]             = ema
            df_copy["above_ema"]       = df_copy["Close"] > df_copy["EMA"]
            df_copy["dist_from_ema_pct"] = (df_copy["Close"] - df_copy["EMA"]) / df_copy["EMA"] * 100
            touch_threshold            = 0.1
            df_copy["touches_ema"]     = df_copy["dist_from_ema_pct"].abs() < touch_threshold

            bounces, breaks     = 0, 0
            bounce_returns, break_returns = [], []
            touches = df_copy[df_copy["touches_ema"]].index

            for t_idx in touches:
                pos = df_copy.index.get_loc(t_idx)
                if pos + 5 >= len(df_copy) or pos < 5:
                    continue
                pre_dir  = 1 if df_copy["Close"].iloc[pos - 3] > df_copy["EMA"].iloc[pos - 3] else -1
                post_close = df_copy["Close"].iloc[pos + 5]
                post_dir   = 1 if post_close > df_copy["EMA"].iloc[pos + 5] else -1
                ret = (post_close - df_copy["Close"].iloc[pos]) / df_copy["Close"].iloc[pos]
                if post_dir == pre_dir:
                    bounces += 1
                    bounce_returns.append(ret * pre_dir)
                else:
                    breaks += 1
                    break_returns.append(abs(ret))

            total = bounces + breaks
            if total < 10:
                results[f"EMA{period}"] = {"insufficient_data": True}
                continue
            results[f"EMA{period}"] = {
                "bounce_rate":           round(bounces / total * 100, 1),
                "break_rate":            round(breaks / total * 100, 1),
                "avg_bounce_return_pct": round(np.mean(bounce_returns) * 100, 3) if bounce_returns else 0,
                "avg_break_return_pct":  round(np.mean(break_returns) * 100, 3) if break_returns else 0,
                "total_touches":         total,
                "trend_bias":            round(df_copy["above_ema"].mean() * 100, 1),
            }
        return results

    def rsi_extreme_analysis(self, df, period=14, extremes=None):
        """At various RSI levels, what's the reversal probability?"""
        if extremes is None:
            extremes = [20, 25, 30, 70, 75, 80]
        rsi = self._compute_rsi(df["Close"], period)
        df_copy       = df.copy()
        df_copy["RSI"] = rsi
        results = {}

        for level in extremes:
            is_oversold = level < 50
            signals = df_copy[df_copy["RSI"] <= level] if is_oversold else df_copy[df_copy["RSI"] >= level]
            if len(signals) < 10:
                continue
            reversals, continuations = 0, 0
            reversal_returns = []

            for idx in signals.index:
                pos = df_copy.index.get_loc(idx)
                for lookahead in [5, 10, 20]:
                    if pos + lookahead >= len(df_copy):
                        continue
                    future  = df_copy["Close"].iloc[pos + lookahead]
                    current = df_copy["Close"].iloc[pos]
                    ret = (future - current) / current
                    if is_oversold and ret > 0:
                        reversals += 1; reversal_returns.append(ret)
                    elif not is_oversold and ret < 0:
                        reversals += 1; reversal_returns.append(abs(ret))
                    else:
                        continuations += 1
                    break

            total = reversals + continuations
            if total < 10:
                continue
            results[f"RSI_{'below' if is_oversold else 'above'}_{level}"] = {
                "reversal_rate":           round(reversals / total * 100, 1),
                "continuation_rate":       round(continuations / total * 100, 1),
                "avg_reversal_return_pct": round(np.mean(reversal_returns) * 100, 3) if reversal_returns else 0,
                "occurrences":             total,
                "signal_type":             "oversold_buy" if is_oversold else "overbought_sell",
            }
        return results

    def deviation_reversion(self, df, ema_period=50):
        """At various std-dev distances from EMA, what's the reversion probability?"""
        ema      = df["Close"].ewm(span=ema_period, adjust=False).mean()
        std      = df["Close"].rolling(ema_period).std()
        df_copy  = df.copy()
        df_copy["z_score"] = (df_copy["Close"] - ema) / std.replace(0, np.nan)
        df_copy  = df_copy.dropna()
        thresholds = [1.0, 1.5, 2.0, 2.5, 3.0]
        results = {}

        for t in thresholds:
            above = df_copy[df_copy["z_score"] >= t]
            below = df_copy[df_copy["z_score"] <= -t]
            for label, signals in [("extended_above", above), ("extended_below", below)]:
                if len(signals) < 10:
                    continue
                reverted, returns_5, returns_10 = 0, [], []
                for idx in signals.index:
                    pos = df_copy.index.get_loc(idx)
                    if pos + 10 >= len(df_copy):
                        continue
                    current_z  = df_copy["z_score"].iloc[pos]
                    future_z10 = df_copy["z_score"].iloc[pos + 10]
                    if abs(future_z10) < abs(current_z):
                        reverted += 1
                    r5  = (df_copy["Close"].iloc[pos + 5]  - df_copy["Close"].iloc[pos]) / df_copy["Close"].iloc[pos]
                    r10 = (df_copy["Close"].iloc[pos + 10] - df_copy["Close"].iloc[pos]) / df_copy["Close"].iloc[pos]
                    mult = 1 if "below" in label else -1
                    returns_5.append(r5 * mult)
                    returns_10.append(r10 * mult)
                total = len(signals)
                results[f"{label}_{t}sd"] = {
                    "reversion_rate":        round(reverted / max(total, 1) * 100, 1),
                    "avg_5bar_return_pct":   round(np.mean(returns_5) * 100, 3) if returns_5 else 0,
                    "avg_10bar_return_pct":  round(np.mean(returns_10) * 100, 3) if returns_10 else 0,
                    "occurrences":           total,
                }
        return results

    def momentum_followthrough(self, df, large_move_threshold=1.5):
        """After a large candle (>1.5× avg body), does momentum continue?"""
        df_copy = df.copy()
        df_copy["body"]     = abs(df_copy["Close"] - df_copy["Open"])
        df_copy["avg_body"] = df_copy["body"].rolling(50).mean()
        df_copy["is_large"] = df_copy["body"] > df_copy["avg_body"] * large_move_threshold
        df_copy["direction"] = np.sign(df_copy["Close"] - df_copy["Open"])
        df_copy  = df_copy.dropna()
        large    = df_copy[df_copy["is_large"] & (df_copy["direction"] != 0)]

        cont1 = cont3 = cont5 = total = 0
        follow_returns = []

        for idx in large.index:
            pos = df_copy.index.get_loc(idx)
            if pos + 5 >= len(df_copy):
                continue
            total += 1
            direction = df_copy["direction"].iloc[pos]
            for n in [1, 3, 5]:
                if pos + n >= len(df_copy):
                    continue
                ret = (df_copy["Close"].iloc[pos + n] - df_copy["Close"].iloc[pos]) / df_copy["Close"].iloc[pos]
                if np.sign(ret) == direction:
                    if n == 1: cont1 += 1
                    elif n == 3: cont3 += 1
                    elif n == 5: cont5 += 1
                if n == 3:
                    follow_returns.append(ret * direction)

        if total < 20:
            return {"insufficient_data": True}

        return {
            "continuation_1bar":         round(cont1 / total * 100, 1),
            "continuation_3bar":         round(cont3 / total * 100, 1),
            "continuation_5bar":         round(cont5 / total * 100, 1),
            "avg_3bar_followthrough_pct": round(np.mean(follow_returns) * 100, 3) if follow_returns else 0,
            "total_large_candles":       total,
            "large_candle_frequency":    round(total / len(df_copy) * 100, 1),
        }

    # ── New Methods ───────────────────────────────────────────

    def multi_timeframe_confluence(self, df_h1, df_h4, rsi_period=14,
                                   ema_periods=None):
        """
        Test combinations of H1 and H4 signals. When both timeframes agree,
        is the edge materially stronger than either alone?

        Combos tested:
        - H1 RSI oversold AND H4 RSI oversold
        - H1 touches EMA50 AND H4 EMA in same direction
        - H1 z-score extended AND H4 RSI extreme
        """
        if ema_periods is None:
            ema_periods = [50, 200]
        results = {}

        # Compute indicators on both timeframes
        rsi_h1 = self._compute_rsi(df_h1["Close"], rsi_period)
        rsi_h4 = self._compute_rsi(df_h4["Close"], rsi_period)
        ema50_h1 = df_h1["Close"].ewm(span=50, adjust=False).mean()
        ema50_h4 = df_h4["Close"].ewm(span=50, adjust=False).mean()

        # Align H4 to H1 timestamps (forward fill)
        h4_rsi_aligned  = rsi_h4.reindex(df_h1.index, method="ffill")
        h4_ema_aligned   = ema50_h4.reindex(df_h1.index, method="ffill")

        # ── Combo 1: Both RSI oversold ──
        for level in [25, 30]:
            h1_os = rsi_h1 <= level
            h4_os = h4_rsi_aligned <= level
            h1_ob = rsi_h1 >= (100 - level)
            h4_ob = h4_rsi_aligned >= (100 - level)

            for direction, h1_signal, h4_signal, label in [
                ("buy",  h1_os, h4_os, f"RSI_both_below_{level}"),
                ("sell", h1_ob, h4_ob, f"RSI_both_above_{100-level}"),
            ]:
                combo_signal = h1_signal & h4_signal
                signal_bars  = df_h1[combo_signal]
                if len(signal_bars) < 10:
                    continue
                reversals = 0
                returns   = []
                for idx in signal_bars.index:
                    pos = df_h1.index.get_loc(idx)
                    if pos + 10 >= len(df_h1):
                        continue
                    future  = df_h1["Close"].iloc[pos + 10]
                    current = df_h1["Close"].iloc[pos]
                    ret = (future - current) / current
                    if (direction == "buy" and ret > 0) or (direction == "sell" and ret < 0):
                        reversals += 1
                    returns.append(ret * (1 if direction == "buy" else -1))
                total = sum(1 for idx in signal_bars.index
                            if df_h1.index.get_loc(idx) + 10 < len(df_h1))
                if total < 10:
                    continue
                results[label] = {
                    "signal_type":       direction,
                    "reversal_rate":     round(reversals / total * 100, 1),
                    "avg_10bar_return_pct": round(np.mean(returns) * 100, 3) if returns else 0,
                    "occurrences":       total,
                    "confluence_type":   "H1+H4_RSI",
                }

        # ── Combo 2: H1 touches EMA50 AND H4 price > EMA50 (trend filter) ──
        dist_h1 = (df_h1["Close"] - ema50_h1) / ema50_h1 * 100
        h1_touch = dist_h1.abs() < 0.15
        h4_above = df_h1["Close"] > h4_ema_aligned
        h4_below = df_h1["Close"] < h4_ema_aligned

        for direction, trend_filter, label in [
            ("long",  h4_above, "EMA50_bounce_with_H4_uptrend"),
            ("short", h4_below, "EMA50_bounce_with_H4_downtrend"),
        ]:
            combo = df_h1[h1_touch & trend_filter]
            if len(combo) < 10:
                continue
            wins, returns = 0, []
            for idx in combo.index:
                pos = df_h1.index.get_loc(idx)
                if pos + 5 >= len(df_h1) or pos < 3:
                    continue
                pre_above = df_h1["Close"].iloc[pos - 3] > ema50_h1.iloc[pos - 3]
                expected  = (direction == "long" and pre_above) or (direction == "short" and not pre_above)
                if not expected:
                    continue
                ret = (df_h1["Close"].iloc[pos + 5] - df_h1["Close"].iloc[pos]) / df_h1["Close"].iloc[pos]
                if (direction == "long" and ret > 0) or (direction == "short" and ret < 0):
                    wins += 1
                returns.append(ret * (1 if direction == "long" else -1))
            total = len(returns)
            if total < 10:
                continue
            results[label] = {
                "signal_type":          direction,
                "win_rate":             round(wins / total * 100, 1),
                "avg_5bar_return_pct":  round(np.mean(returns) * 100, 3),
                "occurrences":          total,
                "confluence_type":      "H1_EMA_touch+H4_trend",
            }

        return results

    def supply_demand_zones(self, df, lookback=5, zone_tolerance=0.003,
                            min_reactions=2):
        """
        Identify price levels where strong reversals happened historically.
        A zone is defined by a cluster of swing highs/lows within zone_tolerance (0.3%).
        Reports: zone price, number of times tested, number of times held.
        """
        filtered = self._build_swing_sequence(df, lookback)
        if len(filtered) < 10:
            return {"insufficient_data": True}

        # Cluster swing prices into zones
        prices = [s["price"] for s in filtered]
        zones  = []
        used   = [False] * len(prices)

        for i in range(len(prices)):
            if used[i]:
                continue
            cluster = [prices[i]]
            ref     = prices[i]
            for j in range(i + 1, len(prices)):
                if not used[j] and abs(prices[j] - ref) / ref < zone_tolerance:
                    cluster.append(prices[j])
                    used[j] = True
            used[i] = True
            if len(cluster) >= min_reactions:
                zone_price = np.mean(cluster)
                zone_type  = filtered[i]["type"]
                zones.append({
                    "price":     zone_price,
                    "type":      zone_type,
                    "reactions": len(cluster),
                })

        # For each zone, count subsequent tests and holds
        output_zones = []
        for zone in zones:
            zp   = zone["price"]
            tol  = zp * zone_tolerance
            tests = holds = 0
            for i in range(len(df) - 5):
                row  = df.iloc[i]
                # Test: price enters zone area
                in_zone = abs(row["Close"] - zp) <= tol or \
                          (row["Low"] <= zp + tol and row["High"] >= zp - tol)
                if in_zone:
                    tests += 1
                    # Hold: 5 bars later price is on same side it entered from
                    future_close = df["Close"].iloc[min(i + 5, len(df) - 1)]
                    entry_side   = 1 if row["Close"] > zp else -1
                    future_side  = 1 if future_close > zp else -1
                    if entry_side == future_side:
                        holds += 1
            if tests < min_reactions:
                continue
            output_zones.append({
                "zone_price":    round(float(zp), 5),
                "zone_type":     zone["type"],
                "initial_reactions": zone["reactions"],
                "total_tests":   tests,
                "hold_count":    holds,
                "hold_rate_pct": round(holds / max(tests, 1) * 100, 1),
                "strength":      "strong" if holds / max(tests, 1) > 0.65 else "moderate",
            })

        output_zones.sort(key=lambda z: z["hold_rate_pct"], reverse=True)
        return {"zones": output_zones[:20], "total_zones_found": len(output_zones)}

    def fibonacci_extension_targets(self, df, swing_lookback=5):
        """
        After a correction completes, where does the next impulse extend to?
        Measures how often price reaches 1.0×, 1.272×, 1.618× of the prior impulse.
        """
        filtered = self._build_swing_sequence(df, swing_lookback)
        if len(filtered) < 6:
            return {"insufficient_data": True}

        extension_levels = [1.0, 1.272, 1.414, 1.618, 2.0]
        level_hits = {e: 0 for e in extension_levels}
        total_measured = 0
        actual_extensions = []

        # Pattern: impulse (A→B), correction (B→C), then extension (C→D)
        # Measure CD / AB
        for i in range(3, len(filtered)):
            A = filtered[i - 3]["price"]
            B = filtered[i - 2]["price"]
            C = filtered[i - 1]["price"]
            D_type = filtered[i]["type"]   # swing after correction
            D = filtered[i]["price"]

            AB = abs(B - A)
            BC = abs(C - B)
            CD = abs(D - C)

            if AB == 0 or BC == 0:
                continue
            # Ensure BC is a correction (< AB) and CD is an extension
            if BC >= AB * 1.2:
                continue
            extension = CD / AB
            actual_extensions.append(extension)
            total_measured += 1

            for lvl in extension_levels:
                if extension >= lvl:
                    level_hits[lvl] += 1

        if total_measured < 10:
            return {"insufficient_data": True, "total_measured": total_measured}

        return {
            "reaches_extension": {
                f"{lvl:.3f}x": {
                    "probability": round(level_hits[lvl] / total_measured * 100, 1),
                    "occurrences": level_hits[lvl],
                } for lvl in extension_levels
            },
            "avg_extension":    round(np.mean(actual_extensions), 3),
            "median_extension": round(np.median(actual_extensions), 3),
            "p75_extension":    round(np.percentile(actual_extensions, 75), 3),
            "total_measured":   total_measured,
            "interpretation":   (
                "Typical extension is {:.2f}x the prior impulse. "
                "{:.1f}% of moves reach the 1.618 level.".format(
                    np.median(actual_extensions),
                    level_hits[1.618] / total_measured * 100,
                )
            ),
        }
