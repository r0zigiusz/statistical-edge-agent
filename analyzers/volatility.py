"""
Volatility & Range Analyzer
- ATR exhaustion analysis
- Session range contribution
- Compression/expansion detection
- Optimal SL/TP based on volatility
- Volatility clustering
- Range percentiles
- NEW: Intraday ATR profile (how much range is left at each hour)
- NEW: Gap analysis (for indices)
- NEW: Spread analysis (from tick data when available)
"""
import numpy as np
import pandas as pd


class VolatilityAnalyzer:

    def __init__(self, sessions=None):
        self.sessions = sessions or {
            "Asian":   {"start": 0,  "end": 8},
            "London":  {"start": 7,  "end": 16},
            "NewYork": {"start": 13, "end": 22},
        }

    def analyze_all(self, df_h1, df_d1=None, df_ticks=None):
        results = {}
        results["atr_exhaustion"]           = self.atr_exhaustion_analysis(df_h1)
        results["session_range_contribution"] = self.session_range_contribution(df_h1)
        results["compression_expansion"]    = self.compression_expansion(df_h1)
        results["optimal_sl_tp"]            = self.optimal_sl_tp(df_h1)
        results["volatility_clustering"]    = self.volatility_clustering(df_h1)
        results["range_percentiles"]        = self.range_percentiles(df_h1)
        results["intraday_atr_profile"]     = self.intraday_atr_profile(df_h1)
        results["gap_analysis"]             = self.gap_analysis(df_h1)
        if df_ticks is not None:
            results["spread_analysis"]      = self.spread_analysis(df_ticks)
        return results

    # ── Internal Helpers ─────────────────────────────────────

    def _daily_atr(self, df_h1, period=14):
        """Calculate daily ATR from H1 data."""
        df = df_h1.copy()
        df["date"] = df.index.date
        daily = df.groupby("date").agg(
            High=("High", "max"), Low=("Low", "min"),
            Open=("Open", "first"), Close=("Close", "last"),
        )
        daily["TR"] = np.maximum(
            daily["High"] - daily["Low"],
            np.maximum(
                abs(daily["High"] - daily["Close"].shift(1)),
                abs(daily["Low"]  - daily["Close"].shift(1)),
            )
        )
        daily["ATR"] = daily["TR"].rolling(period).mean()
        return daily

    def _rolling_atr_h1(self, df, period=14):
        """ATR calculated on H1 bars directly."""
        tr = np.maximum(
            df["High"] - df["Low"],
            np.maximum(
                abs(df["High"] - df["Close"].shift(1)),
                abs(df["Low"]  - df["Close"].shift(1)),
            )
        )
        return tr.rolling(period).mean()

    # ── Existing Methods ──────────────────────────────────────

    def atr_exhaustion_analysis(self, df_h1, atr_period=14):
        """
        When price has moved X% of daily ATR, what's the probability
        of further movement vs reversal?
        """
        df = df_h1.copy()
        df["date"] = df.index.date
        daily_atr = self._daily_atr(df_h1, atr_period)
        thresholds = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]
        results = {}

        for date_val, group in df.groupby("date"):
            if date_val not in daily_atr.index:
                continue
            atr = daily_atr.loc[date_val, "ATR"]
            if pd.isna(atr) or atr == 0:
                continue
            day_open = group["Open"].iloc[0]
            running_high = group["High"].iloc[0]
            running_low  = group["Low"].iloc[0]

            for i in range(1, len(group)):
                running_high = max(running_high, group["High"].iloc[i])
                running_low  = min(running_low,  group["Low"].iloc[i])
                range_used = running_high - running_low
                pct_atr = range_used / atr

                for t in thresholds:
                    if pct_atr >= t:
                        key = f"{int(t*100)}pct"
                        if key not in results:
                            results[key] = {"continued": 0, "reversed": 0, "remaining_moves": []}
                        remaining = group.iloc[i + 1:]
                        if len(remaining) == 0:
                            continue
                        current_dir = 1 if group["Close"].iloc[i] > day_open else -1
                        end_close   = remaining["Close"].iloc[-1]
                        end_dir     = 1 if end_close > group["Close"].iloc[i] else -1
                        if end_dir == current_dir:
                            results[key]["continued"] += 1
                        else:
                            results[key]["reversed"] += 1
                        remaining_range = abs(end_close - group["Close"].iloc[i]) / atr
                        results[key]["remaining_moves"].append(remaining_range)
                        break

        output = {}
        for key, data in results.items():
            total = data["continued"] + data["reversed"]
            if total < 10:
                continue
            output[key] = {
                "continuation_rate":         round(data["continued"] / total * 100, 1),
                "reversal_rate":             round(data["reversed"] / total * 100, 1),
                "avg_remaining_move_atr":    round(np.mean(data["remaining_moves"]), 3) if data["remaining_moves"] else 0,
                "median_remaining_move_atr": round(np.median(data["remaining_moves"]), 3) if data["remaining_moves"] else 0,
                "sample_size": total,
            }
        return output

    def session_range_contribution(self, df_h1):
        """What % of daily range is typically completed by each session?"""
        df = df_h1.copy()
        df["date"] = df.index.date
        df["hour"] = df.index.hour
        results = {}

        for name, times in self.sessions.items():
            contributions = []
            for date_val, day_group in df.groupby("date"):
                day_range = day_group["High"].max() - day_group["Low"].min()
                if day_range == 0:
                    continue
                session_mask = (day_group.index.hour >= times["start"]) & (day_group.index.hour < times["end"])
                session_data = day_group[session_mask]
                if len(session_data) == 0:
                    continue
                session_range = session_data["High"].max() - session_data["Low"].min()
                contributions.append(session_range / day_range)

            if contributions:
                results[name] = {
                    "avg_contribution_pct":    round(np.mean(contributions) * 100, 1),
                    "median_contribution_pct": round(np.median(contributions) * 100, 1),
                    "p25": round(np.percentile(contributions, 25) * 100, 1),
                    "p75": round(np.percentile(contributions, 75) * 100, 1),
                    "sample_size": len(contributions),
                }
        return results

    def compression_expansion(self, df_h1, lookbacks=None):
        """After N days of below-average range, does expansion follow?"""
        if lookbacks is None:
            lookbacks = [3, 5, 7]
        daily_atr = self._daily_atr(df_h1)
        daily_atr["daily_range"]  = daily_atr["High"] - daily_atr["Low"]
        daily_atr["range_vs_atr"] = daily_atr["daily_range"] / daily_atr["ATR"]
        daily_atr = daily_atr.dropna()
        results = {}

        for n in lookbacks:
            daily_atr[f"compressed_{n}"] = (daily_atr["range_vs_atr"].rolling(n).max() < 0.8)
            compressed_days = daily_atr[daily_atr[f"compressed_{n}"] == True]
            if len(compressed_days) < 10:
                continue
            next_day_ranges = []
            for idx in compressed_days.index:
                pos = daily_atr.index.get_loc(idx)
                if pos + 1 < len(daily_atr):
                    next_day_ranges.append(daily_atr.iloc[pos + 1]["range_vs_atr"])

            avg_normal = daily_atr["range_vs_atr"].mean()
            results[f"{n}_day_compression"] = {
                "occurrences":               len(next_day_ranges),
                "avg_next_day_range_vs_atr": round(np.mean(next_day_ranges), 3) if next_day_ranges else 0,
                "expansion_probability":     round(
                    sum(1 for x in next_day_ranges if x > 1.0) / max(len(next_day_ranges), 1) * 100, 1
                ),
                "avg_normal_range_vs_atr": round(avg_normal, 3),
                "edge": round(
                    (np.mean(next_day_ranges) - avg_normal) / avg_normal * 100, 1
                ) if next_day_ranges else 0,
            }
        return results

    def optimal_sl_tp(self, df_h1, atr_period=14):
        """Test different SL/TP as multiples of ATR — which works best?"""
        df = df_h1.copy()
        df["ATR"] = self._rolling_atr_h1(df, atr_period)
        df = df.dropna()
        df["direction"] = np.sign(df["Close"] - df["Open"])

        sl_multiples = [0.5, 0.75, 1.0, 1.5, 2.0]
        tp_multiples = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        results = {}

        for sl_m in sl_multiples:
            for tp_m in tp_multiples:
                wins = losses = 0
                for i in range(len(df) - 20):
                    if df["direction"].iloc[i] == 0:
                        continue
                    entry     = df["Close"].iloc[i]
                    atr       = df["ATR"].iloc[i]
                    sl        = sl_m * atr
                    tp        = tp_m * atr
                    direction = df["direction"].iloc[i]
                    for j in range(i + 1, min(i + 20, len(df))):
                        if direction > 0:
                            if df["Low"].iloc[j]  <= entry - sl: losses += 1; break
                            if df["High"].iloc[j] >= entry + tp: wins   += 1; break
                        else:
                            if df["High"].iloc[j] >= entry + sl: losses += 1; break
                            if df["Low"].iloc[j]  <= entry - tp: wins   += 1; break

                total = wins + losses
                if total < 30:
                    continue
                win_rate   = wins / total
                rr         = tp_m / sl_m
                expectancy = (win_rate * tp_m) - ((1 - win_rate) * sl_m)
                results[f"SL{sl_m}_TP{tp_m}"] = {
                    "win_rate":        round(win_rate * 100, 1),
                    "risk_reward":     round(rr, 2),
                    "expectancy_atr":  round(expectancy, 4),
                    "profitable":      expectancy > 0,
                    "trades":          total,
                }
        results = dict(sorted(results.items(), key=lambda x: x[1]["expectancy_atr"], reverse=True))
        return results

    def volatility_clustering(self, df_h1):
        """Does high volatility predict more high volatility? (GARCH-like)"""
        df = df_h1.copy()
        df["abs_return"] = ((df["Close"] - df["Open"]) / df["Open"]).abs()
        df["high_vol"]   = df["abs_return"] > df["abs_return"].rolling(100).mean() * 1.5
        transitions = {"hh": 0, "hl": 0, "lh": 0, "ll": 0}
        for i in range(1, len(df)):
            curr = "h" if df["high_vol"].iloc[i]     else "l"
            prev = "h" if df["high_vol"].iloc[i - 1] else "l"
            transitions[prev + curr] += 1
        total_after_high = transitions["hh"] + transitions["hl"]
        total_after_low  = transitions["lh"] + transitions["ll"]
        return {
            "high_after_high_pct": round(transitions["hh"] / max(total_after_high, 1) * 100, 1),
            "low_after_high_pct":  round(transitions["hl"] / max(total_after_high, 1) * 100, 1),
            "high_after_low_pct":  round(transitions["lh"] / max(total_after_low,  1) * 100, 1),
            "low_after_low_pct":   round(transitions["ll"] / max(total_after_low,  1) * 100, 1),
            "clustering_ratio": round(
                (transitions["hh"] / max(total_after_high, 1)) /
                max(transitions["lh"] / max(total_after_low, 1), 0.01), 2
            ),
        }

    def range_percentiles(self, df_h1):
        """Daily range distribution — useful for setting SL/TP."""
        df = df_h1.copy()
        df["date"] = df.index.date
        daily = df.groupby("date").agg(
            High=("High", "max"), Low=("Low", "min"), Open=("Open", "first"),
        )
        daily["range_pct"] = (daily["High"] - daily["Low"]) / daily["Open"] * 100
        percentiles = [10, 25, 50, 75, 90, 95]
        return {
            f"p{p}": round(np.percentile(daily["range_pct"].dropna(), p), 4)
            for p in percentiles
        }

    # ── New Methods ───────────────────────────────────────────

    def intraday_atr_profile(self, df_h1, atr_period=14):
        """
        For each hour of the day (0-23): how much of the daily ATR range has
        been realized by that point? This tells you "how much range is left"
        at any given time.

        Also returns the ATR contributed per hour on average.
        """
        df = df_h1.copy()
        df["date"] = df.index.date
        df["hour"] = df.index.hour
        daily_atr  = self._daily_atr(df_h1, atr_period)

        # Per date: track running range % of ATR at each hour
        hour_range_used   = {h: [] for h in range(24)}
        hour_range_contrib = {h: [] for h in range(24)}

        for date_val, group in df.groupby("date"):
            if date_val not in daily_atr.index:
                continue
            atr = daily_atr.loc[date_val, "ATR"]
            if pd.isna(atr) or atr <= 0:
                continue

            running_high = group["High"].iloc[0]
            running_low  = group["Low"].iloc[0]
            prev_range   = 0.0

            for i in range(len(group)):
                h = group.index[i].hour
                running_high = max(running_high, group["High"].iloc[i])
                running_low  = min(running_low,  group["Low"].iloc[i])
                range_used   = (running_high - running_low) / atr
                contrib      = range_used - prev_range

                hour_range_used[h].append(range_used)
                hour_range_contrib[h].append(contrib)
                prev_range = range_used

        profile = {}
        for h in range(24):
            used_data    = hour_range_used[h]
            contrib_data = hour_range_contrib[h]
            if len(used_data) < 10:
                continue
            profile[h] = {
                "hour":                     h,
                "avg_cumulative_atr_used":  round(np.mean(used_data), 3),
                "median_cumulative_atr_used": round(np.median(used_data), 3),
                "avg_atr_contributed":      round(np.mean(contrib_data), 4),
                "pct_days_50pct_atr_done":  round(sum(1 for x in used_data if x >= 0.5) / len(used_data) * 100, 1),
                "pct_days_full_atr_done":   round(sum(1 for x in used_data if x >= 1.0) / len(used_data) * 100, 1),
                "sample_size":              len(used_data),
            }
        return profile

    def gap_analysis(self, df_h1, min_gap_pct: float = 0.05):
        """
        Gap analysis: detect gaps at session open (e.g., Monday open, or index open).
        Measures gap size, fill probability, and average time to fill.
        Relevant mainly for indices that have overnight sessions.
        """
        df = df_h1.copy()
        df["date"] = df.index.date
        df["hour"] = df.index.hour

        gaps = []
        daily = df.groupby("date").agg(
            day_open=("Open", "first"),
            day_close=("Close", "last"),
            day_high=("High", "max"),
            day_low=("Low", "min"),
        )
        dates = list(daily.index)

        for i in range(1, len(dates)):
            prev_close = daily.loc[dates[i - 1], "day_close"]
            curr_open  = daily.loc[dates[i],     "day_open"]
            gap_pct    = (curr_open - prev_close) / prev_close

            if abs(gap_pct) < min_gap_pct / 100:
                continue

            # Check if gap was filled during the day
            today_group = df[df["date"] == dates[i]]
            if gap_pct > 0:
                # Gap up — filled when price trades back down to prev_close
                filled = today_group["Low"].min() <= prev_close
                if filled:
                    fill_bar = today_group[today_group["Low"] <= prev_close].index[0]
                    bars_to_fill = today_group.index.get_loc(fill_bar)
                else:
                    bars_to_fill = None
            else:
                # Gap down — filled when price trades back up to prev_close
                filled = today_group["High"].max() >= prev_close
                if filled:
                    fill_bar = today_group[today_group["High"] >= prev_close].index[0]
                    bars_to_fill = today_group.index.get_loc(fill_bar)
                else:
                    bars_to_fill = None

            gaps.append({
                "gap_pct":     gap_pct * 100,
                "direction":   "up" if gap_pct > 0 else "down",
                "filled":      filled,
                "bars_to_fill": bars_to_fill,
            })

        if len(gaps) < 5:
            return {"insufficient_data": True, "gaps_found": len(gaps)}

        gap_df = pd.DataFrame(gaps)
        fill_times = gap_df[gap_df["filled"] & gap_df["bars_to_fill"].notna()]["bars_to_fill"]

        return {
            "total_gaps":             len(gaps),
            "gap_up_count":           int((gap_df["direction"] == "up").sum()),
            "gap_down_count":         int((gap_df["direction"] == "down").sum()),
            "fill_rate_pct":          round(gap_df["filled"].mean() * 100, 1),
            "avg_gap_size_pct":       round(gap_df["gap_pct"].abs().mean(), 4),
            "avg_bars_to_fill":       round(fill_times.mean(), 1) if len(fill_times) > 0 else None,
            "median_bars_to_fill":    round(fill_times.median(), 1) if len(fill_times) > 0 else None,
            "min_gap_threshold_pct":  min_gap_pct,
        }

    def spread_analysis(self, df_ticks):
        """
        Analyze spread by time of day from tick data.
        df_ticks: DataFrame with columns ['bid', 'ask'] and DatetimeIndex.
        Returns typical spread (ask-bid) by hour.
        """
        if df_ticks is None or "bid" not in df_ticks.columns or "ask" not in df_ticks.columns:
            return {"insufficient_data": True}

        df = df_ticks.copy()
        df["spread"] = df["ask"] - df["bid"]
        df["hour"]   = df.index.hour

        by_hour = df.groupby("hour")["spread"].agg(
            mean="mean", median="median", p90=lambda x: np.percentile(x, 90),
        )

        result = {}
        for h, row in by_hour.iterrows():
            result[h] = {
                "avg_spread":    round(float(row["mean"]),   5),
                "median_spread": round(float(row["median"]), 5),
                "p90_spread":    round(float(row["p90"]),    5),
            }

        if len(result) > 0:
            worst_hour = max(result, key=lambda h: result[h]["avg_spread"])
            best_hour  = min(result, key=lambda h: result[h]["avg_spread"])
            result["_summary"] = {
                "worst_spread_hour": worst_hour,
                "best_spread_hour":  best_hour,
                "hours_analyzed":    len(result) - 1,
            }
        return result
