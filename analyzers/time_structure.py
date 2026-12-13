"""
Time Structure Analyzer
- Weekly high/low day distribution
- Daily high/low hour distribution
- Session behavior (continuation vs correction)
- Candle streak analysis
- Day-of-week and hourly return profiles
- NEW: Monthly seasonality
- NEW: Pre/post news event behavior
- NEW: End-of-week / end-of-month patterns
"""
import numpy as np
import pandas as pd
from collections import defaultdict
from datetime import date


# ── Major recurring news events (UTC) ────────────────────────
# Type "first_friday_month" = first Friday of each month (NFP)
# Type "first_tuesday_month" = first Tuesday of each month (RBA, etc.)
_NEWS_EVENTS_TEMPLATE = [
    {"name": "NFP",       "type": "first_friday_month",  "hour": 13, "minute": 30},
    {"name": "US_Jobless","type": "weekly_thursday",      "hour": 13, "minute": 30},
]


def _get_first_weekday_of_month(year: int, month: int, weekday: int) -> date:
    """Return the first occurrence of `weekday` (0=Mon) in year/month."""
    d = date(year, month, 1)
    while d.weekday() != weekday:
        d = date(d.year, d.month, d.day + 1)
    return d


def _build_nfp_dates(years_range: range) -> list[date]:
    nfp_dates = []
    for yr in years_range:
        for mo in range(1, 13):
            nfp_dates.append(_get_first_weekday_of_month(yr, mo, 4))  # 4 = Friday
    return nfp_dates


class TimeStructureAnalyzer:

    def __init__(self, sessions=None):
        self.sessions = sessions or {
            "Asian":   {"start": 0,  "end": 8},
            "London":  {"start": 7,  "end": 16},
            "NewYork": {"start": 13, "end": 22},
        }

    def analyze_all(self, df_h1, df_d1=None):
        """Run all time structure analyses. Returns dict of results."""
        results = {}
        results["weekly_hl"]            = self.weekly_high_low_day(df_h1)
        results["daily_hl_hour"]        = self.daily_high_low_hour(df_h1)
        results["session_behavior"]     = self.session_analysis(df_h1)
        results["candle_streaks"]       = self.candle_streak_analysis(df_h1)
        results["day_of_week_returns"]  = self.day_of_week_returns(df_h1)
        results["hour_of_day_returns"]  = self.hourly_return_profile(df_h1)
        results["hourly_heatmap"]       = self.hourly_heatmap(df_h1)
        results["monthly_seasonality"]  = self.monthly_seasonality(df_h1)
        results["news_event_behavior"]  = self.news_event_behavior(df_h1)
        results["end_of_period_patterns"] = self.end_of_period_patterns(df_h1)
        return results

    # ── Existing Methods ──────────────────────────────────────

    def weekly_high_low_day(self, df_h1):
        """Which day of week most often has the weekly high/low?"""
        df = df_h1.copy()
        df["week"] = df.index.isocalendar().week.values
        df["year"] = df.index.year
        df["dow"]  = df.index.dayofweek
        day_names  = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        weekly_high_day, weekly_low_day = [], []

        for (y, w), group in df.groupby(["year", "week"]):
            if len(group) < 20:
                continue
            weekly_high_day.append(group["High"].idxmax().dayofweek)
            weekly_low_day.append(group["Low"].idxmin().dayofweek)

        high_counts = pd.Series(weekly_high_day).value_counts().reindex(range(5), fill_value=0)
        low_counts  = pd.Series(weekly_low_day).value_counts().reindex(range(5), fill_value=0)
        total = len(weekly_high_day)

        return {
            "high_day_distribution": {
                day_names[i]: {
                    "count": int(high_counts.get(i, 0)),
                    "pct":   round(high_counts.get(i, 0) / max(total, 1) * 100, 1),
                } for i in range(5)
            },
            "low_day_distribution": {
                day_names[i]: {
                    "count": int(low_counts.get(i, 0)),
                    "pct":   round(low_counts.get(i, 0) / max(total, 1) * 100, 1),
                } for i in range(5)
            },
            "total_weeks": total,
            "most_common_high_day": day_names[int(high_counts.idxmax())] if total > 0 else "N/A",
            "most_common_low_day":  day_names[int(low_counts.idxmax())]  if total > 0 else "N/A",
        }

    def daily_high_low_hour(self, df_h1):
        """Which hour most often has the daily high/low?"""
        df = df_h1.copy()
        df["date"] = df.index.date
        df["hour"] = df.index.hour
        daily_high_hour, daily_low_hour = [], []

        for date_val, group in df.groupby("date"):
            if len(group) < 10:
                continue
            daily_high_hour.append(group["High"].idxmax().hour)
            daily_low_hour.append(group["Low"].idxmin().hour)

        high_counts = pd.Series(daily_high_hour).value_counts().sort_index()
        low_counts  = pd.Series(daily_low_hour).value_counts().sort_index()
        total = len(daily_high_hour)

        session_high, session_low = defaultdict(int), defaultdict(int)
        for h, c in high_counts.items():
            for name, times in self.sessions.items():
                if times["start"] <= h < times["end"]:
                    session_high[name] += c; break
        for h, c in low_counts.items():
            for name, times in self.sessions.items():
                if times["start"] <= h < times["end"]:
                    session_low[name] += c; break

        return {
            "high_hour_distribution": {
                str(h): round(c / max(total, 1) * 100, 1) for h, c in high_counts.items()
            },
            "low_hour_distribution": {
                str(h): round(c / max(total, 1) * 100, 1) for h, c in low_counts.items()
            },
            "high_by_session": {k: round(v / max(total, 1) * 100, 1) for k, v in session_high.items()},
            "low_by_session":  {k: round(v / max(total, 1) * 100, 1) for k, v in session_low.items()},
            "total_days": total,
        }

    def session_analysis(self, df_h1):
        """Which session tends to continue vs correct the previous move?"""
        df = df_h1.copy()
        df["date"] = df.index.date
        df["hour"] = df.index.hour
        results = {}
        session_list = list(self.sessions.keys())

        for i, (name, times) in enumerate(self.sessions.items()):
            session_mask = (df["hour"] >= times["start"]) & (df["hour"] < times["end"])
            session_df   = df[session_mask]

            daily_session = session_df.groupby("date").agg(
                session_open=("Open", "first"),
                session_close=("Close", "last"),
                session_high=("High", "max"),
                session_low=("Low", "min"),
            )
            daily_session["session_return"] = (
                (daily_session["session_close"] - daily_session["session_open"]) /
                daily_session["session_open"]
            )
            daily_session["session_dir"] = np.sign(daily_session["session_return"])

            if i > 0:
                prev_name  = session_list[i - 1]
                prev_times = self.sessions[prev_name]
                prev_mask  = (df["hour"] >= prev_times["start"]) & (df["hour"] < prev_times["end"])
                daily_prev = df[prev_mask].groupby("date").agg(
                    prev_open=("Open", "first"), prev_close=("Close", "last"),
                )
                daily_prev["prev_dir"] = np.sign(
                    (daily_prev["prev_close"] - daily_prev["prev_open"]) / daily_prev["prev_open"]
                )
                merged = daily_session.join(daily_prev, how="inner")
                merged = merged[(merged["session_dir"] != 0) & (merged["prev_dir"] != 0)]
                continuation = (merged["session_dir"] == merged["prev_dir"]).sum()
                total = len(merged)
                results[name] = {
                    "continuation_rate": round(continuation / max(total, 1) * 100, 1),
                    "correction_rate":   round((total - continuation) / max(total, 1) * 100, 1),
                    "avg_session_return_pct": round(daily_session["session_return"].mean() * 100, 4),
                    "avg_session_range_pct":  round(
                        ((daily_session["session_high"] - daily_session["session_low"]) /
                         daily_session["session_open"]).mean() * 100, 4
                    ),
                    "total_days": total,
                    "vs_previous": prev_name,
                }
            else:
                total = len(daily_session)
                results[name] = {
                    "avg_session_return_pct": round(daily_session["session_return"].mean() * 100, 4),
                    "avg_session_range_pct":  round(
                        ((daily_session["session_high"] - daily_session["session_low"]) /
                         daily_session["session_open"]).mean() * 100, 4
                    ),
                    "total_days": total,
                    "is_first_session": True,
                }
        return results

    def candle_streak_analysis(self, df_h1, max_streak=15):
        """After N bullish/bearish candles in a row, what happens next?"""
        df = df_h1.copy()
        df["direction"] = np.sign(df["Close"] - df["Open"])
        streaks = []
        current_dir, current_len = 0, 0

        for i in range(len(df)):
            d = df["direction"].iloc[i]
            if d == current_dir and d != 0:
                current_len += 1
            else:
                if current_len > 0 and i < len(df):
                    next_return = (df["Close"].iloc[i] - df["Open"].iloc[i]) / df["Open"].iloc[i]
                    streaks.append({
                        "direction": "bullish" if current_dir > 0 else "bearish",
                        "length": current_len,
                        "next_return": next_return,
                        "continued": 1 if np.sign(next_return) == current_dir else 0,
                    })
                current_dir = d
                current_len = 1

        streak_df = pd.DataFrame(streaks)
        results = {}
        for direction in ["bullish", "bearish"]:
            dir_df = streak_df[streak_df["direction"] == direction]
            dir_results = {}
            for length in range(2, max_streak + 1):
                subset = dir_df[dir_df["length"] == length]
                if len(subset) < 5:
                    continue
                dir_results[length] = {
                    "occurrences":        len(subset),
                    "continuation_rate":  round(subset["continued"].mean() * 100, 1),
                    "avg_next_return_pct": round(subset["next_return"].mean() * 100, 4),
                    "reversal_rate":      round((1 - subset["continued"].mean()) * 100, 1),
                }
            results[direction] = dir_results
        return results

    def day_of_week_returns(self, df_h1):
        """Average return and win rate by day of week."""
        df = df_h1.copy()
        df["date"] = df.index.date
        daily = df.groupby("date").agg(
            day_open=("Open", "first"), day_close=("Close", "last"),
            day_high=("High", "max"), day_low=("Low", "min"),
        )
        daily["return"] = (daily["day_close"] - daily["day_open"]) / daily["day_open"]
        daily["range"]  = (daily["day_high"] - daily["day_low"]) / daily["day_open"]
        daily["dow"]    = pd.to_datetime(daily.index).dayofweek

        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        results = {}
        for dow in range(5):
            subset = daily[daily["dow"] == dow]
            if len(subset) == 0:
                continue
            results[day_names[dow]] = {
                "avg_return_pct":     round(subset["return"].mean() * 100, 4),
                "avg_range_pct":      round(subset["range"].mean() * 100, 4),
                "bullish_pct":        round((subset["return"] > 0).mean() * 100, 1),
                "bearish_pct":        round((subset["return"] < 0).mean() * 100, 1),
                "avg_abs_return_pct": round(subset["return"].abs().mean() * 100, 4),
                "sample_size":        len(subset),
            }
        return results

    def hourly_return_profile(self, df_h1):
        """Average absolute return by hour — shows when biggest moves happen."""
        df = df_h1.copy()
        df["hour"]       = df.index.hour
        df["abs_return"] = ((df["Close"] - df["Open"]) / df["Open"]).abs()
        df["return_pct"] = (df["Close"] - df["Open"]) / df["Open"]

        hourly = df.groupby("hour").agg(
            avg_abs_return=("abs_return", "mean"),
            avg_return=("return_pct", "mean"),
            bullish_pct=("return_pct", lambda x: (x > 0).mean()),
            sample_size=("return_pct", "count"),
        )
        return {
            str(h): {
                "avg_abs_move_pct":  round(row["avg_abs_return"] * 100, 4),
                "avg_direction_pct": round(row["avg_return"] * 100, 5),
                "bullish_pct":       round(row["bullish_pct"] * 100, 1),
                "sample_size":       int(row["sample_size"]),
            }
            for h, row in hourly.iterrows()
        }

    # ── New Methods ───────────────────────────────────────────

    def hourly_heatmap(self, df_h1):
        """
        For each hour (0-23): avg absolute return, directional bias, avg range.
        Returns a 24-row matrix suitable for heatmap visualization.
        """
        df = df_h1.copy()
        df["hour"]       = df.index.hour
        df["abs_return"] = ((df["Close"] - df["Open"]) / df["Open"]).abs()
        df["return_pct"] = (df["Close"] - df["Open"]) / df["Open"]
        df["range_pct"]  = (df["High"] - df["Low"]) / df["Open"]

        heatmap = {}
        for hour in range(24):
            subset = df[df["hour"] == hour]
            if len(subset) < 10:
                continue
            heatmap[hour] = {
                "hour":              hour,
                "avg_abs_return_pct": round(subset["abs_return"].mean() * 100, 4),
                "avg_range_pct":      round(subset["range_pct"].mean() * 100, 4),
                "bullish_pct":        round((subset["return_pct"] > 0).mean() * 100, 1),
                "bearish_pct":        round((subset["return_pct"] < 0).mean() * 100, 1),
                "directional_bias":   round(subset["return_pct"].mean() * 100, 5),
                "sample_size":        len(subset),
            }
        # Rank hours by average absolute move
        sorted_hours = sorted(heatmap.items(), key=lambda x: x[1]["avg_abs_return_pct"], reverse=True)
        for rank, (h, _) in enumerate(sorted_hours, start=1):
            heatmap[h]["move_rank"] = rank
        return heatmap

    def monthly_seasonality(self, df_h1):
        """
        Which months are statistically bullish/bearish?
        Returns per-month stats with avg return, win rate, and sample size.
        """
        df = df_h1.copy()
        df["date"]  = df.index.date
        df["month"] = df.index.month
        df["year"]  = df.index.year

        # Build monthly OHLC from H1 data
        monthly = df.groupby(["year", "month"]).agg(
            open=("Open", "first"),
            close=("Close", "last"),
            high=("High", "max"),
            low=("Low", "min"),
        )
        monthly["return"] = (monthly["close"] - monthly["open"]) / monthly["open"]
        monthly["range"]  = (monthly["high"] - monthly["low"]) / monthly["open"]

        month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                       "Jul","Aug","Sep","Oct","Nov","Dec"]
        results = {}
        for mo in range(1, 13):
            subset = monthly.xs(mo, level="month") if mo in monthly.index.get_level_values("month") else pd.DataFrame()
            if len(subset) < 3:
                continue
            avg_ret = subset["return"].mean()
            results[month_names[mo - 1]] = {
                "month_num":          mo,
                "avg_return_pct":     round(avg_ret * 100, 3),
                "avg_range_pct":      round(subset["range"].mean() * 100, 3),
                "bullish_pct":        round((subset["return"] > 0).mean() * 100, 1),
                "bearish_pct":        round((subset["return"] < 0).mean() * 100, 1),
                "bias":               "bullish" if avg_ret > 0.002 else ("bearish" if avg_ret < -0.002 else "neutral"),
                "sample_size":        len(subset),
            }
        return results

    def news_event_behavior(self, df_h1, window_hours_before=1, window_hours_after=4):
        """
        Analyze price behavior around major recurring news events (NFP focus).
        Computes: avg range pre-event, avg range post-event, directional bias post-event.
        """
        df = df_h1.copy()
        if df.index.tz is None:
            import pytz
            df.index = df.index.tz_localize(pytz.UTC)

        years_in_data = sorted(df.index.year.unique())
        nfp_dates = _build_nfp_dates(range(min(years_in_data), max(years_in_data) + 1))

        pre_ranges, post_ranges, post_directions = [], [], []

        for nfp_date in nfp_dates:
            # Find NFP bar (13:30 UTC)
            try:
                event_mask = (
                    (df.index.date == nfp_date) &
                    (df.index.hour == 13) &
                    (df.index.minute >= 0)
                )
                event_bars = df[event_mask]
                if len(event_bars) == 0:
                    continue
                event_idx = event_bars.index[0]
                pos = df.index.get_loc(event_idx)

                # Pre-event window
                pre_start = max(0, pos - window_hours_before)
                pre_data  = df.iloc[pre_start:pos]
                if len(pre_data) > 0:
                    pre_range = (pre_data["High"].max() - pre_data["Low"].min()) / pre_data["Open"].iloc[0]
                    pre_ranges.append(pre_range)

                # Post-event window
                post_end  = min(len(df), pos + window_hours_after + 1)
                post_data = df.iloc[pos:post_end]
                if len(post_data) > 1:
                    post_range = (post_data["High"].max() - post_data["Low"].min()) / post_data["Open"].iloc[0]
                    post_dir   = np.sign(post_data["Close"].iloc[-1] - post_data["Open"].iloc[0])
                    post_ranges.append(post_range)
                    post_directions.append(post_dir)
            except Exception:
                continue

        if len(pre_ranges) < 5:
            return {"insufficient_data": True, "nfp_events_found": len(pre_ranges)}

        return {
            "event_type":             "NFP (first Friday of month, 13:30 UTC)",
            "events_analyzed":        len(pre_ranges),
            "avg_pre_range_pct":      round(np.mean(pre_ranges) * 100, 4),
            "avg_post_range_pct":     round(np.mean(post_ranges) * 100, 4),
            "range_expansion_ratio":  round(np.mean(post_ranges) / max(np.mean(pre_ranges), 1e-8), 2),
            "post_bullish_pct":       round((np.array(post_directions) > 0).mean() * 100, 1),
            "post_bearish_pct":       round((np.array(post_directions) < 0).mean() * 100, 1),
            "window_before_hours":    window_hours_before,
            "window_after_hours":     window_hours_after,
        }

    def end_of_period_patterns(self, df_h1):
        """
        Does price tend to revert or extend at:
        - End of week (Friday close vs Monday open)
        - End of month (last trading day of month)
        Returns behavioral stats for each period end type.
        """
        df = df_h1.copy()
        df["date"] = df.index.date
        df["dow"]  = df.index.dayofweek
        df["month"] = df.index.month
        df["year"]  = df.index.year

        daily = df.groupby("date").agg(
            open=("Open", "first"), close=("Close", "last"),
            high=("High", "max"), low=("Low", "min"),
        )
        daily["return"] = (daily["close"] - daily["open"]) / daily["open"]
        daily["dow"]    = pd.to_datetime(daily.index).dayofweek
        daily["month"]  = pd.to_datetime(daily.index).month
        daily["year"]   = pd.to_datetime(daily.index).year

        results = {}

        # ── End of Week: Friday behavior ──
        fridays = daily[daily["dow"] == 4]
        thursdays = daily[daily["dow"] == 3]
        if len(fridays) >= 20 and len(thursdays) >= 20:
            # Merge Friday with prior Thursday to check continuation/reversion
            aligned = fridays.join(thursdays[["return"]].rename(columns={"return": "prev_return"}),
                                   how="inner", lsuffix="", rsuffix="_thu")
            aligned = aligned.dropna()
            if len(aligned) >= 10:
                continuation = (np.sign(aligned["return"]) == np.sign(aligned["prev_return"])).sum()
                total = len(aligned)
                results["friday"] = {
                    "avg_return_pct":     round(fridays["return"].mean() * 100, 4),
                    "bullish_pct":        round((fridays["return"] > 0).mean() * 100, 1),
                    "continuation_of_thu_pct": round(continuation / total * 100, 1),
                    "reversion_pct":      round((1 - continuation / total) * 100, 1),
                    "sample_size":        len(fridays),
                }

        # ── End of Month: last trading day ──
        # Identify last trading day of each month
        daily_idx = pd.to_datetime(daily.index)
        eom_mask  = (daily_idx.month != daily_idx.shift(-1).month) | (daily_idx == daily_idx[-1])
        eom_days  = daily[eom_mask.values]
        if len(eom_days) >= 12:
            # Prior day
            prior_days = daily.shift(1).loc[eom_days.index]
            aligned_eom = eom_days.join(prior_days[["return"]].rename(columns={"return": "prev_return"}),
                                         how="inner", lsuffix="", rsuffix="_prev")
            aligned_eom = aligned_eom.dropna()
            if len(aligned_eom) >= 10:
                cont_eom = (np.sign(aligned_eom["return"]) == np.sign(aligned_eom["prev_return"])).sum()
                results["end_of_month"] = {
                    "avg_return_pct":     round(eom_days["return"].mean() * 100, 4),
                    "bullish_pct":        round((eom_days["return"] > 0).mean() * 100, 1),
                    "continuation_pct":   round(cont_eom / len(aligned_eom) * 100, 1),
                    "reversion_pct":      round((1 - cont_eom / len(aligned_eom)) * 100, 1),
                    "sample_size":        len(eom_days),
                }

        # ── Monday gap behavior (open vs prior Friday close) ──
        mondays = daily[daily["dow"] == 0]
        prev_fridays = daily[daily["dow"] == 4]
        # Pair each Monday with its preceding Friday
        monday_dates  = pd.to_datetime(mondays.index)
        friday_dates  = pd.to_datetime(prev_fridays.index)
        gaps = []
        for m_date in monday_dates:
            prior_fri = friday_dates[friday_dates < m_date]
            if len(prior_fri) == 0:
                continue
            closest_fri = prior_fri[-1]
            if (m_date - closest_fri).days <= 4:
                fri_close = prev_fridays.loc[closest_fri.date(), "close"]
                mon_open  = mondays.loc[m_date.date(), "open"]
                gap_pct   = (mon_open - fri_close) / fri_close
                # Check if gap filled (Mon close back inside gap range)
                mon_close = mondays.loc[m_date.date(), "close"]
                filled = abs(mon_close - fri_close) < abs(gap_pct * fri_close)
                gaps.append({"gap_pct": gap_pct, "filled": filled,
                             "direction": np.sign(gap_pct)})
        if len(gaps) >= 20:
            gap_arr = pd.DataFrame(gaps)
            results["monday_gap"] = {
                "avg_gap_pct":      round(gap_arr["gap_pct"].abs().mean() * 100, 4),
                "gap_up_pct":       round((gap_arr["direction"] > 0).mean() * 100, 1),
                "gap_down_pct":     round((gap_arr["direction"] < 0).mean() * 100, 1),
                "gap_fill_rate_pct": round(gap_arr["filled"].mean() * 100, 1),
                "sample_size":      len(gaps),
            }

        return results
