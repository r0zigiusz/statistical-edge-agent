"""Ultra-fast analysis for dashboard data generation"""
import sys, os, json, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_fetcher import load_data
from config import SESSIONS

instruments = ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "NAS100", "DE40"]
results = {}

def quick_time_analysis(df):
    """Fast time structure stats"""
    df = df.copy()
    df["week"] = df.index.isocalendar().week.values
    df["year"] = df.index.year
    df["dow"] = df.index.dayofweek
    df["hour"] = df.index.hour
    df["date"] = df.index.date

    # Weekly high/low day
    day_names = ["Monday","Tuesday","Wednesday","Thursday","Friday"]
    wh, wl = [], []
    for (y,w), g in df.groupby(["year","week"]):
        if len(g) < 15: continue
        wh.append(g["High"].idxmax().dayofweek)
        wl.append(g["Low"].idxmin().dayofweek)

    total_w = len(wh)
    hc = pd.Series(wh).value_counts().reindex(range(5), fill_value=0)
    lc = pd.Series(wl).value_counts().reindex(range(5), fill_value=0)

    weekly_hl = {
        "high_day": {day_names[i]: round(hc.get(i,0)/max(total_w,1)*100,1) for i in range(5)},
        "low_day": {day_names[i]: round(lc.get(i,0)/max(total_w,1)*100,1) for i in range(5)},
        "top_high_day": day_names[int(hc.idxmax())] if total_w else "N/A",
        "top_low_day": day_names[int(lc.idxmax())] if total_w else "N/A",
        "weeks": total_w
    }

    # Daily high/low by session
    dh, dl = [], []
    for date, g in df.groupby("date"):
        if len(g) < 8: continue
        dh.append(g["High"].idxmax().hour)
        dl.append(g["Low"].idxmin().hour)

    sess_high, sess_low = {}, {}
    total_d = len(dh)
    for h in dh:
        for s, t in SESSIONS.items():
            if t["start"] <= h < t["end"]:
                sess_high[s] = sess_high.get(s, 0) + 1; break
    for h in dl:
        for s, t in SESSIONS.items():
            if t["start"] <= h < t["end"]:
                sess_low[s] = sess_low.get(s, 0) + 1; break

    daily_hl = {
        "high_session": {k: round(v/max(total_d,1)*100,1) for k,v in sess_high.items()},
        "low_session": {k: round(v/max(total_d,1)*100,1) for k,v in sess_low.items()},
        "days": total_d
    }

    # Session continuation vs correction
    df["ret"] = (df["Close"] - df["Open"]) / df["Open"]
    session_beh = {}
    prev_daily = None
    for s_name, s_times in SESSIONS.items():
        smask = (df["hour"] >= s_times["start"]) & (df["hour"] < s_times["end"])
        sdf = df[smask]
        ds = sdf.groupby("date").agg(so=("Open","first"), sc=("Close","last"),
                                      sh=("High","max"), sl=("Low","min"))
        ds["dir"] = np.sign(ds["sc"] - ds["so"])
        ds["range_pct"] = ((ds["sh"] - ds["sl"]) / ds["so"] * 100)

        if prev_daily is not None and len(prev_daily) > 0:
            m = ds.join(prev_daily.rename(columns={"dir":"prev_dir"})[["prev_dir"]], how="inner")
            m = m[(m["dir"]!=0) & (m["prev_dir"]!=0)]
            cont = (m["dir"] == m["prev_dir"]).sum()
            total = len(m)
            session_beh[s_name] = {
                "continuation_pct": round(cont/max(total,1)*100,1),
                "correction_pct": round((total-cont)/max(total,1)*100,1),
                "avg_range_pct": round(ds["range_pct"].mean(),3),
                "days": total
            }
        else:
            session_beh[s_name] = {
                "avg_range_pct": round(ds["range_pct"].mean(),3),
                "days": len(ds),
                "is_first": True
            }
        prev_daily = ds

    # Candle streaks
    dirs = np.sign(df["Close"].values - df["Open"].values)
    streaks_data = {"bullish": {}, "bearish": {}}
    cur_dir, cur_len = 0, 0
    streak_results = []
    for i in range(len(dirs)):
        if dirs[i] == cur_dir and dirs[i] != 0:
            cur_len += 1
        else:
            if cur_len >= 3 and i < len(dirs):
                nr = (df["Close"].iloc[i] - df["Open"].iloc[i]) / df["Open"].iloc[i]
                d = "bullish" if cur_dir > 0 else "bearish"
                streak_results.append((d, cur_len, 1 if np.sign(nr) == cur_dir else 0))
            cur_dir = dirs[i]
            cur_len = 1

    for d, l, c in streak_results:
        if l not in streaks_data[d]:
            streaks_data[d][l] = {"total": 0, "cont": 0}
        streaks_data[d][l]["total"] += 1
        streaks_data[d][l]["cont"] += c

    streaks_out = {}
    for d in ["bullish","bearish"]:
        streaks_out[d] = {}
        for l, v in sorted(streaks_data[d].items()):
            if v["total"] >= 5:
                streaks_out[d][int(l)] = {
                    "count": v["total"],
                    "continuation_pct": round(v["cont"]/v["total"]*100,1),
                    "reversal_pct": round((1-v["cont"]/v["total"])*100,1)
                }

    # Day of week returns
    daily_full = df.groupby("date").agg(o=("Open","first"),c=("Close","last"),
                                         h=("High","max"),l=("Low","min"))
    daily_full["ret"] = (daily_full["c"] - daily_full["o"]) / daily_full["o"]
    daily_full["range"] = (daily_full["h"] - daily_full["l"]) / daily_full["o"]
    daily_full["dow"] = pd.to_datetime(daily_full.index).dayofweek
    dow_stats = {}
    for d in range(5):
        sub = daily_full[daily_full["dow"]==d]
        if len(sub) == 0: continue
        dow_stats[day_names[d]] = {
            "avg_return_pct": round(sub["ret"].mean()*100,4),
            "avg_range_pct": round(sub["range"].mean()*100,3),
            "bullish_pct": round((sub["ret"]>0).mean()*100,1),
            "count": len(sub)
        }

    return {
        "weekly_hl": weekly_hl, "daily_hl": daily_hl,
        "sessions": session_beh, "streaks": streaks_out,
        "dow_returns": dow_stats
    }


def quick_vol_analysis(df):
    """Fast volatility analysis"""
    df = df.copy()
    df["date"] = df.index.date

    daily = df.groupby("date").agg(H=("High","max"),L=("Low","min"),
                                    O=("Open","first"),C=("Close","last"))
    daily["TR"] = np.maximum(daily["H"]-daily["L"],
                  np.maximum(abs(daily["H"]-daily["C"].shift(1)),
                             abs(daily["L"]-daily["C"].shift(1))))
    daily["ATR14"] = daily["TR"].rolling(14).mean()
    daily["range_pct"] = (daily["H"]-daily["L"])/daily["O"]*100
    daily = daily.dropna()

    # Range percentiles
    rp = daily["range_pct"].dropna()
    if len(rp) == 0:
        range_pctiles = {}
    else:
        range_pctiles = {f"p{p}": round(np.percentile(rp, p), 3) for p in [10,25,50,75,90,95]}

    # Volatility clustering
    df["abs_ret"] = ((df["Close"]-df["Open"])/df["Open"]).abs()
    avg_ret = df["abs_ret"].rolling(100, min_periods=20).mean()
    df["high_vol"] = (df["abs_ret"] > avg_ret * 1.5).fillna(False).astype(bool)
    hv = df["high_vol"].values
    hv_prev = np.roll(hv, 1); hv_prev[0] = False
    hh = int(np.sum(hv & hv_prev))
    hl = int(np.sum(~hv & hv_prev))
    lh = int(np.sum(hv & ~hv_prev))
    ll = int(np.sum(~hv & ~hv_prev))
    t_h = max(hh+hl, 1)
    t_l = max(lh+ll, 1)

    clustering = {
        "high_after_high": round(hh/t_h*100,1),
        "low_after_high": round(hl/t_h*100,1),
        "high_after_low": round(lh/t_l*100,1),
        "clustering_ratio": round((hh/t_h)/(max(lh/t_l,0.01)),2)
    }

    # Session range contribution
    sess_contrib = {}
    for s_name, s_times in SESSIONS.items():
        contribs = []
        for date, dg in df.groupby("date"):
            dr = dg["High"].max() - dg["Low"].min()
            if dr == 0 or np.isnan(dr): continue
            sm = (dg.index.hour >= s_times["start"]) & (dg.index.hour < s_times["end"])
            sd = dg[sm]
            if len(sd) == 0: continue
            sr = sd["High"].max() - sd["Low"].min()
            val = sr/dr*100
            if not np.isnan(val) and not np.isinf(val):
                contribs.append(val)
        if contribs:
            sess_contrib[s_name] = {
                "avg_pct": round(np.mean(contribs),1),
                "median_pct": round(np.median(contribs),1)
            }

    # Compression/expansion
    daily["low_vol"] = (daily["range_pct"] < daily["range_pct"].rolling(20).mean() * 0.7).fillna(False).astype(bool)
    comp = {}
    for n in [3,5]:
        daily[f"comp_{n}"] = daily["low_vol"].rolling(n).sum() == n
        comp_days = daily[daily[f"comp_{n}"]==True]
        if len(comp_days) < 5: continue
        next_ranges = []
        for idx in comp_days.index:
            p = daily.index.get_loc(idx)
            if p+1 < len(daily):
                next_ranges.append(daily.iloc[p+1]["range_pct"])
        if next_ranges:
            avg_normal = daily["range_pct"].mean()
            comp[f"{n}_day"] = {
                "expansion_prob": round(sum(1 for x in next_ranges if x > avg_normal)/len(next_ranges)*100,1),
                "avg_next_range": round(np.mean(next_ranges),3),
                "avg_normal": round(avg_normal,3),
                "count": len(next_ranges)
            }

    return {
        "range_percentiles": range_pctiles,
        "clustering": clustering,
        "session_contribution": sess_contrib,
        "compression": comp
    }


def quick_mr_analysis(df):
    """Fast mean reversion analysis"""
    df = df.copy()
    close = df["Close"].values
    opens = df["Open"].values

    # EMA bounce analysis
    ema_results = {}
    for p in [20, 50, 200]:
        ema = pd.Series(close).ewm(span=p, adjust=False).mean().values
        dist = (close - ema) / ema * 100
        touches = np.where(np.abs(dist) < 0.15)[0]

        bounces, breaks = 0, 0
        for t in touches:
            if t < 5 or t + 5 >= len(close): continue
            pre = 1 if close[t-3] > ema[t-3] else -1
            post = 1 if close[t+5] > ema[t+5] else -1
            if pre == post: bounces += 1
            else: breaks += 1

        total = bounces + breaks
        if total >= 10:
            ema_results[f"EMA{p}"] = {
                "bounce_rate": round(bounces/total*100,1),
                "break_rate": round(breaks/total*100,1),
                "touches": total,
                "trend_bias_pct": round((close > ema).mean()*100,1)
            }

    # RSI analysis
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_g = pd.Series(gain).rolling(14).mean().values
    avg_l = pd.Series(loss).rolling(14).mean().values
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = avg_g / np.where(avg_l == 0, np.nan, avg_l)
        rsi = 100 - (100 / (1 + rs))

    rsi_results = {}
    for level in [25, 30, 70, 75]:
        oversold = level < 50
        idxs = np.where(rsi <= level)[0] if oversold else np.where(rsi >= level)[0]
        if len(idxs) < 10: continue

        reversals = 0
        for ix in idxs:
            if ix + 10 >= len(close): continue
            r = (close[ix+10] - close[ix]) / close[ix]
            if (oversold and r > 0) or (not oversold and r < 0):
                reversals += 1

        total = sum(1 for ix in idxs if ix + 10 < len(close))
        if total >= 10:
            rsi_results[f"RSI_{'below' if oversold else 'above'}_{level}"] = {
                "reversal_pct": round(reversals/total*100,1),
                "count": total,
                "type": "buy" if oversold else "sell"
            }

    # Momentum follow-through
    body = np.abs(close - opens)
    avg_body = pd.Series(body).rolling(50, min_periods=10).mean().values
    direction = np.sign(close - opens)

    large = np.where((body > avg_body * 1.5) & (direction != 0))[0]
    cont1, cont3, total_m = 0, 0, 0
    for ix in large:
        if ix + 5 >= len(close): continue
        total_m += 1
        d = direction[ix]
        if np.sign(close[ix+1] - close[ix]) == d: cont1 += 1
        if np.sign(close[ix+3] - close[ix]) == d: cont3 += 1

    momentum = {}
    if total_m >= 15:
        momentum = {
            "cont_1bar": round(cont1/total_m*100,1),
            "cont_3bar": round(cont3/total_m*100,1),
            "large_candle_count": total_m
        }

    # Correction ratio (simplified)
    # Find local swings
    lookback = 5
    swing_highs, swing_lows = [], []
    for i in range(lookback, len(close)-lookback):
        window_h = df["High"].iloc[i-lookback:i+lookback+1]
        window_l = df["Low"].iloc[i-lookback:i+lookback+1]
        if df["High"].iloc[i] == window_h.max():
            swing_highs.append((i, df["High"].iloc[i]))
        if df["Low"].iloc[i] == window_l.min():
            swing_lows.append((i, df["Low"].iloc[i]))

    swings = [(i,p,"H") for i,p in swing_highs] + [(i,p,"L") for i,p in swing_lows]
    swings.sort(key=lambda x: x[0])

    # Remove consecutive same type
    filtered = []
    for s in swings:
        if not filtered or filtered[-1][2] != s[2]:
            filtered.append(s)
        elif s[2] == "H" and s[1] > filtered[-1][1]:
            filtered[-1] = s
        elif s[2] == "L" and s[1] < filtered[-1][1]:
            filtered[-1] = s

    correction_ratios = []
    for i in range(2, len(filtered)):
        imp = abs(filtered[i-1][1] - filtered[i-2][1])
        if imp == 0 or np.isnan(imp): continue
        corr_val = abs(filtered[i][1] - filtered[i-1][1])
        if np.isnan(corr_val): continue
        correction_ratios.append(corr_val/imp)

    correction = {}
    if len(correction_ratios) >= 20:
        ratios = np.array(correction_ratios)
        fib_levels = [0.382, 0.5, 0.618, 0.786, 1.0]
        reaches = {}
        for f in fib_levels:
            reaches[f"{f*100:.1f}%"] = round((ratios >= f).mean()*100, 1)

        correction = {
            "median_ratio": round(np.median(ratios), 3),
            "mean_ratio": round(np.mean(ratios), 3),
            "reaches_level": reaches,
            "total_moves": len(ratios)
        }

    return {
        "ema_bounce": ema_results,
        "rsi_extremes": rsi_results,
        "momentum": momentum,
        "correction": correction
    }


def quick_correlation(data_dict):
    """Fast correlation analysis"""
    returns = {}
    for sym, df in data_dict.items():
        r = df["Close"].pct_change().dropna()
        r.name = sym
        returns[sym] = r
    rdf = pd.DataFrame(returns).dropna()

    # Correlation matrix
    corr = rdf.corr()
    matrix = {s1: {s2: round(corr.loc[s1,s2],3) for s2 in corr.columns} for s1 in corr.columns}

    # Top divergences (current rolling vs long-term)
    from itertools import combinations
    divs = []
    for s1, s2 in combinations(rdf.columns, 2):
        lt = rdf[s1].corr(rdf[s2])
        st = rdf[s1].tail(50).corr(rdf[s2].tail(50))
        diff = abs(st - lt)
        if diff > 0.15:
            divs.append({
                "pair": f"{s1}/{s2}",
                "long_term_corr": round(lt, 3),
                "short_term_corr": round(st, 3),
                "divergence": round(diff, 3),
                "signal": "diverged" if diff > 0.3 else "shifting"
            })
    divs.sort(key=lambda x: x["divergence"], reverse=True)

    return {"matrix": matrix, "divergences": divs[:10]}


# ── MAIN ──
start = time.time()
data_dict = {}
for symbol in instruments:
    print(f"[{symbol}]...", end=" ", flush=True)
    t0 = time.time()
    df = load_data(symbol, "H1", "sample", 1)  # 1 year only
    df = df.dropna()  # remove any NaN rows

    time_r = quick_time_analysis(df)
    vol_r = quick_vol_analysis(df)
    mr_r = quick_mr_analysis(df)

    # Score strategies
    strats = []
    # Extract edges from results
    for s, d in time_r["sessions"].items():
        if "continuation_pct" in d:
            edge = d["continuation_pct"] - 50
            if abs(edge) > 3:
                strats.append({
                    "name": f"Session {'Cont.' if edge>0 else 'Corr.'} — {s}",
                    "type": "time", "edge": round(abs(edge),1),
                    "win_rate": round(max(d["continuation_pct"], d["correction_pct"]),1),
                    "samples": d["days"], "action": "trade_with" if edge>0 else "fade"
                })

    for d_name, d in time_r["weekly_hl"]["high_day"].items():
        if d > 25:
            strats.append({
                "name": f"Weekly High — {d_name}", "type": "time",
                "edge": round(d-20,1), "win_rate": d,
                "samples": time_r["weekly_hl"]["weeks"],
                "action": f"short_bias_{d_name}"
            })

    for ema, d in mr_r["ema_bounce"].items():
        if d["bounce_rate"] > 53:
            strats.append({
                "name": f"{ema} Bounce", "type": "mean_rev",
                "edge": round(d["bounce_rate"]-50,1), "win_rate": d["bounce_rate"],
                "samples": d["touches"], "action": "buy_at_ema"
            })

    for rsi, d in mr_r["rsi_extremes"].items():
        if d["reversal_pct"] > 53:
            strats.append({
                "name": f"{rsi} Reversal", "type": "mean_rev",
                "edge": round(d["reversal_pct"]-50,1), "win_rate": d["reversal_pct"],
                "samples": d["count"], "action": d["type"]
            })

    if mr_r["momentum"] and mr_r["momentum"].get("cont_3bar",0) > 53:
        m = mr_r["momentum"]
        strats.append({
            "name": "Large Candle Momentum", "type": "momentum",
            "edge": round(m["cont_3bar"]-50,1), "win_rate": m["cont_3bar"],
            "samples": m["large_candle_count"], "action": "follow_momentum"
        })

    for d_str in ["bullish","bearish"]:
        for l, v in time_r["streaks"].get(d_str,{}).items():
            if l >= 5 and v["reversal_pct"] > 55:
                strats.append({
                    "name": f"{l}-Candle {d_str.title()} Reversal", "type": "time",
                    "edge": round(v["reversal_pct"]-50,1), "win_rate": v["reversal_pct"],
                    "samples": v["count"], "action": "fade_streak"
                })

    comp = vol_r.get("compression",{})
    for k, v in comp.items():
        if v["expansion_prob"] > 53:
            strats.append({
                "name": f"Compression Breakout ({k})", "type": "volatility",
                "edge": round(v["expansion_prob"]-50,1), "win_rate": v["expansion_prob"],
                "samples": v["count"], "action": "breakout"
            })

    strats.sort(key=lambda x: x["edge"], reverse=True)

    # Grade
    if strats:
        avg_e = np.mean([s["edge"] for s in strats[:5]])
        grade = "A" if avg_e > 8 else "B" if avg_e > 5 else "C" if avg_e > 3 else "D"
    else:
        grade = "D"; avg_e = 0

    results[symbol] = {
        "grade": grade,
        "avg_edge": round(avg_e, 1),
        "strategies": strats[:10],
        "time_structure": time_r,
        "volatility": vol_r,
        "mean_reversion": mr_r
    }

    data_dict[symbol] = df
    print(f"Grade: {grade} ({len(strats)} strats) [{time.time()-t0:.1f}s]")

print("\nCorrelations...", end=" ", flush=True)
results["_correlations"] = quick_correlation(data_dict)
print("Done!")

# Save
def clean(obj):
    if isinstance(obj, dict): return {str(k): clean(v) for k,v in obj.items()}
    if isinstance(obj, list): return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating, float)):
        if obj != obj or abs(obj) == float('inf'): return None
        return float(obj)
    if isinstance(obj, np.ndarray): return clean(obj.tolist())
    return obj

os.makedirs("output", exist_ok=True)
with open("output/analysis_results.json","w") as f:
    json.dump(clean(results), f, indent=2, default=str)

print(f"\n✓ Saved to output/analysis_results.json [{time.time()-start:.1f}s total]")
