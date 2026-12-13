"""
Trading Dashboard
=================
Flask web app serving a professional dashboard for the Market Statistical Agent.

Reads from:
  - output/paper_trades.db          SQLite trade log
  - output/analysis_results.json    Weekly analysis cache
  - output/signal_history.json      All signals generated
  - output/quality_setups.json      70%+ backtested combinations
  - output/backtest_results.json    Full backtest stats
  - output/strategy_performance.json  Rolling performance

Usage:
    python dashboard.py              # http://localhost:5000
    python dashboard.py --port 8080
    python dashboard.py --no-browser
    python dashboard.py --db path/to/trades.db
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import webbrowser
from datetime import datetime, timezone, timedelta
from pathlib import Path
from threading import Timer

import numpy as np

try:
    from flask import Flask, jsonify, render_template, request
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False

UTC       = timezone.utc
logger    = logging.getLogger(__name__)
BASE_DIR  = Path(__file__).parent
OUT_DIR   = BASE_DIR / "output"
TMPL_DIR  = BASE_DIR / "templates"


# ── Data helpers ──────────────────────────────────────────────

def _db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _load_json(name: str) -> dict | list:
    p = OUT_DIR / name
    if p.exists():
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _pf(outcomes: list) -> float:
    gains  = sum(r for r in outcomes if r > 0)
    losses = sum(abs(r) for r in outcomes if r < 0)
    return round(gains / losses, 3) if losses else (float("inf") if gains else 1.0)


def _max_dd(outcomes: list) -> float:
    if len(outcomes) < 2:
        return 0.0
    eq   = np.cumsum([0.0] + list(outcomes))
    peak = np.maximum.accumulate(eq)
    return round(float(np.max(peak - eq)), 2)


def _sharpe(outcomes: list) -> float:
    if len(outcomes) < 2:
        return 0.0
    a   = np.array(outcomes, dtype=float)
    std = np.std(a, ddof=1)
    return round(float(np.mean(a) / std) if std else 0.0, 3)


def _streak(bools: list[bool]) -> dict:
    """Return current streak: {type: 'win'|'loss', count: n}"""
    if not bools:
        return {"type": "none", "count": 0}
    last   = bools[-1]
    count  = 0
    for b in reversed(bools):
        if b == last:
            count += 1
        else:
            break
    return {"type": "win" if last else "loss", "count": count}


def _metrics(rows: list[sqlite3.Row]) -> dict:
    closed  = [r for r in rows if r["status"] != "open"]
    open_   = [r for r in rows if r["status"] == "open"]
    outcomes = [r["pnl_r"] for r in closed if r["pnl_r"] is not None]
    wins     = [r for r in closed if (r["pnl_r"] or 0) > 0]
    losses   = [r for r in closed if (r["pnl_r"] or 0) <= 0]
    wr       = round(len(wins) / len(closed) * 100, 1) if closed else 0.0
    exp      = round(float(np.mean(outcomes)), 4) if outcomes else 0.0
    bools    = [(r["pnl_r"] or 0) > 0 for r in closed]
    return {
        "total_trades":     len(rows),
        "closed_trades":    len(closed),
        "open_positions":   len(open_),
        "wins":             len(wins),
        "losses":           len(losses),
        "win_rate":         wr,
        "expectancy_r":     exp,
        "total_pnl_r":      round(sum(outcomes), 2),
        "profit_factor":    _pf(outcomes),
        "max_drawdown_r":   _max_dd(outcomes),
        "sharpe_ratio":     _sharpe(outcomes),
        "streak":           _streak(bools),
        "avg_win_r":        round(np.mean([r["pnl_r"] for r in wins]) if wins else 0, 3),
        "avg_loss_r":       round(np.mean([r["pnl_r"] for r in losses]) if losses else 0, 3),
        "largest_win_r":    round(max((r["pnl_r"] or 0) for r in wins) if wins else 0, 2),
        "largest_loss_r":   round(min((r["pnl_r"] or 0) for r in losses) if losses else 0, 2),
    }


# ── Flask app factory ─────────────────────────────────────────

def create_app(db_path: str) -> "Flask":
    TMPL_DIR.mkdir(exist_ok=True)
    app = Flask(__name__, template_folder=str(TMPL_DIR))
    app.config["DB_PATH"] = db_path

    # ── Page ──────────────────────────────────────────────────

    @app.route("/")
    def index():
        return render_template("dashboard.html")

    # ── API: Overview ─────────────────────────────────────────

    @app.route("/api/overview")
    def api_overview():
        conn = _db(app.config["DB_PATH"])
        rows = conn.execute("SELECT * FROM trades ORDER BY timestamp").fetchall()

        all_metrics  = _metrics(rows)
        today        = datetime.now(UTC).date().isoformat()
        today_rows   = [r for r in rows if (r["timestamp"] or "")[:10] == today]
        today_closed = [r for r in today_rows if r["status"] != "open"]

        # Last scan time from analysis cache
        analysis = _load_json("analysis_results.json")
        last_scan = None
        for sym_data in analysis.values():
            if isinstance(sym_data, dict) and "analyzed_at" in sym_data:
                last_scan = sym_data["analyzed_at"]
                break

        try:
            mode_row = conn.execute(
                "SELECT is_paper FROM trades ORDER BY id DESC LIMIT 1"
            ).fetchone()
            mode = "PAPER" if (mode_row is None or mode_row["is_paper"]) else "LIVE"
        except Exception:
            mode = "PAPER"

        conn.close()
        return jsonify({
            **all_metrics,
            "today_trades":   len(today_closed),
            "today_pnl_r":    round(sum((r["pnl_r"] or 0) for r in today_closed), 2),
            "today_open":     len([r for r in today_rows if r["status"] == "open"]),
            "mode":           mode,
            "last_scan":      last_scan,
            "generated_at":   datetime.now(UTC).isoformat(),
        })

    # ── API: Equity curve ─────────────────────────────────────

    @app.route("/api/equity")
    def api_equity():
        conn  = _db(app.config["DB_PATH"])
        rows  = conn.execute(
            "SELECT close_time, pnl_r FROM trades "
            "WHERE status != 'open' AND pnl_r IS NOT NULL "
            "ORDER BY close_time"
        ).fetchall()
        conn.close()

        points    = []
        cumulative = 0.0
        peak       = 0.0
        for r in rows:
            cumulative += r["pnl_r"]
            peak        = max(peak, cumulative)
            drawdown    = round(peak - cumulative, 3)
            points.append({
                "date":       (r["close_time"] or "")[:10],
                "cumulative": round(cumulative, 3),
                "drawdown":   drawdown,
            })
        return jsonify(points)

    # ── API: Daily P&L bar chart ──────────────────────────────

    @app.route("/api/daily_pnl")
    def api_daily_pnl():
        conn = _db(app.config["DB_PATH"])
        rows = conn.execute(
            "SELECT DATE(close_time) as d, SUM(pnl_r) as pnl, COUNT(*) as n "
            "FROM trades WHERE status != 'open' AND pnl_r IS NOT NULL "
            "GROUP BY d ORDER BY d DESC LIMIT 60"
        ).fetchall()
        conn.close()
        return jsonify([{"date": r["d"], "pnl_r": round(r["pnl"] or 0, 3),
                         "trades": r["n"]} for r in reversed(rows)])

    # ── API: Trades ───────────────────────────────────────────

    @app.route("/api/trades")
    def api_trades():
        conn   = _db(app.config["DB_PATH"])
        symbol = request.args.get("symbol", "")
        status = request.args.get("status", "")
        page   = int(request.args.get("page", 1))
        limit  = int(request.args.get("limit", 50))

        where_parts = []
        params = []
        if symbol:
            where_parts.append("symbol = ?")
            params.append(symbol)
        if status:
            where_parts.append("status = ?")
            params.append(status)
        where = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

        total = conn.execute(
            f"SELECT COUNT(*) FROM trades {where}", params
        ).fetchone()[0]

        rows = conn.execute(
            f"SELECT * FROM trades {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            params + [limit, (page - 1) * limit]
        ).fetchall()
        conn.close()

        def _row(r):
            pnl_r = r["pnl_r"]
            return {
                "id":             r["id"],
                "timestamp":      r["timestamp"],
                "symbol":         r["symbol"],
                "direction":      r["direction"],
                "entry_price":    r["entry_price"],
                "sl_price":       r["sl_price"],
                "tp_price":       r["tp_price"],
                "close_price":    r["close_price"],
                "close_time":     r["close_time"],
                "lot_size":       r["lot_size"],
                "sl_pips":        r["sl_pips"],
                "tp_pips":        r["tp_pips"],
                "risk_reward":    r["risk_reward"],
                "win_rate":       r["win_rate"],
                "signal_strength": r["signal_strength"],
                "confluence":     r["confluence"],
                "status":         r["status"],
                "pnl_r":          round(pnl_r, 3) if pnl_r is not None else None,
                "pnl_pips":       r["pnl_pips"],
                "is_paper":       bool(r["is_paper"]),
                "mt5_ticket":     r["mt5_ticket"],
            }

        return jsonify({"total": total, "page": page, "limit": limit,
                        "trades": [_row(r) for r in rows]})

    # ── API: Performance breakdown ────────────────────────────

    @app.route("/api/performance")
    def api_performance():
        conn = _db(app.config["DB_PATH"])
        rows = conn.execute(
            "SELECT * FROM trades WHERE status != 'open' AND pnl_r IS NOT NULL "
            "ORDER BY close_time"
        ).fetchall()
        conn.close()

        now = datetime.now(UTC)

        def _window(days):
            cutoff = (now - timedelta(days=days)).isoformat()
            subset = [r for r in rows if (r["close_time"] or "") >= cutoff]
            if not subset:
                return {"trades": 0, "win_rate": 0, "expectancy": 0, "pnl_r": 0}
            outcomes = [r["pnl_r"] for r in subset]
            wins     = sum(1 for r in subset if r["pnl_r"] > 0)
            return {
                "trades":     len(subset),
                "win_rate":   round(wins / len(subset) * 100, 1),
                "expectancy": round(float(np.mean(outcomes)), 4),
                "pnl_r":      round(sum(outcomes), 2),
                "profit_factor": _pf(outcomes),
            }

        # Per instrument
        by_symbol: dict = {}
        for r in rows:
            sym = r["symbol"] or "?"
            by_symbol.setdefault(sym, []).append(r["pnl_r"])
        by_symbol_stats = {}
        for sym, outs in by_symbol.items():
            wins = sum(1 for x in outs if x > 0)
            by_symbol_stats[sym] = {
                "trades":     len(outs),
                "win_rate":   round(wins / len(outs) * 100, 1),
                "expectancy": round(float(np.mean(outs)), 4),
                "pnl_r":      round(sum(outs), 2),
                "profit_factor": _pf(outs),
            }

        # Per signal strength
        by_strength: dict = {}
        for r in rows:
            s = r["signal_strength"] or "UNKNOWN"
            by_strength.setdefault(s, []).append(r["pnl_r"])
        by_strength_stats = {
            s: {
                "trades":     len(outs),
                "win_rate":   round(sum(1 for x in outs if x > 0) / len(outs) * 100, 1),
                "expectancy": round(float(np.mean(outs)), 4),
                "pnl_r":      round(sum(outs), 2),
            }
            for s, outs in by_strength.items()
        }

        # Rolling 20-trade win rate for chart
        rolling_wr = []
        window = 20
        for i in range(len(rows)):
            if i < window - 1:
                rolling_wr.append(None)
            else:
                chunk = rows[i - window + 1: i + 1]
                wins  = sum(1 for r in chunk if r["pnl_r"] > 0)
                rolling_wr.append(round(wins / window * 100, 1))

        rolling_data = [
            {"date": (rows[i]["close_time"] or "")[:10], "win_rate": rolling_wr[i]}
            for i in range(len(rows))
            if rolling_wr[i] is not None
        ]

        # R-multiple distribution for histogram
        distribution = [round(r["pnl_r"], 1) for r in rows]

        return jsonify({
            "by_period": {
                "7d":  _window(7),
                "30d": _window(30),
                "90d": _window(90),
                "all": {
                    "trades":     len(rows),
                    "win_rate":   round(sum(1 for r in rows if r["pnl_r"] > 0) / max(len(rows), 1) * 100, 1),
                    "expectancy": round(float(np.mean([r["pnl_r"] for r in rows])) if rows else 0, 4),
                    "pnl_r":      round(sum(r["pnl_r"] for r in rows), 2),
                    "profit_factor": _pf([r["pnl_r"] for r in rows]),
                },
            },
            "by_symbol":   by_symbol_stats,
            "by_strength": by_strength_stats,
            "rolling_wr":  rolling_data,
            "distribution": distribution,
        })

    # ── API: Signals ──────────────────────────────────────────

    @app.route("/api/signals")
    def api_signals():
        data  = _load_json("signal_history.json")
        sigs  = data if isinstance(data, list) else data.get("signals", [])
        limit = int(request.args.get("limit", 100))
        sym   = request.args.get("symbol", "")
        if sym:
            sigs = [s for s in sigs if s.get("symbol") == sym]
        # newest first
        sigs = list(reversed(sigs[-2000:]))[:limit]
        return jsonify(sigs)

    # ── API: Best setups (backtest) ───────────────────────────

    @app.route("/api/setups")
    def api_setups():
        quality  = _load_json("quality_setups.json")
        backtest = _load_json("backtest_results.json")

        # Build a flat list of all quality setups
        flat = []
        for symbol, sym_data in quality.items():
            if not isinstance(sym_data, dict):
                continue
            for combo, stats in sym_data.get("setups", {}).items():
                flat.append({
                    "symbol":      symbol,
                    "combination": combo,
                    "conditions":  stats.get("conditions", combo.split("+")),
                    "win_rate":    stats.get("win_rate", 0),
                    "signals":     stats.get("signals", 0),
                    "expectancy":  stats.get("expectancy", 0),
                    "p_value":     stats.get("p_value", 1.0),
                    "significant": stats.get("significant", False),
                })

        flat.sort(key=lambda x: x["expectancy"], reverse=True)

        # Per-symbol summary from backtest for the walk-forward table
        wf_summary = {}
        for sym, res in backtest.items():
            if not isinstance(res, dict):
                continue
            wf = res.get("walk_forward", {})
            ov = res.get("primary", {}).get("overall", {})
            wf_summary[sym] = {
                "bars":         res.get("bars", 0),
                "period_start": res.get("period_start"),
                "period_end":   res.get("period_end"),
                "total_signals": ov.get("total_signals", 0),
                "win_rate":     ov.get("win_rate", 0),
                "expectancy":   ov.get("expectancy", 0),
                "is_win_rate":  wf.get("is_win_rate", 0),
                "oos_win_rate": wf.get("oos_win_rate", 0),
                "decay":        wf.get("win_rate_decay_pct", 0),
                "verdict":      wf.get("verdict", "—"),
                "p_value":      ov.get("p_value", 1.0),
                "significant":  ov.get("significant", False),
            }

        return jsonify({"setups": flat, "backtest_summary": wf_summary})

    # ── API: Open positions ───────────────────────────────────

    @app.route("/api/positions")
    def api_positions():
        conn = _db(app.config["DB_PATH"])
        rows = conn.execute(
            "SELECT * FROM trades WHERE status = 'open' ORDER BY timestamp DESC"
        ).fetchall()
        conn.close()

        def _pos(r):
            return {
                "id":          r["id"],
                "symbol":      r["symbol"],
                "direction":   r["direction"],
                "entry_price": r["entry_price"],
                "sl_price":    r["sl_price"],
                "tp_price":    r["tp_price"],
                "lot_size":    r["lot_size"],
                "risk_reward": r["risk_reward"],
                "win_rate":    r["win_rate"],
                "signal_strength": r["signal_strength"],
                "timestamp":   r["timestamp"],
                "is_paper":    bool(r["is_paper"]),
            }

        return jsonify([_pos(r) for r in rows])

    # ── API: Backtest combo detail ────────────────────────────

    @app.route("/api/backtest_detail")
    def api_backtest_detail():
        symbol   = request.args.get("symbol", "")
        backtest = _load_json("backtest_results.json")
        ml_data  = _load_json("ml_optimization.json")

        if symbol and symbol in backtest:
            res = backtest[symbol]
        elif not symbol:
            res = backtest  # return all if no symbol specified
        else:
            return jsonify({"error": "symbol not found"})

        # Attach ML results for this symbol if available
        ml_sym = ml_data.get(symbol, {}) if ml_data else {}

        if symbol:
            primary = res.get("primary", {})
            return jsonify({
                "symbol":          symbol,
                "period_start":    res.get("period_start"),
                "period_end":      res.get("period_end"),
                "bars":            res.get("bars"),
                "sl_mult":         res.get("sl_mult"),
                "tp_mult":         res.get("tp_mult"),
                "overall":         primary.get("overall", {}),
                "by_condition":    primary.get("by_condition", {}),
                "by_combination":  primary.get("by_combination", {}),
                "walk_forward":    res.get("walk_forward", {}),
                "grid_search":     res.get("grid_search", {}),
                "ml":              ml_sym,
            })
        return jsonify({})

    # ── API: Backtest global summary ──────────────────────────

    @app.route("/api/backtest_summary")
    def api_backtest_summary():
        bt = _load_json("backtest_results.json")
        if not bt:
            return jsonify({"error": "no backtest data"})

        meta = bt.get("_meta", {})

        # Collect best combinations across all symbols
        all_combos = []
        symbol_rows = []
        for sym, res in bt.items():
            if sym.startswith("_") or not isinstance(res, dict):
                continue
            primary = res.get("primary", {})
            ov      = primary.get("overall", {})
            wf      = res.get("walk_forward", {})

            # Per-symbol summary row
            symbol_rows.append({
                "symbol":       sym,
                "period_start": res.get("period_start"),
                "period_end":   res.get("period_end"),
                "bars":         res.get("bars", 0),
                "bars_scanned": primary.get("bars_scanned", 0),
                "bars_tried":   primary.get("bars_tried", 0),
                "signals":      ov.get("total_signals", 0),
                "win_rate":     ov.get("win_rate", 0),
                "expectancy":   ov.get("expectancy", 0),
                "profit_factor": ov.get("profit_factor", 0),
                "max_drawdown_r": ov.get("max_drawdown_r", 0),
                "p_value":      ov.get("p_value", 1.0),
                "significant":  ov.get("significant", False),
                "is_wr":        wf.get("is_win_rate", 0),
                "oos_wr":       wf.get("oos_win_rate", 0),
                "decay":        wf.get("win_rate_decay_pct", 0),
                "verdict":      wf.get("verdict", "—"),
                "best_combo":   primary.get("best_combination"),
                "n_combos":     len(primary.get("by_combination", {})),
                "n_conditions": len(primary.get("by_condition", {})),
                "elapsed_s":    res.get("elapsed_seconds", 0),
            })

            # Collect all combinations for global ranking
            for combo_key, cv in primary.get("by_combination", {}).items():
                if cv.get("signals", 0) >= 15:
                    all_combos.append({
                        "symbol":        sym,
                        "combination":   combo_key,
                        "conditions":    cv.get("conditions", []),
                        "signals":       cv["signals"],
                        "win_rate":      cv["win_rate"],
                        "expectancy":    cv["expectancy"],
                        "profit_factor": cv.get("profit_factor", 0),
                        "max_drawdown_r": cv.get("max_drawdown_r", 0),
                        "p_value":       cv["p_value"],
                        "significant":   cv["significant"],
                        "n_conditions":  len(cv.get("conditions", [])),
                    })

        # Global best combos: sort by expectancy × significance bonus
        all_combos.sort(
            key=lambda x: (
                x["expectancy"] * (1.2 if x["significant"] else 1.0),
                x["win_rate"],
                x["signals"],
            ),
            reverse=True,
        )
        symbol_rows.sort(key=lambda x: x["expectancy"], reverse=True)

        # Per-detector aggregated stats across all symbols
        detector_stats: dict = {}
        for sym, res in bt.items():
            if sym.startswith("_") or not isinstance(res, dict):
                continue
            for det, dv in res.get("primary", {}).get("by_condition", {}).items():
                if det not in detector_stats:
                    detector_stats[det] = {"signals": 0, "wins": 0, "exp_sum": 0.0, "n": 0}
                ds = detector_stats[det]
                n  = dv.get("signals", 0)
                ds["signals"] += n
                ds["wins"]    += round(n * dv.get("win_rate", 0) / 100)
                ds["exp_sum"] += dv.get("expectancy", 0) * n
                ds["n"]       += 1

        detector_rows = []
        for det, ds in detector_stats.items():
            n = ds["signals"]
            detector_rows.append({
                "detector":    det,
                "total_signals": n,
                "avg_win_rate":  round(ds["wins"] / n * 100, 1) if n else 0,
                "avg_expectancy": round(ds["exp_sum"] / n, 4) if n else 0,
                "symbols_active": ds["n"],
            })
        detector_rows.sort(key=lambda x: x["avg_expectancy"], reverse=True)

        return jsonify({
            "meta":            meta,
            "symbol_rows":     symbol_rows,
            "best_combinations": all_combos[:100],
            "detector_stats":  detector_rows,
        })

    # ── API: Backtest combinations (filterable) ────────────────

    @app.route("/api/backtest_combinations")
    def api_backtest_combinations():
        bt       = _load_json("backtest_results.json")
        symbol   = request.args.get("symbol", "")
        min_wr   = float(request.args.get("min_wr",  0))
        min_n    = int(request.args.get("min_n",    10))
        min_exp  = float(request.args.get("min_exp", -99))
        sig_only = request.args.get("sig_only", "false").lower() == "true"
        sort_by  = request.args.get("sort", "expectancy")
        page     = int(request.args.get("page", 1))
        limit    = int(request.args.get("limit", 50))

        rows = []
        for sym, res in bt.items():
            if sym.startswith("_") or not isinstance(res, dict):
                continue
            if symbol and sym != symbol:
                continue
            for combo_key, cv in res.get("primary", {}).get("by_combination", {}).items():
                if cv.get("signals", 0) < min_n:
                    continue
                if cv.get("win_rate", 0) < min_wr:
                    continue
                if cv.get("expectancy", 0) < min_exp:
                    continue
                if sig_only and not cv.get("significant"):
                    continue
                rows.append({
                    "symbol":        sym,
                    "combination":   combo_key,
                    "conditions":    cv.get("conditions", []),
                    "n_conditions":  len(cv.get("conditions", [])),
                    "signals":       cv["signals"],
                    "win_rate":      cv["win_rate"],
                    "expectancy":    cv["expectancy"],
                    "profit_factor": cv.get("profit_factor", 0),
                    "max_drawdown_r": cv.get("max_drawdown_r", 0),
                    "p_value":       cv["p_value"],
                    "significant":   cv["significant"],
                })

        sort_keys = {
            "expectancy":    lambda x: x["expectancy"],
            "win_rate":      lambda x: x["win_rate"],
            "signals":       lambda x: x["signals"],
            "profit_factor": lambda x: x["profit_factor"],
            "p_value":       lambda x: -x["p_value"],
        }
        rows.sort(key=sort_keys.get(sort_by, sort_keys["expectancy"]), reverse=True)

        total  = len(rows)
        paged  = rows[(page - 1) * limit: page * limit]
        return jsonify({"total": total, "page": page, "limit": limit, "rows": paged})

    # ── API: ML optimization results ─────────────────────────

    @app.route("/api/ml")
    def api_ml():
        data = _load_json("ml_optimization.json")
        return jsonify(data if data else {})

    # ── API: Symbols list ─────────────────────────────────────

    @app.route("/api/symbols")
    def api_symbols():
        conn = _db(app.config["DB_PATH"])
        rows = conn.execute(
            "SELECT DISTINCT symbol FROM trades ORDER BY symbol"
        ).fetchall()
        conn.close()
        return jsonify([r["symbol"] for r in rows if r["symbol"]])

    # ── API: Monthly P&L heatmap ──────────────────────────────

    @app.route("/api/monthly")
    def api_monthly():
        conn = _db(app.config["DB_PATH"])
        rows = conn.execute(
            "SELECT strftime('%Y-%m', close_time) as month, "
            "SUM(pnl_r) as pnl, COUNT(*) as trades, "
            "SUM(CASE WHEN pnl_r > 0 THEN 1 ELSE 0 END) as wins "
            "FROM trades WHERE status != 'open' AND pnl_r IS NOT NULL "
            "GROUP BY month ORDER BY month"
        ).fetchall()
        conn.close()
        return jsonify([
            {
                "month":    r["month"],
                "pnl_r":    round(r["pnl"] or 0, 2),
                "trades":   r["trades"],
                "win_rate": round((r["wins"] or 0) / max(r["trades"], 1) * 100, 1),
            }
            for r in rows
        ])

    return app


# ── CLI ────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Trading Dashboard")
    parser.add_argument("--port",       type=int,  default=5000)
    parser.add_argument("--host",       type=str,  default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--db",         type=str,
                        default=str(OUT_DIR / "paper_trades.db"))
    args = parser.parse_args()

    if not FLASK_AVAILABLE:
        print("Flask is required: pip install flask")
        return

    db = Path(args.db)
    if not db.exists():
        print(f"Database not found at {db}")
        print("Run the agent first to generate trades, or specify --db path/to/trades.db")
        # Create empty DB so dashboard still loads
        import sqlite3 as _sq
        db.parent.mkdir(parents=True, exist_ok=True)
        conn = _sq.connect(str(db))
        conn.execute("""CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
            symbol TEXT, direction TEXT, entry_price REAL, sl_price REAL,
            tp_price REAL, lot_size REAL, sl_pips REAL, tp_pips REAL,
            risk_reward REAL, win_rate REAL, strategy_name TEXT,
            confluence TEXT, signal_strength TEXT, status TEXT DEFAULT 'open',
            close_price REAL, close_time TEXT, pnl_pips REAL, pnl_r REAL,
            mt5_ticket INTEGER, is_paper INTEGER DEFAULT 1)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS daily_stats (
            trade_date TEXT PRIMARY KEY, trades_count INTEGER DEFAULT 0,
            daily_pnl_r REAL DEFAULT 0, daily_pnl_usd REAL DEFAULT 0)""")
        conn.commit()
        conn.close()
        print(f"Created empty database at {db}")

    app = create_app(str(db))
    url = f"http://{args.host}:{args.port}"

    if not args.no_browser:
        Timer(1.2, lambda: webbrowser.open(url)).start()

    print(f"\n  Dashboard running at {url}")
    print(f"  Database: {args.db}")
    print(f"  Press Ctrl+C to stop\n")

    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
