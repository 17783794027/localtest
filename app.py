#!/usr/bin/env python3
"""
localtest - 本地ETF回测 Web 平台
"""

import json
import os
import threading
import uuid
from pathlib import Path
from datetime import datetime

from flask import Flask, render_template, request, jsonify, session, send_file
import pandas as pd
import numpy as np

from engine.backtest import run_backtest
from engine.data import download_history, list_etf, get_price_df
from engine.metrics import calc_metrics

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "localtest-secret")

# 回测结果存储
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# 后台任务
_tasks: dict = {}
_data_cache: dict = {}


# ── 页面路由 ──

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/backtest/new")
def backtest_new():
    return render_template("backtest_config.html")


@app.route("/backtest/<bid>")
def backtest_result(bid):
    return render_template("result.html", bid=bid)


@app.route("/backtest/<bid>/running")
def backtest_running(bid):
    return render_template("running.html", bid=bid)


# ── API: ETF列表 ──

@app.route("/api/etf/list")
def api_etf_list():
    etfs = list_etf()
    return jsonify(etfs)


# ── API: 数据下载 ──

@app.route("/api/data/download", methods=["POST"])
def api_download():
    data = request.get_json()
    codes = data.get("codes", [])
    start = data.get("start", "2023-01-01")
    end = data.get("end", "2025-12-31")

    def _task(task_id):
        try:
            etf_list = [(c, "SH" if c.startswith(("51", "58")) else "SZ") for c in codes]
            result = download_history(etf_list, start, end)
            _data_cache[task_id] = {"status": "done", "codes": list(result.keys())}
        except Exception as e:
            _data_cache[task_id] = {"status": "error", "error": str(e)}

    tid = str(uuid.uuid4())[:8]
    _tasks[tid] = threading.Thread(target=_task, args=(tid,), daemon=True)
    _tasks[tid].start()
    return jsonify({"task_id": tid})


@app.route("/api/data/status/<tid>")
def api_data_status(tid):
    result = _data_cache.get(tid, {"status": "running"})
    return jsonify(result)


# ── API: 运行回测 ──

@app.route("/api/backtest/run", methods=["POST"])
def api_backtest_run():
    data = request.get_json()
    codes = data.get("codes", [])
    start = data.get("start", "2023-01-01")
    end = data.get("end", "2025-12-31")
    capital = float(data.get("capital", 1_000_000))
    holdings = int(data.get("holdings", 1))
    lookback = int(data.get("lookback", 25))

    bid = str(uuid.uuid4())[:8]

    def _run(bid, codes, start, end, capital, holdings, lookback):
        try:
            result_path = RESULTS_DIR / f"{bid}.json"
            status_path = RESULTS_DIR / f"{bid}_status.json"

            # 写入运行状态
            _write_json(status_path, {"status": "downloading", "progress": 0})

            # 下载数据
            etf_list = [(c, "SH" if c.startswith(("51", "58")) else "SZ") for c in codes]
            df_dict = download_history(etf_list, start, end)

            _write_json(status_path, {"status": "running", "progress": 50})

            # 构建价格矩阵
            price_df = get_price_df(df_dict, codes, "close")

            # 运行回测
            result = run_backtest(
                price_df=price_df,
                start_date=start,
                end_date=end,
                initial_capital=capital,
                holdings_num=holdings,
                lookback_days=lookback,
            )

            # 保存结果
            result["id"] = bid
            result["timestamp"] = datetime.now().isoformat()
            result["config"] = {
                "codes": codes,
                "start": start,
                "end": end,
                "capital": capital,
                "holdings": holdings,
                "lookback": lookback,
            }

            if "error" not in result:
                # 将 equity_curve Series 转为列表
                eq = result["equity_curve"]
                result["equity_curve"] = [
                    {"date": str(d.date()), "value": round(v, 2)}
                    for d, v in eq.items()
                ]
                result["strategy_name"] = "五福ETF动量轮动"

            _write_json(result_path, result)
            _write_json(status_path, {"status": "done", "progress": 100})

        except Exception as e:
            _write_json(status_path, {"status": "error", "error": str(e)})
            import traceback
            _write_json(RESULTS_DIR / f"{bid}.json", {"error": str(e), "traceback": traceback.format_exc()})

    thread = threading.Thread(target=_run, args=(bid, codes, start, end, capital, holdings, lookback), daemon=True)
    thread.start()

    return jsonify({"backtest_id": bid})


@app.route("/api/backtest/<bid>/status")
def api_backtest_status(bid):
    status_path = RESULTS_DIR / f"{bid}_status.json"
    if status_path.exists():
        return jsonify(_read_json(status_path))
    result_path = RESULTS_DIR / f"{bid}.json"
    if result_path.exists():
        return jsonify({"status": "done", "progress": 100})
    return jsonify({"status": "pending"})


@app.route("/api/backtest/<bid>/result")
def api_backtest_result(bid):
    result_path = RESULTS_DIR / f"{bid}.json"
    if result_path.exists():
        result = _read_json(result_path)
        # 过滤 equity_curve 为图表准备
        if "equity_curve" in result and isinstance(result["equity_curve"], list):
            eq = result["equity_curve"]
            if len(eq) > 500:
                step = len(eq) // 500
                result["equity_curve_thinned"] = eq[::step]
            else:
                result["equity_curve_thinned"] = eq
        return jsonify(result)
    return jsonify({"error": "未找到结果"}), 404


@app.route("/api/backtest/list")
def api_backtest_list():
    """列出所有回测"""
    results = []
    for f in sorted(RESULTS_DIR.glob("*.json")):
        if f.name.endswith("_status.json"):
            continue
        try:
            data = _read_json(f)
            if "id" in data:
                results.append({
                    "id": data["id"],
                    "name": data.get("strategy_name", "未命名"),
                    "timestamp": data.get("timestamp", ""),
                    "config": data.get("config", {}),
                    "metrics": {
                        "total_return_pct": data.get("metrics", {}).get("total_return_pct", 0),
                        "annual_return_pct": data.get("metrics", {}).get("annual_return_pct", 0),
                        "max_drawdown_pct": data.get("metrics", {}).get("max_drawdown_pct", 0),
                        "sharpe": data.get("metrics", {}).get("sharpe", 0),
                    },
                })
        except:
            pass
    return jsonify(sorted(results, key=lambda x: x["timestamp"], reverse=True))


@app.route("/api/backtest/<bid>/csv")
def api_backtest_csv(bid):
    """导出交易日净值 CSV"""
    result_path = RESULTS_DIR / f"{bid}.json"
    if not result_path.exists():
        return "未找到", 404
    data = _read_json(result_path)
    eq = data.get("equity_curve", [])
    if not eq:
        return "无数据", 404

    import csv, io
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["date", "equity"])
    for row in eq:
        writer.writerow([row["date"], row["value"]])

    from flask import Response
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment;filename=backtest_{bid}.csv"},
    )


@app.route("/api/backtest/compare", methods=["POST"])
def api_backtest_compare():
    """比较多个回测结果"""
    data = request.get_json()
    bids = data.get("bids", [])
    results = []
    for bid in bids:
        result_path = RESULTS_DIR / f"{bid}.json"
        if result_path.exists():
            r = _read_json(result_path)
            results.append({
                "id": bid,
                "name": f"回测 {bid[:6]}",
                "config": r.get("config", {}),
                "metrics": r.get("metrics", {}),
                "equity_curve_thinned": r.get("equity_curve_thinned", []),
            })
    return jsonify(results)


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", 5000))
    print(f"localtest 启动: http://{host}:{port}")
    app.run(host=host, port=port, debug=True)
