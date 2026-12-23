import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import torch

KRONOS_DIR = os.environ.get("KRONOS_DIR", os.path.join(os.path.dirname(__file__), "Kronos"))
sys.path.insert(0, KRONOS_DIR)

from model import Kronos, KronosTokenizer, KronosPredictor

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
ET = ZoneInfo("America/New_York")
BJT = ZoneInfo("Asia/Shanghai")

# Fixed major US market holidays (month, day) for future timestamp generation
US_FIXED_HOLIDAYS = {(1, 1), (6, 19), (7, 4), (12, 25)}

TARGETS = [
    {"symbol": "BTC-USD", "name": "比特币", "asset_type": "crypto"},
    {"symbol": "NVDA", "name": "英伟达", "asset_type": "stock"},
    {"symbol": "AMD", "name": "AMD", "asset_type": "stock"},
    {"symbol": "MU", "name": "美光", "asset_type": "stock"},
    {"symbol": "ANT", "name": "Anthropic", "asset_type": "stock"},
    {"symbol": "SPCX", "name": "SpaceX", "asset_type": "stock"},
]


def is_us_holiday(d):
    return (d.month, d.day) in US_FIXED_HOLIDAYS


def next_us_trading_hours(last_ts_utc, n_steps):
    dt = pd.to_datetime(last_ts_utc).tz_convert(ET)
    session_hours = [(9, 30), (10, 30), (11, 30), (12, 30), (13, 30), (14, 30), (15, 30)]
    out = []
    cur_date = dt.date()
    cur_hm = (dt.hour, dt.minute)
    while len(out) < n_steps:
        if cur_date.weekday() < 5 and not is_us_holiday(cur_date):
            for h, m in session_hours:
                if cur_date == dt.date() and (h, m) <= cur_hm:
                    continue
                t_et = datetime(cur_date.year, cur_date.month, cur_date.day, h, m, tzinfo=ET)
                out.append(pd.Timestamp(t_et.astimezone(timezone.utc)))
                if len(out) >= n_steps:
                    break
        cur_date = cur_date + timedelta(days=1)
    return pd.Series(out)


def next_us_trading_days(last_ts_utc, n_steps):
    dt = pd.to_datetime(last_ts_utc).tz_convert(ET)
    cur_date = dt.date() + timedelta(days=1)
    out = []
    while len(out) < n_steps:
        if cur_date.weekday() < 5 and not is_us_holiday(cur_date):
            t_et = datetime(cur_date.year, cur_date.month, cur_date.day, 9, 30, tzinfo=ET)
            out.append(pd.Timestamp(t_et.astimezone(timezone.utc)))
        cur_date = cur_date + timedelta(days=1)
    return pd.Series(out)


def fetch_binance_vision(interval="1h", limit=500):
    url = "https://data-api.binance.vision/api/v3/klines"
    r = requests.get(url, params={"symbol": "BTCUSDT", "interval": interval, "limit": limit}, timeout=20)
    r.raise_for_status()
    data = r.json()
    now_ms = int(time.time() * 1000)
    rows = []
    for k in data:
        rows.append({
            "timestamps": pd.to_datetime(int(k[0]), unit="ms", utc=True),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
            "amount": float(k[7]),
            "is_closed": int(k[6]) < now_ms,
        })
    df = pd.DataFrame(rows)
    return df[df["is_closed"]].reset_index(drop=True)


def fetch_okx(interval="1h", limit=500):
    bar = {"1h": "1H", "1d": "1Dutc"}[interval]
    url = "https://www.okx.com/api/v5/market/candles"
    rows, after = [], None
    while len(rows) < limit:
        params = {"instId": "BTC-USDT", "bar": bar, "limit": "100"}
        if after:
            params["after"] = str(after)
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        batch = r.json().get("data") or []
        if not batch:
            break
        for k in batch:
            rows.append({
                "ts_ms": int(k[0]),
                "timestamps": pd.to_datetime(int(k[0]), unit="ms", utc=True),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "amount": float(k[7]),
                "is_closed": str(k[8]) == "1",
            })
        after = batch[-1][0]
        if len(batch) < 100:
            break
    df = pd.DataFrame(rows).drop_duplicates(subset=["ts_ms"]).sort_values("ts_ms")
    return df[df["is_closed"]].tail(limit).reset_index(drop=True).drop(columns=["ts_ms"])


def fetch_btc_klines(interval="1h", limit=500):
    errs = []
    for name, fn in [("binance_vision", fetch_binance_vision), ("okx", fetch_okx)]:
        try:
            df = fn(interval=interval, limit=limit)
            if len(df) >= 60:
                return df, name
        except Exception as e:
            errs.append(f"{name}: {e}")
    raise RuntimeError(f"BTC {interval} failed: {errs}")


def fetch_yahoo_klines(symbol, interval="1h"):
    rng = "60d" if interval == "1h" else "1y"
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    r = requests.get(
        url,
        params={"range": rng, "interval": interval, "includePrePost": "false"},
        headers={"User-Agent": UA},
        timeout=20,
    )
    r.raise_for_status()
    res = (r.json().get("chart") or {}).get("result") or []
    if not res:
        raise RuntimeError(f"Empty Yahoo result for {symbol} {interval}")
    res = res[0]
    ts = res.get("timestamp") or []
    q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    o, h, l, c, v = q.get("open") or [], q.get("high") or [], q.get("low") or [], q.get("close") or [], q.get("volume") or []

    rows = []
    for i, t in enumerate(ts):
        if i >= len(c) or c[i] is None:
            continue
        cc = float(c[i])
        oo = float(o[i]) if i < len(o) and o[i] is not None else cc
        hh = float(h[i]) if i < len(h) and h[i] is not None else cc
        ll = float(l[i]) if i < len(l) and l[i] is not None else cc
        vv = float(v[i]) if i < len(v) and v[i] is not None else 0.0
        amt = vv * (oo + hh + ll + cc) / 4.0
        rows.append({
            "ts": int(t),
            "timestamps": pd.to_datetime(int(t), unit="s", utc=True),
            "open": oo,
            "high": hh,
            "low": ll,
            "close": cc,
            "volume": vv,
            "amount": amt,
        })
    df = pd.DataFrame(rows).drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    # Drop trailing synthetic 0-volume tick if market just ticked
    if len(df) > 2 and df.iloc[-1]["volume"] == 0 and df.iloc[-1]["high"] == df.iloc[-1]["low"]:
        df = df.iloc[:-1].reset_index(drop=True)
    return df.drop(columns=["ts"]), "yahoo"


def run_mc(predictor, df_hist, pred_len, freq, asset_type, n_samples=20, T=1.0, top_p=0.95, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    df_in = df_hist[["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
    x_ts = pd.Series(pd.to_datetime(df_hist["timestamps"]).reset_index(drop=True))
    last_ts = x_ts.iloc[-1]

    if asset_type == "crypto":
        delta = pd.Timedelta(hours=1) if freq == "1h" else pd.Timedelta(days=1)
        y_ts = pd.Series([last_ts + delta * (i + 1) for i in range(pred_len)])
    else:
        y_ts = next_us_trading_hours(last_ts, pred_len) if freq == "1h" else next_us_trading_days(last_ts, pred_len)

    t0 = time.time()
    pred_dfs = predictor.predict_batch(
        df_list=[df_in] * n_samples,
        x_timestamp_list=[x_ts] * n_samples,
        y_timestamp_list=[y_ts] * n_samples,
        pred_len=pred_len,
        T=T,
        top_k=0,
        top_p=top_p,
        sample_count=1,
        verbose=False,
    )
    elapsed = round(time.time() - t0, 2)

    closes = np.stack([p["close"].values for p in pred_dfs], axis=0)
    last_close = float(df_in["close"].iloc[-1])

    hist_win = min(len(df_in) - 1, pred_len)
    hist_closes = df_in["close"].values[-(hist_win + 1):]
    hist_vol = float(np.std(np.diff(np.log(np.maximum(hist_closes, 1e-8))))) if len(hist_closes) > 2 else 0.01
    path_vols = np.array([
        float(np.std(np.diff(np.log(np.concatenate([[last_close], np.maximum(closes[s], 1e-8)])))))
        for s in range(n_samples)
    ])
    final_closes = closes[:, -1]

    def q(p):
        return [round(float(v), 2) for v in np.percentile(closes, p, axis=0)]

    return {
        "y_ts": y_ts,
        "lookback": int(len(df_in)),
        "base": round(last_close, 2),
        "elapsed": elapsed,
        "mean": [round(float(v), 2) for v in np.mean(closes, axis=0)],
        "p10": q(10),
        "p25": q(25),
        "p50": q(50),
        "p75": q(75),
        "p90": q(90),
        "paths": [[round(float(x), 2) for x in row] for row in closes[:10]],
        "summary": {
            "end_mean": round(float(np.mean(final_closes)), 2),
            "end_mean_pct": round(float((np.mean(final_closes) / last_close - 1.0) * 100), 2),
            "end_median": round(float(np.median(final_closes)), 2),
            "end_median_pct": round(float((np.median(final_closes) / last_close - 1.0) * 100), 2),
            "end_p10": round(float(np.percentile(final_closes, 10)), 2),
            "end_p90": round(float(np.percentile(final_closes, 90)), 2),
            "upside_prob_pct": round(float(np.mean(final_closes > last_close) * 100), 1),
            "vol_amp_prob_pct": round(float(np.mean(path_vols > hist_vol) * 100), 1),
            "hist_step_vol_pct": round(hist_vol * 100, 3),
            "pred_mean_step_vol_pct": round(float(np.mean(path_vols)) * 100, 3),
        },
    }


def fmt_ts(ts_series, freq, asset_type):
    if freq == "1h":
        return [pd.to_datetime(t).tz_convert(BJT).strftime("%m-%d %H:%M") for t in ts_series]
    tz = BJT if asset_type == "crypto" else ET
    return [pd.to_datetime(t).tz_convert(tz).strftime("%m-%d") for t in ts_series]


def forecast_symbol(predictor, cfg):
    sym = cfg["symbol"]
    name = cfg["name"]
    atype = cfg["asset_type"]

    if atype == "crypto":
        df_1h, src_1h = fetch_btc_klines("1h", limit=500)
        df_1d, src_1d = fetch_btc_klines("1d", limit=120)
        lb_1h, pred_1h, bt_len = 360, 24, 24
        lb_1d, pred_1d = 60, 14
        hist_show_1h, hist_show_1d = 48, 30
    else:
        df_1h, src_1h = fetch_yahoo_klines(sym, "1h")
        df_1d, src_1d = fetch_yahoo_klines(sym, "1d")
        lb_1h = min(280, len(df_1h))
        pred_1h, bt_len = 21, 14
        lb_1d = min(60, len(df_1d))
        pred_1d = 10
        hist_show_1h = min(42, len(df_1h))
        hist_show_1d = min(30, len(df_1d))

    note = ""
    if atype == "stock" and len(df_1d) < 40:
        note = f"次新股(仅{len(df_1d)}日线)"

    r1h = run_mc(predictor, df_1h.iloc[-lb_1h:].reset_index(drop=True), pred_1h, "1h", atype, n_samples=20)
    r1d = run_mc(predictor, df_1d.iloc[-lb_1d:].reset_index(drop=True), pred_1d, "1d", atype, n_samples=20)

    bt_lb = min(lb_1h, len(df_1h) - bt_len)
    hist_bt = df_1h.iloc[-(bt_lb + bt_len):-bt_len].reset_index(drop=True)
    act_bt = df_1h.iloc[-bt_len:].reset_index(drop=True)
    rbt = run_mc(predictor, hist_bt, bt_len, "1h", atype, n_samples=12)
    act_closes = [round(float(v), 2) for v in act_bt["close"].values]
    pred_arr = np.array(rbt["mean"])
    act_arr = np.array(act_closes)
    mae = float(np.mean(np.abs(pred_arr - act_arr)))
    mape = float(np.mean(np.abs(pred_arr - act_arr) / np.maximum(act_arr, 1e-8)) * 100)
    in_band = float(np.mean((act_arr >= np.array(rbt["p10"])) & (act_arr <= np.array(rbt["p90"]))) * 100)
    dir_match = bool((act_arr[-1] > rbt["base"]) == (pred_arr[-1] > rbt["base"]))

    h1_slice = df_1h.iloc[-hist_show_1h:]
    d1_slice = df_1d.iloc[-hist_show_1d:]
    bt_slice = df_1h.iloc[-(hist_show_1h):-bt_len] if len(df_1h) > hist_show_1h else df_1h.iloc[:-bt_len]

    print(
        f"[{sym}] 1H->{pred_1h}: {r1h['summary']['end_mean']} ({r1h['summary']['end_mean_pct']}%, up={r1h['summary']['upside_prob_pct']}%) | "
        f"1D->{pred_1d}: {r1d['summary']['end_mean']} ({r1d['summary']['end_mean_pct']}%) | "
        f"BT: MAE={mae:.2f} ({mape:.2f}%), in80={in_band:.1f}%, dir={dir_match} | "
        f"t={r1h['elapsed']+r1d['elapsed']+rbt['elapsed']:.1f}s"
    )

    return {
        "symbol": sym,
        "name": name,
        "asset_type": atype,
        "note": note,
        "data_source": src_1h,
        "v1h": {
            "lookback": r1h["lookback"],
            "hist_x": fmt_ts(h1_slice["timestamps"], "1h", atype),
            "hist_y": [round(float(v), 2) for v in h1_slice["close"].values],
            "pred_x": fmt_ts(r1h["y_ts"], "1h", atype),
            "mean": r1h["mean"],
            "p10": r1h["p10"],
            "p25": r1h["p25"],
            "p50": r1h["p50"],
            "p75": r1h["p75"],
            "p90": r1h["p90"],
            "paths": r1h["paths"],
            "summary": r1h["summary"],
            "base": r1h["base"],
        },
        "v1d": {
            "lookback": r1d["lookback"],
            "hist_x": fmt_ts(d1_slice["timestamps"], "1d", atype),
            "hist_y": [round(float(v), 2) for v in d1_slice["close"].values],
            "pred_x": fmt_ts(r1d["y_ts"], "1d", atype),
            "mean": r1d["mean"],
            "p10": r1d["p10"],
            "p25": r1d["p25"],
            "p50": r1d["p50"],
            "p75": r1d["p75"],
            "p90": r1d["p90"],
            "paths": r1d["paths"],
            "summary": r1d["summary"],
            "base": r1d["base"],
        },
        "vbt": {
            "lookback": rbt["lookback"],
            "hist_x": fmt_ts(bt_slice["timestamps"], "1h", atype),
            "hist_y": [round(float(v), 2) for v in bt_slice["close"].values],
            "pred_x": fmt_ts(act_bt["timestamps"], "1h", atype),
            "mean": rbt["mean"],
            "p10": rbt["p10"],
            "p25": rbt["p25"],
            "p50": rbt["p50"],
            "p75": rbt["p75"],
            "p90": rbt["p90"],
            "actual": act_closes,
            "summary": rbt["summary"],
            "eval": {
                "actual_end_close": act_closes[-1],
                "actual_end_pct": round(float((act_closes[-1] / rbt["base"] - 1.0) * 100), 2),
                "mae_usd": round(mae, 2),
                "mape_pct": round(mape, 2),
                "actual_within_p10_p90_pct": round(in_band, 1),
                "direction_match": dir_match,
            },
            "base": rbt["base"],
        },
    }


def main():
    print("Loading NeoQuasar/Kronos-small & Kronos-Tokenizer-base...")
    t0 = time.time()
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    tokenizer.eval()
    model.eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    items = {}
    errors = {}
    for cfg in TARGETS:
        sym = cfg["symbol"]
        try:
            items[sym] = forecast_symbol(predictor, cfg)
        except Exception as e:
            errors[sym] = str(e)
            print(f"[{sym}] FAILED: {e}")

    if not items:
        raise RuntimeError(f"All symbols failed: {errors}")

    payload = {
        "updated_at_ts": int(time.time()),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "NeoQuasar/Kronos-small",
        "source": "github-actions",
        "symbols": list(items.keys()),
        "errors": errors,
        "items": items,
    }

    with open("kronos_forecasts_latest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    push_url = os.environ.get("VPS_PUSH_URL", "").strip()
    push_token = os.environ.get("KRONOS_PUSH_TOKEN", "").strip()
    if not push_url or not push_token:
        raise RuntimeError("Missing VPS_PUSH_URL or KRONOS_PUSH_TOKEN secret")

    if push_url.endswith("/api/kronos/btc"):
        push_url = push_url[:-len("/api/kronos/btc")] + "/api/kronos/forecasts"

    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    last_err = None
    for attempt in range(1, 4):
        try:
            resp = requests.post(
                push_url,
                headers={"Authorization": f"Bearer {push_token}", "Content-Type": "application/json"},
                data=raw,
                timeout=30,
            )
            resp.raise_for_status()
            print(f"Push succeeded (attempt {attempt}, {len(raw)} bytes): {resp.text}")
            return
        except Exception as e:
            last_err = e
            print(f"Push attempt {attempt} failed: {e}")
            time.sleep(5)
    raise RuntimeError(f"Failed to push forecasts to VPS: {last_err}")


if __name__ == "__main__":
    main()
