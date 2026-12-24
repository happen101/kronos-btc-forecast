import argparse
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
US_FIXED_HOLIDAYS = {(1, 1), (6, 19), (7, 4), (12, 25)}

BTC_TARGET = {"symbol": "BTC-USD", "name": "比特币", "asset_type": "crypto"}
STOCK_TARGETS = [
    {"symbol": "NVDA", "name": "英伟达", "asset_type": "stock"},
    {"symbol": "AMD", "name": "AMD", "asset_type": "stock"},
    {"symbol": "MU", "name": "美光", "asset_type": "stock"},
    {"symbol": "INTC", "name": "英特尔", "asset_type": "stock"},
    {"symbol": "TSLA", "name": "特斯拉", "asset_type": "stock"},
    {"symbol": "ANT", "name": "Anthropic", "asset_type": "stock"},
    {"symbol": "SPCX", "name": "SpaceX", "asset_type": "stock"},
    {"symbol": "MP", "name": "MP Materials", "asset_type": "stock"},
]


def is_us_holiday(d):
    return (d.month, d.day) in US_FIXED_HOLIDAYS


def next_us_trading_hours(last_ts_utc, n_steps, include_ext=True):
    dt = pd.to_datetime(last_ts_utc).tz_convert(ET)
    if include_ext:
        # Pre-market (04:00-09:00), Regular (09:30-15:30), Post-market (16:00-19:00) ET = 17 bars/day
        session_hours = [
            (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0),
            (9, 30), (10, 30), (11, 30), (12, 30), (13, 30), (14, 30), (15, 30),
            (16, 0), (17, 0), (18, 0), (19, 0),
        ]
    else:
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


def fetch_binance_vision(interval="15m", limit=360):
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


def fetch_okx(interval="15m", limit=360):
    bar = {"15m": "15m", "1h": "1H", "1d": "1Dutc"}[interval]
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


def fetch_btc_klines(interval="15m", limit=360):
    errs = []
    for name, fn in [("binance_vision", fetch_binance_vision), ("okx", fetch_okx)]:
        try:
            df = fn(interval=interval, limit=limit)
            if len(df) >= 60:
                return df, name
        except Exception as e:
            errs.append(f"{name}: {type(e).__name__}")
    raise RuntimeError(f"BTC {interval} fetch failed: {errs}")


def fetch_yahoo_klines(symbol, interval="1h", include_prepost=False):
    rng = "30d" if (interval == "1h" and include_prepost) else ("60d" if interval == "1h" else "1y")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    r = requests.get(
        url,
        params={"range": rng, "interval": interval, "includePrePost": "true" if include_prepost else "false"},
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
        t_int = int(t)
        ts_utc = pd.to_datetime(t_int, unit="s", utc=True)
        # Drop Yahoo's 1-minute stub close tick at 19:59 ET when extended hours enabled
        if interval == "1h" and include_prepost:
            dt_et = ts_utc.tz_convert(ET)
            if dt_et.minute not in (0, 30):
                continue
        cc = float(c[i])
        oo = float(o[i]) if i < len(o) and o[i] is not None else cc
        hh = float(h[i]) if i < len(h) and h[i] is not None else cc
        ll = float(l[i]) if i < len(l) and l[i] is not None else cc
        vv = float(v[i]) if i < len(v) and v[i] is not None else 0.0
        # Yahoo returns volume=0 for all pre/post-market 1h bars (~57% of bars); use Kronos OHLC-only mode uniformly to avoid fake volume cliffs
        if interval == "1h" and include_prepost:
            vv = 0.0
            amt = 0.0
        else:
            amt = vv * (oo + hh + ll + cc) / 4.0
        rows.append({
            "ts": t_int,
            "timestamps": ts_utc,
            "open": oo,
            "high": hh,
            "low": ll,
            "close": cc,
            "volume": vv,
            "amount": amt,
        })
    df = pd.DataFrame(rows).drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    if not include_prepost and len(df) > 2 and df.iloc[-1]["volume"] == 0 and df.iloc[-1]["high"] == df.iloc[-1]["low"]:
        df = df.iloc[:-1].reset_index(drop=True)
    return df.drop(columns=["ts"]), "yahoo"


def run_mc(predictor, df_hist, pred_len, freq, asset_type, n_samples=16, T=1.0, top_p=0.95, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    df_in = df_hist[["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
    x_ts = pd.Series(pd.to_datetime(df_hist["timestamps"]).reset_index(drop=True))
    last_ts = x_ts.iloc[-1]

    if asset_type == "crypto":
        delta = {"15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1), "1d": pd.Timedelta(days=1)}[freq]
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

    opens = np.stack([p["open"].values for p in pred_dfs], axis=0)
    highs = np.stack([p["high"].values for p in pred_dfs], axis=0)
    lows = np.stack([p["low"].values for p in pred_dfs], axis=0)
    closes = np.stack([p["close"].values for p in pred_dfs], axis=0)
    last_close = float(df_in["close"].iloc[-1])

    # Ensemble mean OHLC candlesticks (enforcing valid OHLC envelope: low <= min(o,c) <= max(o,c) <= high)
    m_o = np.mean(opens, axis=0)
    m_h = np.mean(highs, axis=0)
    m_l = np.mean(lows, axis=0)
    m_c = np.mean(closes, axis=0)
    pred_ohlc = []
    for i in range(pred_len):
        oi = float(last_close if i == 0 else m_c[i - 1])
        ci = float(m_c[i])
        hi = max(float(m_h[i]), oi, ci)
        li = min(float(m_l[i]), oi, ci)
        pred_ohlc.append([round(oi, 2), round(hi, 2), round(li, 2), round(ci, 2)])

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
        "pred_ts": [int(pd.to_datetime(t).timestamp()) for t in y_ts],
        "pred_ohlc": pred_ohlc,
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
    if freq in ("15m", "1h"):
        return [pd.to_datetime(t).tz_convert(BJT).strftime("%m-%d %H:%M") for t in ts_series]
    tz = BJT if asset_type == "crypto" else ET
    return [pd.to_datetime(t).tz_convert(tz).strftime("%m-%d") for t in ts_series]


def build_bt_eval(rbt, act_closes):
    pred_arr = np.array(rbt["mean"])
    act_arr = np.array(act_closes)
    mae = float(np.mean(np.abs(pred_arr - act_arr)))
    mape = float(np.mean(np.abs(pred_arr - act_arr) / np.maximum(act_arr, 1e-8)) * 100)
    in_band = float(np.mean((act_arr >= np.array(rbt["p10"])) & (act_arr <= np.array(rbt["p90"]))) * 100)
    dir_match = bool((act_arr[-1] > rbt["base"]) == (pred_arr[-1] > rbt["base"]))
    return {
        "actual_end_close": act_closes[-1],
        "actual_end_pct": round(float((act_closes[-1] / rbt["base"] - 1.0) * 100), 2),
        "mae_usd": round(mae, 2),
        "mape_pct": round(mape, 2),
        "actual_within_p10_p90_pct": round(in_band, 1),
        "direction_match": dir_match,
    }


def slice_ts_ohlc(df_slice):
    ts = [int(pd.to_datetime(t).timestamp()) for t in df_slice["timestamps"]]
    ohlc = [
        [round(float(r.open), 2), round(float(r.high), 2), round(float(r.low), 2), round(float(r.close), 2)]
        for r in df_slice.itertuples(index=False)
    ]
    return ts, ohlc


def forecast_btc_15m(predictor, include_daily=False):
    df_15m, src = fetch_btc_klines("15m", limit=340)
    lb_15m, pred_len, bt_len = min(240, len(df_15m)), 24, 24

    r15 = run_mc(predictor, df_15m.iloc[-lb_15m:].reset_index(drop=True), pred_len, "15m", "crypto", n_samples=16)

    bt_lb = min(lb_15m, len(df_15m) - bt_len)
    hist_bt = df_15m.iloc[-(bt_lb + bt_len):-bt_len].reset_index(drop=True)
    act_bt = df_15m.iloc[-bt_len:].reset_index(drop=True)
    rbt = run_mc(predictor, hist_bt, bt_len, "15m", "crypto", n_samples=10)
    act_closes = [round(float(v), 2) for v in act_bt["close"].values]
    ev = build_bt_eval(rbt, act_closes)

    h_slice = df_15m.iloc[-48:]
    bt_slice = df_15m.iloc[-48:-bt_len]
    h_ts, h_ohlc = slice_ts_ohlc(h_slice)
    bt_h_ts, bt_h_ohlc = slice_ts_ohlc(bt_slice)
    act_ts, act_ohlc = slice_ts_ohlc(act_bt)
    bt_cutoff_ts = int(pd.to_datetime(hist_bt["timestamps"].iloc[-1]).timestamp())

    out = {
        "symbol": "BTC-USD",
        "name": "比特币",
        "asset_type": "crypto",
        "note": "",
        "data_source": src,
        "updated_at_ts": int(time.time()),
        "v1h": {
            "freq": "15m",
            "horizon_label": "未来6h",
            "lookback": r15["lookback"],
            "hist_ts": h_ts,
            "hist_ohlc": h_ohlc,
            "pred_ts": r15["pred_ts"],
            "pred_ohlc": r15["pred_ohlc"],
            "hist_x": fmt_ts(h_slice["timestamps"], "15m", "crypto"),
            "hist_y": [round(float(v), 2) for v in h_slice["close"].values],
            "pred_x": fmt_ts(r15["y_ts"], "15m", "crypto"),
            "mean": r15["mean"],
            "p10": r15["p10"],
            "p25": r15["p25"],
            "p50": r15["p50"],
            "p75": r15["p75"],
            "p90": r15["p90"],
            "paths": r15["paths"],
            "summary": r15["summary"],
            "base": r15["base"],
        },
        "vbt": {
            "freq": "15m",
            "horizon_label": "近6h回测",
            "bt_cutoff_ts": bt_cutoff_ts,
            "lookback": rbt["lookback"],
            "hist_ts": bt_h_ts,
            "hist_ohlc": bt_h_ohlc,
            "pred_ts": act_ts,
            "pred_ohlc": rbt["pred_ohlc"],
            "actual_ohlc": act_ohlc,
            "hist_x": fmt_ts(bt_slice["timestamps"], "15m", "crypto"),
            "hist_y": [round(float(v), 2) for v in bt_slice["close"].values],
            "pred_x": fmt_ts(act_bt["timestamps"], "15m", "crypto"),
            "mean": rbt["mean"],
            "p10": rbt["p10"],
            "p25": rbt["p25"],
            "p50": rbt["p50"],
            "p75": rbt["p75"],
            "p90": rbt["p90"],
            "actual": act_closes,
            "summary": rbt["summary"],
            "eval": ev,
            "base": rbt["base"],
        },
    }

    if include_daily:
        df_1d, _ = fetch_btc_klines("1d", limit=100)
        r1d = run_mc(predictor, df_1d.iloc[-60:].reset_index(drop=True), 14, "1d", "crypto", n_samples=16)
        d_slice = df_1d.iloc[-30:]
        d_ts, d_ohlc = slice_ts_ohlc(d_slice)
        out["v1d"] = {
            "freq": "1d",
            "horizon_label": "未来14天",
            "lookback": r1d["lookback"],
            "hist_ts": d_ts,
            "hist_ohlc": d_ohlc,
            "pred_ts": r1d["pred_ts"],
            "pred_ohlc": r1d["pred_ohlc"],
            "hist_x": fmt_ts(d_slice["timestamps"], "1d", "crypto"),
            "hist_y": [round(float(v), 2) for v in d_slice["close"].values],
            "pred_x": fmt_ts(r1d["y_ts"], "1d", "crypto"),
            "mean": r1d["mean"],
            "p10": r1d["p10"],
            "p25": r1d["p25"],
            "p50": r1d["p50"],
            "p75": r1d["p75"],
            "p90": r1d["p90"],
            "paths": r1d["paths"],
            "summary": r1d["summary"],
            "base": r1d["base"],
        }

    print(
        f"[BTC-USD 15m] base={r15['base']} -> 6h mean={r15['summary']['end_mean']} "
        f"({r15['summary']['end_mean_pct']}%, up={r15['summary']['upside_prob_pct']}%) | "
        f"BT MAPE={ev['mape_pct']}%, dir={ev['direction_match']} | t={r15['elapsed']+rbt['elapsed']:.1f}s"
    )
    return out


def forecast_btc_daily_only(predictor):
    df_1d, src = fetch_btc_klines("1d", limit=100)
    r1d = run_mc(predictor, df_1d.iloc[-60:].reset_index(drop=True), 14, "1d", "crypto", n_samples=16)
    d_slice = df_1d.iloc[-30:]
    d_ts, d_ohlc = slice_ts_ohlc(d_slice)
    print(f"[BTC-USD 1D] base={r1d['base']} -> 14d mean={r1d['summary']['end_mean']} ({r1d['summary']['end_mean_pct']}%)")
    return {
        "symbol": "BTC-USD",
        "name": "比特币",
        "asset_type": "crypto",
        "data_source": src,
        "v1d": {
            "freq": "1d",
            "horizon_label": "未来14天",
            "lookback": r1d["lookback"],
            "hist_ts": d_ts,
            "hist_ohlc": d_ohlc,
            "pred_ts": r1d["pred_ts"],
            "pred_ohlc": r1d["pred_ohlc"],
            "hist_x": fmt_ts(d_slice["timestamps"], "1d", "crypto"),
            "hist_y": [round(float(v), 2) for v in d_slice["close"].values],
            "pred_x": fmt_ts(r1d["y_ts"], "1d", "crypto"),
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
    }


def fetch_live_quotes_from_vps():
    """Fetch live pre/post/regular quotes from the dashboard's /api/quotes endpoint (derived from secret VPS_PUSH_URL)."""
    push_url = os.environ.get("VPS_PUSH_URL", "").strip()
    if not push_url:
        return {}
    for suffix in ("/api/kronos/forecasts", "/api/kronos/btc"):
        if push_url.endswith(suffix):
            q_url = push_url[:-len(suffix)] + "/api/quotes"
            break
    else:
        return {}
    try:
        r = requests.get(q_url, timeout=15)
        if r.status_code == 200:
            return r.json().get("data") or {}
    except Exception:
        # Never log URL/IP in public workflow logs
        pass
    return {}


def align_us_ext_slot(ts_sec):
    """Map a live Unix timestamp during US extended/regular hours to its 1H candle slot (UTC Timestamp), or None if overnight closed."""
    dt_et = datetime.fromtimestamp(int(ts_sec), tz=timezone.utc).astimezone(ET)
    if dt_et.weekday() >= 5 or is_us_holiday(dt_et.date()):
        return None
    hm = dt_et.hour * 60 + dt_et.minute
    # Pre-market: 04:00 - 09:29 ET -> 04:00..09:00
    if 240 <= hm < 570:
        slot = datetime(dt_et.year, dt_et.month, dt_et.day, dt_et.hour, 0, tzinfo=ET)
    # Regular: 09:30 - 15:59 ET -> 09:30, 10:30, ..., 15:30
    elif 570 <= hm < 960:
        h = dt_et.hour if dt_et.minute >= 30 else dt_et.hour - 1
        slot = datetime(dt_et.year, dt_et.month, dt_et.day, max(9, h), 30, tzinfo=ET)
    # Post-market: 16:00 - 19:59 ET -> 16:00..19:00
    elif 960 <= hm < 1200:
        slot = datetime(dt_et.year, dt_et.month, dt_et.day, dt_et.hour, 0, tzinfo=ET)
    else:
        return None
    return pd.Timestamp(slot.astimezone(timezone.utc))


def inject_live_ext_candle(df_1h, quote_obj):
    """When Yahoo's 1H chart API lags during pre/post-market, anchor the live extended-hours quote as the latest bar."""
    if not quote_obj or len(df_1h) == 0:
        return df_1h, False
    state = str(quote_obj.get("state") or "")
    ext = quote_obj.get("ext")
    live_px, live_ts = None, None
    if isinstance(ext, dict) and ext.get("price") is not None:
        live_px = float(ext["price"])
        live_ts = int(ext.get("ts") or time.time())
    elif state == "REGULAR" and quote_obj.get("price") is not None:
        live_px = float(quote_obj["price"])
        live_ts = int(quote_obj.get("ts") or time.time())
    if live_px is None or live_px <= 0:
        return df_1h, False

    slot_ts = align_us_ext_slot(live_ts)
    if slot_ts is None:
        return df_1h, False

    last_ts = pd.to_datetime(df_1h["timestamps"].iloc[-1])
    last_close = float(df_1h["close"].iloc[-1])
    df_out = df_1h.copy()

    if slot_ts > last_ts:
        new_row = pd.DataFrame([{
            "timestamps": slot_ts,
            "open": last_close,
            "high": max(last_close, live_px),
            "low": min(last_close, live_px),
            "close": live_px,
            "volume": 0.0,
            "amount": 0.0,
        }])
        df_out = pd.concat([df_out, new_row], ignore_index=True)
        return df_out, True
    elif slot_ts == last_ts:
        idx = df_out.index[-1]
        df_out.at[idx, "close"] = live_px
        df_out.at[idx, "high"] = max(float(df_out.at[idx, "high"]), live_px)
        df_out.at[idx, "low"] = min(float(df_out.at[idx, "low"]), live_px)
        return df_out, True
    return df_1h, False


def forecast_stock(predictor, cfg, live_quotes=None):
    sym, name = cfg["symbol"], cfg["name"]
    # 1H includes pre-market & after-hours (OHLC-only to avoid Yahoo's 0-volume cliff on extended bars); 1D uses full regular OHLCV
    df_1h, src_1h = fetch_yahoo_klines(sym, "1h", include_prepost=True)
    df_1h, injected = inject_live_ext_candle(df_1h, (live_quotes or {}).get(sym))
    df_1d, _ = fetch_yahoo_klines(sym, "1d", include_prepost=False)

    lb_1h = min(260, len(df_1h))
    pred_1h, bt_len = 34, 17  # 17 bars/day (04:00-19:00 ET): 34=next 2 full trading days, 17=past 1 full trading day
    lb_1d, pred_1d = min(60, len(df_1d)), 10
    hist_show_1h = min(51, len(df_1h))  # ~3 full extended days shown on chart
    hist_show_1d = min(30, len(df_1d))
    note = f"次新股(仅{len(df_1d)}日线)" if len(df_1d) < 40 else ""

    r1h = run_mc(predictor, df_1h.iloc[-lb_1h:].reset_index(drop=True), pred_1h, "1h", "stock", n_samples=14)
    r1d = run_mc(predictor, df_1d.iloc[-lb_1d:].reset_index(drop=True), pred_1d, "1d", "stock", n_samples=14)

    bt_lb = min(lb_1h, len(df_1h) - bt_len)
    hist_bt = df_1h.iloc[-(bt_lb + bt_len):-bt_len].reset_index(drop=True)
    act_bt = df_1h.iloc[-bt_len:].reset_index(drop=True)
    rbt = run_mc(predictor, hist_bt, bt_len, "1h", "stock", n_samples=10)
    act_closes = [round(float(v), 2) for v in act_bt["close"].values]
    ev = build_bt_eval(rbt, act_closes)

    h1_slice = df_1h.iloc[-hist_show_1h:]
    d1_slice = df_1d.iloc[-hist_show_1d:]
    bt_slice = df_1h.iloc[-hist_show_1h:-bt_len] if len(df_1h) > hist_show_1h else df_1h.iloc[:-bt_len]
    h1_ts, h1_ohlc = slice_ts_ohlc(h1_slice)
    d1_ts, d1_ohlc = slice_ts_ohlc(d1_slice)
    bt_h_ts, bt_h_ohlc = slice_ts_ohlc(bt_slice)
    act_ts, act_ohlc = slice_ts_ohlc(act_bt)
    bt_cutoff_ts = int(pd.to_datetime(hist_bt["timestamps"].iloc[-1]).timestamp())

    print(
        f"[{sym} ext{'+live' if injected else ''}] 1H->2d(34h): {r1h['summary']['end_mean']} ({r1h['summary']['end_mean_pct']}%, up={r1h['summary']['upside_prob_pct']}%) | "
        f"1D->10d: {r1d['summary']['end_mean']} ({r1d['summary']['end_mean_pct']}%) | "
        f"BT MAPE={ev['mape_pct']}%, in80={ev['actual_within_p10_p90_pct']}%, dir={ev['direction_match']}"
    )

    return {
        "symbol": sym,
        "name": name,
        "asset_type": "stock",
        "note": note,
        "data_source": src_1h + "_ext",
        "updated_at_ts": int(time.time()),
        "v1h": {
            "freq": "1h",
            "horizon_label": "未来2日(含盘前后)",
            "lookback": r1h["lookback"],
            "hist_ts": h1_ts,
            "hist_ohlc": h1_ohlc,
            "pred_ts": r1h["pred_ts"],
            "pred_ohlc": r1h["pred_ohlc"],
            "hist_x": fmt_ts(h1_slice["timestamps"], "1h", "stock"),
            "hist_y": [round(float(v), 2) for v in h1_slice["close"].values],
            "pred_x": fmt_ts(r1h["y_ts"], "1h", "stock"),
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
            "freq": "1d",
            "horizon_label": "未来10交易日",
            "lookback": r1d["lookback"],
            "hist_ts": d1_ts,
            "hist_ohlc": d1_ohlc,
            "pred_ts": r1d["pred_ts"],
            "pred_ohlc": r1d["pred_ohlc"],
            "hist_x": fmt_ts(d1_slice["timestamps"], "1d", "stock"),
            "hist_y": [round(float(v), 2) for v in d1_slice["close"].values],
            "pred_x": fmt_ts(r1d["y_ts"], "1d", "stock"),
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
            "freq": "1h",
            "horizon_label": "近1日(含盘前后)回测",
            "bt_cutoff_ts": bt_cutoff_ts,
            "lookback": rbt["lookback"],
            "hist_ts": bt_h_ts,
            "hist_ohlc": bt_h_ohlc,
            "pred_ts": act_ts,
            "pred_ohlc": rbt["pred_ohlc"],
            "actual_ohlc": act_ohlc,
            "hist_x": fmt_ts(bt_slice["timestamps"], "1h", "stock"),
            "hist_y": [round(float(v), 2) for v in bt_slice["close"].values],
            "pred_x": fmt_ts(act_bt["timestamps"], "1h", "stock"),
            "mean": rbt["mean"],
            "p10": rbt["p10"],
            "p25": rbt["p25"],
            "p50": rbt["p50"],
            "p75": rbt["p75"],
            "p90": rbt["p90"],
            "actual": act_closes,
            "summary": rbt["summary"],
            "eval": ev,
            "base": rbt["base"],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["btc_fast", "stocks", "all"], default="all")
    args = parser.parse_args()

    print(f"Starting Kronos-small run (mode={args.mode})...")
    t0 = time.time()
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    tokenizer.eval()
    model.eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    items = {}
    errors = {}
    live_quotes = fetch_live_quotes_from_vps() if args.mode in ("stocks", "all") else {}
    if live_quotes:
        print(f"Fetched live extended-hours quotes ({len(live_quotes)} symbols)")

    if args.mode == "btc_fast":
        try:
            items["BTC-USD"] = forecast_btc_15m(predictor, include_daily=False)
        except Exception as e:
            errors["BTC-USD"] = type(e).__name__
            print(f"[BTC-USD] FAILED: {type(e).__name__}")
    elif args.mode == "stocks":
        for cfg in STOCK_TARGETS:
            try:
                items[cfg["symbol"]] = forecast_stock(predictor, cfg, live_quotes=live_quotes)
            except Exception as e:
                errors[cfg["symbol"]] = type(e).__name__
                print(f"[{cfg['symbol']}] FAILED: {type(e).__name__}")
        # Also keep BTC 1D daily forecast fresh during hourly stock runs
        try:
            items["BTC-USD"] = forecast_btc_daily_only(predictor)
        except Exception as e:
            errors["BTC-USD-1D"] = type(e).__name__
    else:  # all
        try:
            items["BTC-USD"] = forecast_btc_15m(predictor, include_daily=True)
        except Exception as e:
            errors["BTC-USD"] = type(e).__name__
            print(f"[BTC-USD] FAILED: {type(e).__name__}")
        for cfg in STOCK_TARGETS:
            try:
                items[cfg["symbol"]] = forecast_stock(predictor, cfg, live_quotes=live_quotes)
            except Exception as e:
                errors[cfg["symbol"]] = type(e).__name__
                print(f"[{cfg['symbol']}] FAILED: {type(e).__name__}")

    if not items:
        raise RuntimeError(f"All targets failed: {errors}")

    payload = {
        "updated_at_ts": int(time.time()),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "NeoQuasar/Kronos-small",
        "source": f"github-actions ({args.mode})",
        "symbols": list(items.keys()),
        "errors": errors,
        "items": items,
    }

    push_url = os.environ.get("VPS_PUSH_URL", "").strip()
    push_token = os.environ.get("KRONOS_PUSH_TOKEN", "").strip()
    if not push_url or not push_token:
        raise RuntimeError("Missing push endpoint or token secret")

    if push_url.endswith("/api/kronos/btc"):
        push_url = push_url[:-len("/api/kronos/btc")] + "/api/kronos/forecasts"

    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    for attempt in range(1, 4):
        try:
            resp = requests.post(
                push_url,
                headers={"Authorization": f"Bearer {push_token}", "Content-Type": "application/json"},
                data=raw,
                timeout=30,
            )
            if resp.status_code == 200:
                print(f"Push succeeded (attempt {attempt}, {len(raw)} bytes, symbols={list(items.keys())})")
                return
            print(f"Push attempt {attempt} returned HTTP {resp.status_code}")
        except Exception as e:
            # Never log raw URL or IP in public workflow logs
            print(f"Push attempt {attempt} failed: {type(e).__name__}")
        time.sleep(5)
    raise RuntimeError("Failed to push forecasts after 3 attempts")


if __name__ == "__main__":
    main()
