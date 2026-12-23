import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import torch

KRONOS_DIR = os.environ.get("KRONOS_DIR", os.path.join(os.path.dirname(__file__), "Kronos"))
sys.path.insert(0, KRONOS_DIR)

from model import Kronos, KronosTokenizer, KronosPredictor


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
    bar_map = {"1h": "1H", "1d": "1Dutc"}
    bar = bar_map[interval]
    url = "https://www.okx.com/api/v5/market/candles"
    rows = []
    after = None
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
            # [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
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
    df = df[df["is_closed"]].tail(limit).reset_index(drop=True)
    return df.drop(columns=["ts_ms"])


def fetch_klines(interval="1h", limit=500):
    errs = []
    for name, fn in [("binance_vision", fetch_binance_vision), ("okx", fetch_okx)]:
        try:
            df = fn(interval=interval, limit=limit)
            if len(df) >= 60:
                print(f"Fetched {len(df)} closed {interval} bars from {name}")
                return df, name
        except Exception as e:
            errs.append(f"{name}: {e}")
    raise RuntimeError(f"All kline sources failed for {interval}: {errs}")


def run_mc(predictor, df_hist, pred_len, freq, n_samples=24, T=1.0, top_p=0.95, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    df_in = df_hist[["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
    x_ts = pd.Series(pd.to_datetime(df_hist["timestamps"]).reset_index(drop=True))
    last_ts = x_ts.iloc[-1]
    delta = pd.Timedelta(hours=1) if freq == "1h" else pd.Timedelta(days=1)
    y_ts = pd.Series([last_ts + delta * (i + 1) for i in range(pred_len)])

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

    hist_closes = df_in["close"].values[-(pred_len + 1):]
    hist_vol = float(np.std(np.diff(np.log(np.maximum(hist_closes, 1e-8)))))
    path_vols = np.array([
        float(np.std(np.diff(np.log(np.concatenate([[last_close], np.maximum(closes[s], 1e-8)])))))
        for s in range(n_samples)
    ])
    final_closes = closes[:, -1]

    def q(p):
        return [round(float(v), 2) for v in np.percentile(closes, p, axis=0)]

    return {
        "y_ts": y_ts,
        "base": round(last_close, 2),
        "elapsed": elapsed,
        "mean": [round(float(v), 2) for v in np.mean(closes, axis=0)],
        "p10": q(10),
        "p25": q(25),
        "p50": q(50),
        "p75": q(75),
        "p90": q(90),
        "paths": [[round(float(x), 2) for x in row] for row in closes[:12]],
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


def fmt_bjt(ts_series, freq):
    fmt = "%m-%d %H:00" if freq == "1h" else "%m-%d"
    return [pd.to_datetime(t).tz_convert("Asia/Shanghai").strftime(fmt) for t in ts_series]


def main():
    df_1h, src_1h = fetch_klines("1h", limit=500)
    df_1d, src_1d = fetch_klines("1d", limit=120)

    print("Loading NeoQuasar/Kronos-small & Kronos-Tokenizer-base...")
    t0 = time.time()
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    tokenizer.eval()
    model.eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    # 1) 1H -> Next 24h (lookback=360h)
    r1h = run_mc(predictor, df_1h.iloc[-360:].reset_index(drop=True), pred_len=24, freq="1h", n_samples=24)
    print("1H->24h:", r1h["summary"], f"({r1h['elapsed']}s)")

    # 2) 1D -> Next 14d (lookback=60d to avoid multi-month regime z-score distortion)
    r1d = run_mc(predictor, df_1d.iloc[-60:].reset_index(drop=True), pred_len=14, freq="1d", n_samples=24)
    print("1D->14d:", r1d["summary"], f"({r1d['elapsed']}s)")

    # 3) Retrospective past-24h out-of-sample check
    hist_bt = df_1h.iloc[-(360 + 24):-24].reset_index(drop=True)
    act_bt = df_1h.iloc[-24:].reset_index(drop=True)
    rbt = run_mc(predictor, hist_bt, pred_len=24, freq="1h", n_samples=16)
    act_closes = [round(float(v), 2) for v in act_bt["close"].values]
    pred_arr = np.array(rbt["mean"])
    act_arr = np.array(act_closes)
    mae = float(np.mean(np.abs(pred_arr - act_arr)))
    mape = float(np.mean(np.abs(pred_arr - act_arr) / act_arr) * 100)
    in_band = float(np.mean((act_arr >= np.array(rbt["p10"])) & (act_arr <= np.array(rbt["p90"]))) * 100)
    dir_match = bool((act_arr[-1] > rbt["base"]) == (pred_arr[-1] > rbt["base"]))
    print(f"Backtest 24h: MAE=${mae:.2f} ({mape:.2f}%), in_band={in_band:.1f}%, dir_match={dir_match}")

    h1_slice = df_1h.iloc[-48:]
    d1_slice = df_1d.iloc[-30:]
    bt_slice = df_1h.iloc[-48:-24]

    payload = {
        "updated_at_ts": int(time.time()),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "NeoQuasar/Kronos-small",
        "source": f"github-actions ({src_1h}/{src_1d})",
        "v1h": {
            "hist_x": fmt_bjt(h1_slice["timestamps"], "1h"),
            "hist_y": [round(float(v), 2) for v in h1_slice["close"].values],
            "pred_x": fmt_bjt(r1h["y_ts"], "1h"),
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
            "hist_x": fmt_bjt(d1_slice["timestamps"], "1d"),
            "hist_y": [round(float(v), 2) for v in d1_slice["close"].values],
            "pred_x": fmt_bjt(r1d["y_ts"], "1d"),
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
            "hist_x": fmt_bjt(bt_slice["timestamps"], "1h"),
            "hist_y": [round(float(v), 2) for v in bt_slice["close"].values],
            "pred_x": fmt_bjt(rbt["y_ts"], "1h"),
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

    with open("kronos_btc_latest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    push_url = os.environ.get("VPS_PUSH_URL", "").strip()
    push_token = os.environ.get("KRONOS_PUSH_TOKEN", "").strip()
    if not push_url or not push_token:
        raise RuntimeError("Missing VPS_PUSH_URL or KRONOS_PUSH_TOKEN secret")

    last_err = None
    for attempt in range(1, 4):
        try:
            resp = requests.post(
                push_url,
                headers={
                    "Authorization": f"Bearer {push_token}",
                    "Content-Type": "application/json",
                },
                data=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                timeout=30,
            )
            resp.raise_for_status()
            print(f"Push succeeded (attempt {attempt}): {resp.text}")
            return
        except Exception as e:
            last_err = e
            print(f"Push attempt {attempt} failed: {e}")
            time.sleep(5)
    raise RuntimeError(f"Failed to push forecast to VPS: {last_err}")


if __name__ == "__main__":
    main()
