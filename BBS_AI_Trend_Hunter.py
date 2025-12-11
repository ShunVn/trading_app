#!/usr/bin/env python3
"""
BBS_TREND_HUNTER_v1.2 — Stable Release
- Trend filtering across top N futures pairs
- PRE-TREND detection
- TREND ENTRY confirmation
- TP/SL estimation using ATR
- Score ranking
- Table colors (Entry magenta, TP green, SL red)
- Persistence filter to avoid fake signals
- NO sklearn, NO LightGBM, ultra-light
"""

from __future__ import annotations
import time, math, requests, datetime
import numpy as np
import pandas as pd
from typing import Dict, Any
from rich.console import Console
from rich.table import Table
from rich import box

console = Console()

# ==============================
# CONFIG
# ==============================
BASE = "https://fapi.binance.com"
TIMEZONE = datetime.timezone(datetime.timedelta(hours=7))

TOP_N = 60
INTERVAL = "1h"
LOOKBACK = 72
SCAN_INTERVAL = 300
RATE_SLEEP = 0.06

MIN_VOLUME = 200_000
MAX_SIGNALS = 6

EMA_FAST = 8
EMA_SLOW = 34
ADX_PERIOD = 14
ATR_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

ADX_MIN = 15
EMA_SEP_MIN = 0.002
VOLUME_SPIKE_MULT = 1.4
SIGNAL_PERSIST = 2

TP_ATR_MULT = 2.0
SL_ATR_MULT = 1.0

PRICE_DECIMALS = 4
FIXED_USD = 100.0

W_ADX = 0.35
W_MACD = 0.30
W_EMA_SEP = 0.20
W_VOL = 0.15

# ==============================
# HELPERS
# ==============================
def fmt_price(x):
    try:
        return f"{float(x):.{PRICE_DECIMALS}f}"
    except:
        return "0.0000"

def fmt_vol(v):
    v = float(v)
    if v >= 1e9: return f"{v/1e9:.1f}B"
    if v >= 1e6: return f"{v/1e6:.1f}M"
    if v >= 1e3: return f"{v/1e3:.1f}K"
    return str(int(v))

def base_symbol(sym):
    return sym.replace("USDT", "")

def http_get(url, params=None, timeout=10):
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()

# ==============================
# API
# ==============================
def get_top_symbols(limit=TOP_N):
    tickers = http_get(f"{BASE}/fapi/v1/ticker/24hr")
    usdt = [t for t in tickers if t["symbol"].endswith("USDT")]
    usdt_sorted = sorted(usdt, key=lambda x: float(x.get("quoteVolume") or 0), reverse=True)
    return usdt_sorted[:limit]

def get_klines(symbol, interval=INTERVAL, limit=LOOKBACK+6):
    return http_get(f"{BASE}/fapi/v1/klines",
                    params={"symbol": symbol, "interval": interval, "limit": limit})

def get_mark(symbol):
    j = http_get(f"{BASE}/fapi/v1/premiumIndex", params={"symbol": symbol})
    return float(j.get("markPrice", 0.0))

# ==============================
# INDICATORS
# ==============================
def klines_to_df(kl):
    df = pd.DataFrame(kl, columns=[
        "open_time","open","high","low","close","volume",
        "close_time","qav","num_trades","tb_base","tb_quote","ignore"
    ])
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    df["t"] = pd.to_datetime(df["open_time"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(TIMEZONE)
    df = df.set_index("t")
    return df

def ema(series, p):
    return series.ewm(span=p, adjust=False).mean()

def macd(series):
    e_fast = ema(series, MACD_FAST)
    e_slow = ema(series, MACD_SLOW)
    mac = e_fast - e_slow
    sig = ema(mac, MACD_SIGNAL)
    hist = mac - sig
    return mac, sig, hist

def atr(df):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(ATR_PERIOD).mean()

def adx(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = ((up > down) & (up > 0)) * up
    minus_dm = ((down > up) & (down > 0)) * down
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr_ = tr.rolling(ADX_PERIOD).mean()
    plus_di = 100 * plus_dm.rolling(ADX_PERIOD).sum() / (atr_ + 1e-9)
    minus_di = 100 * minus_dm.rolling(ADX_PERIOD).sum() / (atr_ + 1e-9)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    return dx.rolling(ADX_PERIOD).mean().fillna(0)

# ==============================
# FEATURE EXTRACTION
# ==============================
def compute_features(df, vol24):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]

    e_fast = ema(close, EMA_FAST).iloc[-1]
    e_slow = ema(close, EMA_SLOW).iloc[-1]

    ema_sep = (e_fast - e_slow) / (abs(e_slow) + 1e-9)

    mac, sig, hist = macd(close)
    macd_hist = hist.iloc[-1]
    macd_hist_prev = hist.iloc[-2]

    adx_series = adx(df)
    adx_now = adx_series.iloc[-1]
    adx_prev = adx_series.iloc[-3]

    atr_v = atr(df).iloc[-1]

    avg_vol = vol[-20:].mean()
    vol_now = vol.iloc[-1]
    vol_spike = vol_now >= avg_vol * VOLUME_SPIKE_MULT

    return {
        "last": close.iloc[-1],
        "high": high.iloc[-1],
        "low": low.iloc[-1],
        "ema_fast": e_fast,
        "ema_slow": e_slow,
        "ema_sep": ema_sep,
        "macd_hist": macd_hist,
        "macd_hist_prev": macd_hist_prev,
        "adx": adx_now,
        "adx_prev": adx_prev,
        "atr": atr_v,
        "vol_now": vol_now,
        "avg_vol": avg_vol,
        "vol_spike": vol_spike,
    }

# ==============================
# SCORING
# ==============================
def score_trendness(f, vol24):
    adx_s = min(1.0, f["adx"] / 30.0)
    macd_s = (math.tanh(3 * f["macd_hist"]) + 1) / 2
    ema_s = (math.tanh(6 * f["ema_sep"]) + 1) / 2
    vol_s = min(1.0, math.log10(max(vol24, 1)) / 9)
    return W_ADX*adx_s + W_MACD*macd_s + W_EMA_SEP*ema_s + W_VOL*vol_s

# ==============================
# SIGNAL DETECTION
# ==============================
def detect_signals(info, f, mark, vol24):
    ema_sep = f["ema_sep"]
    macd_hist = f["macd_hist"]
    macd_hist_prev = f["macd_hist_prev"]
    adx_now = f["adx"]
    adx_prev = f["adx_prev"]
    vol_spike = f["vol_spike"]
    atr_v = f["atr"]

    ret = {"pre": None, "entry": None, "score": 0.0}

    score = score_trendness(f, vol24)
    ret["score"] = score

    # PRE-TREND: weaker conditions, just preparing
    bullish_pre = ema_sep > 0 and adx_now > adx_prev and macd_hist > macd_hist_prev
    bearish_pre = ema_sep < 0 and adx_now > adx_prev and macd_hist < macd_hist_prev

    # ENTRY: stricter confirmation - all conditions must be true + volume spike
    bullish_entry = (
        ema_sep > EMA_SEP_MIN
        and macd_hist > 0.001
        and adx_now >= ADX_MIN
        and vol_spike
        and atr_v > 0
    )
    bearish_entry = (
        ema_sep < -EMA_SEP_MIN
        and macd_hist < -0.001
        and adx_now >= ADX_MIN
        and vol_spike
        and atr_v > 0
    )

    if bullish_pre:
        ret["pre"] = {"side": "LONG"}
    elif bearish_pre:
        ret["pre"] = {"side": "SHORT"}

    if bullish_entry:
        ret["entry"] = {"side": "LONG"}
    elif bearish_entry:
        ret["entry"] = {"side": "SHORT"}

    return ret

# ==============================
# PERSIST
# ==============================
PERSIST = {}
PERSIST_MAX_AGE = 3600  # Reset signal count after 1 hour

def persist_update(sym, key):
    now = time.time()
    rec = PERSIST.get(sym, {"pre_count":0, "entry_count":0, "timestamp": now})
    
    # Reset if signal is stale
    if now - rec.get("timestamp", now) > PERSIST_MAX_AGE:
        rec = {"pre_count":0, "entry_count":0, "timestamp": now}
    
    if key == "pre":
        rec["pre_count"] += 1
    if key == "entry":
        rec["entry_count"] += 1
    
    rec["timestamp"] = now
    PERSIST[sym] = rec

# ==============================
# TABLES
# ==============================
def summary_table(rows):
    t = Table(title="[bold]TREND HUNTER — Summary[/bold]", box=box.ROUNDED)
    t.add_column("#", justify="right")
    t.add_column("Symbol", style="bold blue")
    t.add_column("Score")
    t.add_column("Last")
    t.add_column("EMAΔ")
    t.add_column("ADX")
    t.add_column("MACD")
    t.add_column("Vol")
    for i, r in enumerate(rows, start=1):
        f = r["features"]
        t.add_row(
            str(i),
            base_symbol(r["symbol"]),
            f"{r['score']:.2f}",
            fmt_price(f["last"]),
            f"{f['ema_sep']*100:.2f}%",
            f"{f['adx']:.2f}",
            f"{f['macd_hist']:.4f}",
            fmt_vol(r["vol24"])
        )
    return t

def pre_table(pre):
    t = Table(title="[bold yellow]PRE-TREND (Prepare)[/bold yellow]", box=box.ROUNDED)
    t.add_column("#")
    t.add_column("Symbol", style="bold blue")
    t.add_column("Side")
    t.add_column("Score")
    t.add_column("EMAΔ")
    t.add_column("ADX")
    t.add_column("MACD")
    t.add_column("TP", justify="right")
    t.add_column("SL", justify="right")
    t.add_column("Persist")

    for i, r in enumerate(pre, start=1):
        det = r["detection"]["pre"]
        if det is None:
            continue

        f = r["features"]
        side = det["side"]
        color = "green" if side == "LONG" else "red"

        entry = f["last"]
        tp = entry + TP_ATR_MULT * f["atr"] if side == "LONG" else entry - TP_ATR_MULT * f["atr"]
        sl = entry - SL_ATR_MULT * f["atr"] if side == "LONG" else entry + SL_ATR_MULT * f["atr"]

        persistence = PERSIST.get(r["symbol"], {}).get("pre_count", 0)

        t.add_row(
            str(i),
            base_symbol(r["symbol"]),
            f"[{color}]{side}[/{color}]",
            f"{r['score']:.2f}",
            f"{f['ema_sep']*100:.2f}%",
            f"{f['adx']:.2f}",
            f"{f['macd_hist']:.4f}",
            f"[green]{fmt_price(tp)}[/green]",
            f"[red]{fmt_price(sl)}[/red]",
            str(persistence)
        )
    return t

def entry_table(entries):
    t = Table(title="[bold green]TREND ENTRIES (Confirmed)[/bold green]", box=box.ROUNDED)
    t.add_column("#")
    t.add_column("Symbol", style="bold blue")
    t.add_column("Side")
    t.add_column("Score")
    t.add_column("Entry")
    t.add_column("TP")
    t.add_column("SL")
    t.add_column("PNL($)")
    t.add_column("Persist")

    for i, r in enumerate(entries, start=1):
        det = r["detection"]["entry"]
        if det is None:
            continue

        f = r["features"]
        side = det["side"]
        color = "green" if side == "LONG" else "red"

        entry_price = f["last"]

        tp = entry_price + TP_ATR_MULT * f["atr"] if side == "LONG" else entry_price - TP_ATR_MULT * f["atr"]
        sl = entry_price - SL_ATR_MULT * f["atr"] if side == "LONG" else entry_price + SL_ATR_MULT * f["atr"]

        pnl = (tp - entry_price) / entry_price * FIXED_USD if side == "LONG" else (entry_price - tp) / entry_price * FIXED_USD

        persistence = PERSIST.get(r["symbol"], {}).get("entry_count", 0)

        t.add_row(
            str(i),
            base_symbol(r["symbol"]),
            f"[{color}]{side}[/{color}]",
            f"{r['score']:.2f}",
            f"[magenta]{fmt_price(entry_price)}[/magenta]",
            f"[green]{fmt_price(tp)}[/green]",
            f"[red]{fmt_price(sl)}[/red]",
            f"{pnl:.2f}",
            str(persistence)
        )

    return t

# ==============================
# MAIN ANALYSIS
# ==============================
def analyze_symbol(info):
    symbol = info["symbol"]
    vol24 = float(info["quoteVolume"])
    if vol24 < MIN_VOLUME:
        return None

    try:
        kl = get_klines(symbol)
        time.sleep(RATE_SLEEP)
        # Use all candles including current for accurate indicators
        df = klines_to_df(kl)
        features = compute_features(df, vol24)
        mark = get_mark(symbol)
    except Exception as e:
        return None

    det = detect_signals(info, features, mark, vol24)
    score = score_trendness(features, vol24)

    return {
        "symbol": symbol,
        "features": features,
        "detection": det,
        "score": score,
        "vol24": vol24,
        "info": info,
    }

# ==============================
# MAIN LOOP
# ==============================
def main_loop():
    console.print("[bold cyan]BBS TREND HUNTER v1.2 — Running...[/bold cyan]\n")

    while True:
        start = time.time()

        symbols = get_top_symbols(TOP_N)
        results = []
        for s in symbols:
            r = analyze_symbol(s)
            if r:
                results.append(r)

        results_sorted = sorted(results, key=lambda x: x["score"], reverse=True)
        summary = results_sorted[:30]

        pre = [r for r in results_sorted if r["detection"]["pre"]]
        entry_candidates = [r for r in results_sorted if r["detection"]["entry"]]

        # persistence for PRE
        for r in pre:
            persist_update(r["symbol"], "pre")

        # persistence for ENTRY
        confirmed = []
        for r in entry_candidates:
            persist_update(r["symbol"], "entry")
            if PERSIST[r["symbol"]]["entry_count"] >= SIGNAL_PERSIST:
                confirmed.append(r)

        # OUTPUT
        console.print(summary_table(summary))
        if pre:
            console.print(pre_table(pre[:12]))
        if confirmed:
            console.print(entry_table(confirmed[:MAX_SIGNALS]))
        else:
            console.print("[yellow]No confirmed trend entries[/yellow]")

        elapsed = time.time() - start
        wait = max(10, SCAN_INTERVAL - int(elapsed))

        console.print(f"[dim]Next scan in {wait}s — scanned {len(results)} pairs[/dim]\n")
        time.sleep(wait)

if __name__ == "__main__":
    main_loop()
