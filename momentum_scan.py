import os
import io
import json
import time
import zipfile
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

DATA_CACHE = "data_cache"
INDEX_CACHE = "index_cache"
OUTPUT_DIR = "docs"
os.makedirs(DATA_CACHE, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

SCREENER_URL = "https://www.screener.in/screens/4121261/nse-high-roe-roce-20/"

# ---------------------------------------------------------
# 1. SCREENER.IN SAVED SCREEN LOADER (SCREEN ID: 4121261)
# ---------------------------------------------------------
def fetch_high_roe_roce_symbols():
    cache_file = os.path.join(DATA_CACHE, "screener_roe_roce_20.json")
    if os.path.exists(cache_file):
        age_days = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(cache_file))).days
        if age_days < 3:
            with open(cache_file, "r") as f:
                data = json.load(f)
                if len(data) >= 20:
                    return set(data)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.screener.in/"
    }
    symbols = set()

    for page in range(1, 25):
        url = f"{SCREENER_URL}?page={page}"
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code != 200:
                print(f"Screener page {page} status: {r.status_code}")
                break
            soup = BeautifulSoup(r.text, "lxml")
            links = soup.select("table.data-table a[href^='/company/']")
            if not links:
                break
            page_syms = 0
            for a in links:
                href = a.get("href", "")
                parts = [p for p in href.split("/") if p]
                if len(parts) >= 2 and parts[0] == "company":
                    sym = parts[1].upper()
                    if not sym.isdigit():  # Keep NSE symbols only
                        symbols.add(sym)
                        page_syms += 1
            if page_syms == 0:
                break
            time.sleep(0.5)
        except Exception as e:
            print(f"Screener fetch error on page {page}: {e}")
            break

    if len(symbols) >= 20:
        with open(cache_file, "w") as f:
            json.dump(sorted(symbols), f, indent=2)
    return symbols

# ---------------------------------------------------------
# 2. OFFICIAL NSE EQUITY BHAVCOPY LOADER (1-YEAR HISTORY)
# ---------------------------------------------------------
def fetch_nse_eq_bhavcopy(dt):
    date_str = dt.strftime("%Y%m%d")
    cache_path = os.path.join(DATA_CACHE, f"bhav_{date_str}.csv")
    if os.path.exists(cache_path):
        try:
            return pd.read_csv(cache_path)
        except Exception:
            pass

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://www.nseindia.com/"
    }
    udiff_url = f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{date_str}_F_0000.csv.zip"
    try:
        time.sleep(0.1)
        r = requests.get(udiff_url, headers=headers, timeout=12)
        if r.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                csv_name = zf.namelist()[0]
                df = pd.read_csv(zf.open(csv_name))
                df = df[df["SctySrs"].astype(str).str.strip() == "EQ"].copy()
                clean = pd.DataFrame({
                    "SYMBOL": df["TckrSymb"].astype(str).str.strip(),
                    "DATE": dt.strftime("%Y-%m-%d"),
                    "OPEN": pd.to_numeric(df["OpnPric"], errors="coerce"),
                    "HIGH": pd.to_numeric(df["HghPric"], errors="coerce"),
                    "LOW": pd.to_numeric(df["LwPric"], errors="coerce"),
                    "CLOSE": pd.to_numeric(df["ClsPric"], errors="coerce"),
                    "VOLUME": pd.to_numeric(df["TtlTradgVol"], errors="coerce"),
                }).dropna()
                clean.to_csv(cache_path, index=False)
                return clean
    except Exception:
        pass
    return None

def load_1y_equity_history():
    existing_dfs = []
    cached_dates = set()
    for fname in sorted(os.listdir(DATA_CACHE)):
        if fname.endswith(".csv"):
            fpath = os.path.join(DATA_CACHE, fname)
            try:
                df = pd.read_csv(fpath)
                cols = {c.upper(): c for c in df.columns}
                if "SYMBOL" in cols and ("CLOSE" in cols or "CLOSE_PRICE" in cols or "CLSPRIC" in cols):
                    c_close = cols.get("CLOSE") or cols.get("CLOSE_PRICE") or cols.get("CLSPRIC")
                    c_high = cols.get("HIGH") or cols.get("HIGH_PRICE") or cols.get("HGHPRIC") or c_close
                    c_low = cols.get("LOW") or cols.get("LOW_PRICE") or cols.get("LWPRIC") or c_close
                    c_vol = cols.get("VOLUME") or cols.get("TTL_TRD_QNTY") or cols.get("TTLTRADGVOL")
                    c_date = cols.get("DATE") or cols.get("DATE1") or cols.get("TRADDT")
                    if c_vol and c_date:
                        norm = pd.DataFrame({
                            "SYMBOL": df[cols["SYMBOL"]].astype(str).str.strip(),
                            "DATE": pd.to_datetime(df[c_date]).dt.strftime("%Y-%m-%d"),
                            "HIGH": pd.to_numeric(df[c_high], errors="coerce"),
                            "LOW": pd.to_numeric(df[c_low], errors="coerce"),
                            "CLOSE": pd.to_numeric(df[c_close], errors="coerce"),
                            "VOLUME": pd.to_numeric(df[c_vol], errors="coerce"),
                        }).dropna()
                        if not norm.empty:
                            existing_dfs.append(norm)
                            cached_dates.update(norm["DATE"].unique())
            except Exception:
                continue

    today = datetime.now()
    target_dates = [
        today - timedelta(days=i)
        for i in range(375)
        if (today - timedelta(days=i)).weekday() < 5
        and (today - timedelta(days=i)).strftime("%Y-%m-%d") not in cached_dates
    ]

    if target_dates:
        with ThreadPoolExecutor(max_workers=4) as ex:
            fetched = [d for d in ex.map(fetch_nse_eq_bhavcopy, target_dates) if d is not None and not d.empty]
            existing_dfs.extend(fetched)

    if not existing_dfs:
        raise RuntimeError("No NSE equity Bhavcopy data available for momentum scan.")

    full = pd.concat(existing_dfs, ignore_index=True).drop_duplicates(["SYMBOL", "DATE"])
    return full.sort_values(["SYMBOL", "DATE"])

# ---------------------------------------------------------
# 3. TECHNICAL INDICATORS & 0-8 MOMENTUM SCORING
# ---------------------------------------------------------
def compute_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_adx(high, low, close, period=14):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di = 100 * (pd.Series(plus_dm, index=close.index).ewm(alpha=1/period, adjust=False).mean() / atr)
    minus_di = 100 * (pd.Series(minus_dm, index=close.index).ewm(alpha=1/period, adjust=False).mean() / atr)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    return dx.ewm(alpha=1/period, adjust=False).mean()

def compute_cmf(high, low, close, volume, period=20):
    hl_range = (high - low).replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / hl_range
    mfv = mfm.fillna(0) * volume
    return mfv.rolling(period).sum() / volume.rolling(period).sum().replace(0, np.nan)

def run_momentum_scan():
    roe_roce_syms = fetch_high_roe_roce_symbols()
    fundamental_active = len(roe_roce_syms) >= 20
    print(f"Screener.in Screen 4121261 (ROE>=20 & ROCE>=20): {len(roe_roce_syms)} NSE symbols (Active: {fundamental_active})")

    full_df = load_1y_equity_history()
    latest_date = str(full_df["DATE"].max())

    sym_sectors = {}
    sec_map_path = os.path.join(INDEX_CACHE, "symbol_sectors.json")
    if os.path.exists(sec_map_path):
        with open(sec_map_path, "r") as f:
            sym_sectors = json.load(f)

    high_deliv_syms = set()
    deliv_path = os.path.join(OUTPUT_DIR, "latest_results.json")
    if os.path.exists(deliv_path):
        with open(deliv_path, "r") as f:
            d_json = json.load(f)
            high_deliv_syms = {s["SYMBOL"] for s in d_json.get("stocks", [])}

    results = []
    for sym, grp in full_df.groupby("SYMBOL", sort=False):
        if fundamental_active and sym not in roe_roce_syms:
            continue
        if len(grp) < 205:
            continue

        grp = grp.tail(260)
        close = grp["CLOSE"]
        high = grp["HIGH"]
        low = grp["LOW"]
        vol = grp["VOLUME"]

        curr_close = float(close.iloc[-1])
        if curr_close < 20:
            continue

        lookback_1y = min(252, len(close) - 1)
        ret_1y = float((curr_close / close.iloc[-lookback_1y - 1] - 1) * 100)
        daily_ret = close.pct_change().dropna().tail(252)
        ann_vol = float(daily_ret.std() * np.sqrt(252))
        rf = 0.065
        sharpe_1y = float(((ret_1y / 100.0) - rf) / ann_vol) if ann_vol > 0 else 0.0

        ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
        ema100 = float(close.ewm(span=100, adjust=False).mean().iloc[-1])
        ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1])

        rsi14 = float(compute_rsi(close, 14).iloc[-1])
        adx14 = float(compute_adx(high, low, close, 14).iloc[-1])
        vol_avg20 = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else float(vol.mean())
        vol_ratio = float(vol.iloc[-1] / vol_avg20) if vol_avg20 > 0 else 0.0

        cmf20 = float(compute_cmf(high, low, close, vol, 20).iloc[-1])
        range_10d = (high.tail(10).max() - low.tail(10).min()) / curr_close
        range_60d = (high.tail(60).max() - low.tail(60).min()) / curr_close
        is_vcp = bool(range_60d > 0 and (range_10d / range_60d) <= 0.45 and curr_close >= high.tail(60).max() * 0.94)

        c1 = ret_1y > 30.0
        c2 = sharpe_1y > 0.7
        c3 = ema50 > ema100
        c4 = ema100 > ema200
        c5 = curr_close > ema50
        c6 = 50.0 <= rsi14 <= 68.0
        c7 = adx14 > 25.0
        c8 = vol_ratio >= 1.3

        score = int(c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8)

        is_created = bool(c1 and c3 and c4 and c2)
        is_creating = bool(c8 and c6 and c7 and c5)

        if not (is_created or is_creating or score >= 6):
            continue

        if is_created and is_creating:
            bucket = "BOTH (Leader + Ignition)"
        elif is_created:
            bucket = "Created Momentum"
        elif is_creating:
            bucket = "Creating Momentum"
        else:
            bucket = "High Score (6+/8)"

        badges = []
        if sym in high_deliv_syms:
            badges.append("4x Deliv")
        if cmf20 > 0:
            badges.append("CMF+")
        if is_vcp:
            badges.append("VCP")

        results.append({
            "SYMBOL": sym,
            "SECTORS": sym_sectors.get(sym, []),
            "BUCKET": bucket,
            "SCORE": score,
            "CLOSE": round(curr_close, 2),
            "RET_1Y_PCT": round(ret_1y, 1),
            "SHARPE_1Y": round(sharpe_1y, 2),
            "RSI_14": round(rsi14, 1),
            "ADX_14": round(adx14, 1),
            "VOL_RATIO": round(vol_ratio, 2),
            "CMF_20": round(cmf20, 2),
            "EMA_STACK": "50>100>200" if (c3 and c4 and c5) else ("Above 50" if c5 else "Below 50"),
            "BADGES": badges,
            "ROE_ROCE_20": fundamental_active
        })

    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values(["SCORE", "VOL_RATIO", "RET_1Y_PCT"], ascending=[False, False, False])

    excel_path = os.path.join(OUTPUT_DIR, "automated_screener_momentum_report.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        if not res_df.empty:
            created_df = res_df[res_df["BUCKET"].str.contains("Created|BOTH")]
            creating_df = res_df[res_df["BUCKET"].str.contains("Creating|BOTH")]
            created_df.to_excel(writer, sheet_name="1_Created_Momentum", index=False)
            creating_df.to_excel(writer, sheet_name="2_Creating_Momentum", index=False)
            res_df.to_excel(writer, sheet_name="3_All_Momentum_Matches", index=False)
        else:
            pd.DataFrame({"Status": ["No matches on latest date"]}).to_excel(writer, sheet_name="Summary", index=False)

    payload = {
        "scan_date": latest_date,
        "fundamental_filter": "Screener #4121261 (ROE >= 20% & ROCE >= 20%)" if fundamental_active else "All NSE EQ (Fallback)",
        "total_matches": len(res_df),
        "created_count": int(res_df["BUCKET"].str.contains("Created|BOTH").sum()) if not res_df.empty else 0,
        "creating_count": int(res_df["BUCKET"].str.contains("Creating|BOTH").sum()) if not res_df.empty else 0,
        "stocks": res_df.to_dict(orient="records") if not res_df.empty else []
    }
    with open(os.path.join(OUTPUT_DIR, "momentum_results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[{latest_date}] Momentum Matches: {len(res_df)} (Created: {payload['created_count']}, Creating: {payload['creating_count']})")

if __name__ == "__main__":
    run_momentum_scan()
