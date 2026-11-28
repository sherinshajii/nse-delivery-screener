import os
import io
import json
import time
import numpy as np
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor

DATA_CACHE = "data_cache"
INDEX_CACHE = "index_cache"
OUTPUT_DIR = "docs"
os.makedirs(INDEX_CACHE, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

SECTOR_SLUGS = {
    "NIFTY AUTO": "niftyautolist",
    "NIFTY BANK": "niftybanklist",
    "NIFTY CAPITAL GOODS": "niftycapitalgoodslist",
    "NIFTY CEMENT": "niftycementlist",
    "NIFTY CHEMICALS": "niftychemicalslist",
    "NIFTY CONSUMER DURABLES": "niftyconsumerdurableslist",
    "NIFTY FINANCIAL SERVICES": "niftyfinancelist",
    "NIFTY FMCG": "niftyfmcglist",
    "NIFTY HEALTHCARE INDEX": "niftyhealthcarelist",
    "NIFTY IT": "niftyitlist",
    "NIFTY INDIA DEFENCE": "niftyindiadefencelist",
    "NIFTY INDIA DIGITAL": "niftyindiadigitallist",
    "NIFTY INDIA MANUFACTURING": "niftyindiamanufacturinglist",
    "NIFTY INDIA TOURISM": "niftyindiatourismlist",
    "NIFTY INFRASTRUCTURE": "niftyinfralist",
    "NIFTY MEDIA": "niftymedialist",
    "NIFTY METAL": "niftymetallist",
    "NIFTY OIL & GAS": "niftyoilgaslist",
    "NIFTY PHARMA": "niftypharmalist",
    "NIFTY POWER": "niftypowerlist",
    "NIFTY PRIVATE BANK": "niftyprivatebanklist",
    "NIFTY PSU BANK": "niftypsubanklist",
    "NIFTY REALTY": "niftyrealtylist",
    "NIFTY ENERGY": "niftyenergylist",
    "NIFTY COMMODITIES": "niftycommoditieslist",
    "NIFTY PSE": "niftypselist",
    "NIFTY CPSE": "niftycpselist",
}

def get_sector_constituents():
    cache_path = os.path.join(INDEX_CACHE, "sector_constituents_full.json")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
        "Referer": "https://www.niftyindices.com/"
    }

    def fetch_one(item):
        sec_name, slug = item
        urls = [
            f"https://www.niftyindices.com/IndexConstituent/ind_{slug}.csv",
            f"https://nsearchives.nseindia.com/content/indices/ind_{slug}.csv"
        ]
        for url in urls:
            try:
                time.sleep(0.1)
                r = requests.get(url, headers=headers, timeout=12)
                if r.status_code == 200 and "Symbol" in r.text[:300]:
                    df = pd.read_csv(io.StringIO(r.text))
                    df.columns = df.columns.str.strip()
                    syms = df["Symbol"].dropna().astype(str).str.strip().tolist()
                    if syms:
                        return sec_name, syms
            except Exception:
                continue
        return sec_name, []

    sec_to_syms = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for sec_name, syms in ex.map(fetch_one, SECTOR_SLUGS.items()):
            if syms:
                sec_to_syms[sec_name] = syms

    if sec_to_syms:
        with open(cache_path, "w") as f:
            json.dump(sec_to_syms, f, indent=2)
    elif os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            sec_to_syms = json.load(f)

    return sec_to_syms

def load_cached_bhavcopy():
    dfs = []
    for fname in sorted(os.listdir(DATA_CACHE)):
        if not fname.endswith(".csv"):
            continue
        try:
            df = pd.read_csv(os.path.join(DATA_CACHE, fname))
            cols = {c.upper(): c for c in df.columns}
            if "SYMBOL" in cols and ("CLOSE" in cols or "CLOSE_PRICE" in cols or "CLSPRIC" in cols):
                c_close = cols.get("CLOSE") or cols.get("CLOSE_PRICE") or cols.get("CLSPRIC")
                c_high = cols.get("HIGH") or cols.get("HIGH_PRICE") or cols.get("HGHPRIC") or c_close
                c_date = cols.get("DATE") or cols.get("DATE1") or cols.get("TRADDT")
                if c_date:
                    norm = pd.DataFrame({
                        "SYMBOL": df[cols["SYMBOL"]].astype(str).str.strip(),
                        "DATE": pd.to_datetime(df[c_date]).dt.strftime("%Y-%m-%d"),
                        "HIGH": pd.to_numeric(df[c_high], errors="coerce"),
                        "CLOSE": pd.to_numeric(df[c_close], errors="coerce"),
                    }).dropna()
                    if not norm.empty:
                        dfs.append(norm)
        except Exception:
            continue

    if not dfs:
        raise RuntimeError("No cached Bhavcopy files found in data_cache/")
    return pd.concat(dfs, ignore_index=True).drop_duplicates(["SYMBOL", "DATE"]).sort_values(["SYMBOL", "DATE"])

def evaluate_marketnerve_strategy(grp, ema_len=220, mom_thresh=1.0):
    close = grp["CLOSE"].values
    high = grp["HIGH"].values
    ema = pd.Series(close).ewm(span=ema_len, adjust=False).mean().values

    ath = high[0]
    waiting = False
    in_trade = False
    signal = "BELOW 220 EMA"
    days_since_shift = None

    for i in range(1, len(close)):
        prev_ath = ath
        ath = max(ath, high[i])

        mom_pct = ((close[i] - close[i - 1]) / close[i - 1]) * 100.0 if close[i - 1] > 0 else 0.0
        was_below = close[i - 1] < ema[i - 1]
        cross_above = (close[i - 1] <= ema[i - 1]) and (close[i] > ema[i])
        bullish_shift = was_below and cross_above and (mom_pct > mom_thresh)

        if bullish_shift:
            waiting = True
            days_since_shift = 0
        elif waiting and days_since_shift is not None:
            days_since_shift += 1

        if close[i] < ema[i]:
            waiting = False
            in_trade = False
            days_since_shift = None
            signal = "BELOW 220 EMA"
        elif waiting and close[i] > prev_ath:
            in_trade = True
            waiting = False
            signal = "LONG BREAKOUT (ATH)"
        elif in_trade:
            signal = "IN LONG TRADE"
        elif waiting:
            signal = f"ARMED ({days_since_shift}d)"
        else:
            signal = "ABOVE 220 EMA"

    curr_close = float(close[-1])
    curr_ema = float(ema[-1])
    prev_day_ath = float(np.max(high[:-1])) if len(high) > 1 else float(ath)
    dist_ath_pct = ((curr_close - prev_day_ath) / prev_day_ath) * 100.0 if prev_day_ath > 0 else 0.0
    day_chg_pct = ((close[-1] - close[-2]) / close[-2]) * 100.0 if len(close) >= 2 and close[-2] > 0 else 0.0

    rank_map = {
        "LONG BREAKOUT (ATH)": 0,
        "IN LONG TRADE": 2,
        "ABOVE 220 EMA": 3,
        "BELOW 220 EMA": 4
    }
    rank = 1 if signal.startswith("ARMED") else rank_map.get(signal, 4)

    return {
        "SIGNAL": signal,
        "RANK": rank,
        "CLOSE": round(curr_close, 2),
        "CHG_PCT": round(float(day_chg_pct), 2),
        "EMA_220": round(curr_ema, 2),
        "ATH_1Y": round(prev_day_ath, 2),
        "DIST_ATH_PCT": round(float(dist_ath_pct), 2),
    }

def run_strategy_scan():
    sec_to_syms = get_sector_constituents()
    sym_to_secs = {}
    for sec, syms in sec_to_syms.items():
        for s in syms:
            sym_to_secs.setdefault(s, []).append(sec)

    deliv_map = {}
    deliv_path = os.path.join(OUTPUT_DIR, "latest_results.json")
    if os.path.exists(deliv_path):
        with open(deliv_path, "r") as f:
            d_data = json.load(f)
            for s in d_data.get("stocks", []):
                deliv_map[s["SYMBOL"]] = s["DELIV_MULTIPLE"]
                s["SECTORS"] = sym_to_secs.get(s["SYMBOL"], s.get("SECTORS", []))
        with open(deliv_path, "w") as f:
            json.dump(d_data, f, indent=2)

    mom_map = {}
    mom_path = os.path.join(OUTPUT_DIR, "momentum_results.json")
    if os.path.exists(mom_path):
        with open(mom_path, "r") as f:
            m_data = json.load(f)
            for s in m_data.get("stocks", []):
                mom_map[s["SYMBOL"]] = s["SCORE"]
                s["SECTORS"] = sym_to_secs.get(s["SYMBOL"], s.get("SECTORS", []))
        with open(mom_path, "w") as f:
            json.dump(m_data, f, indent=2)

    full_df = load_cached_bhavcopy()
    latest_date = str(full_df["DATE"].max())

    stock_metrics = {}
    for sym, grp in full_df.groupby("SYMBOL", sort=False):
        if len(grp) < 60:
            continue
        res = evaluate_marketnerve_strategy(grp, ema_len=220, mom_thresh=1.0)
        # Keep only stocks actively following MarketNerve Strategy (LONG BREAKOUT, ARMED, or IN LONG TRADE)
        if res["RANK"] <= 2:
            res["SYMBOL"] = sym
            res["DELIV_MULT"] = deliv_map.get(sym, None)
            res["MOM_SCORE"] = mom_map.get(sym, None)
            stock_metrics[sym] = res

    # Map ONLY MarketNerve strategy-matching stocks to each sector
    sector_stocks_payload = {}
    for sec, syms in sec_to_syms.items():
        rows = [stock_metrics[s] for s in syms if s in stock_metrics]
        rows.sort(key=lambda x: (x["RANK"], -x["DIST_ATH_PCT"]))
        sector_stocks_payload[sec] = rows

    payload = {
        "scan_date": latest_date,
        "strategy_name": "MarketNerve 220 EMA + ATH Breakout",
        "sector_stocks": sector_stocks_payload
    }
    with open(os.path.join(OUTPUT_DIR, "strategy_results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[{latest_date}] Mapped MarketNerve strategy stocks across {len(sector_stocks_payload)} sectors.")

if __name__ == "__main__":
    run_strategy_scan()
