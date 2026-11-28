import os
import json
import time
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from datetime import datetime

DATA_CACHE = "data_cache"
INDEX_CACHE = "index_cache"
OUTPUT_DIR = "docs"
os.makedirs(DATA_CACHE, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MULTIBAGGER_URL = "https://www.screener.in/screens/4080390/multibaggers/"

def fetch_multibagger_table():
    cache_file = os.path.join(DATA_CACHE, "screener_multibaggers_4080390.json")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.screener.in/"
    }

    records = []
    seen = set()

    for page in range(1, 20):
        url = f"{MULTIBAGGER_URL}?page={page}"
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code != 200:
                print(f"Multibagger page {page} HTTP {r.status_code}")
                break
            soup = BeautifulSoup(r.text, "lxml")
            table = soup.select_one("table.data-table")
            if not table:
                break

            headers_row = [th.get_text(" ", strip=True) for th in table.select("thead th")]
            rows = table.select("tbody tr")
            if not rows:
                break

            added = 0
            for tr in rows:
                a = tr.select_one("a[href^='/company/']")
                if not a:
                    continue
                href = a.get("href", "")
                parts = [p for p in href.split("/") if p]
                if len(parts) < 2 or parts[0] != "company":
                    continue
                sym = parts[1].upper()
                if sym.isdigit() or sym in seen:
                    continue

                cells = [td.get_text(" ", strip=True) for td in tr.select("td")]
                row_dict = {headers_row[i]: cells[i] for i in range(min(len(headers_row), len(cells)))}
                seen.add(sym)
                records.append({
                    "SYMBOL": sym,
                    "NAME": a.get_text(strip=True),
                    "SCREENER_COLS": row_dict
                })
                added += 1

            if added == 0:
                break
            time.sleep(0.5)
        except Exception as e:
            print(f"Multibagger fetch error on page {page}: {e}")
            break

    if records:
        with open(cache_file, "w") as f:
            json.dump(records, f, indent=2)
    elif os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            records = json.load(f)

    return records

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
                c_vol = cols.get("VOLUME") or cols.get("TTL_TRD_QNTY") or cols.get("TTLTRADGVOL")
                c_date = cols.get("DATE") or cols.get("DATE1") or cols.get("TRADDT")
                if c_date:
                    norm = pd.DataFrame({
                        "SYMBOL": df[cols["SYMBOL"]].astype(str).str.strip(),
                        "DATE": pd.to_datetime(df[c_date]).dt.strftime("%Y-%m-%d"),
                        "HIGH": pd.to_numeric(df[c_high], errors="coerce"),
                        "CLOSE": pd.to_numeric(df[c_close], errors="coerce"),
                        "VOLUME": pd.to_numeric(df[c_vol], errors="coerce") if c_vol else 0,
                    }).dropna(subset=["SYMBOL", "DATE", "CLOSE"])
                    if not norm.empty:
                        dfs.append(norm)
        except Exception:
            continue

    if not dfs:
        return pd.DataFrame(), "N/A"
    full = pd.concat(dfs, ignore_index=True).drop_duplicates(["SYMBOL", "DATE"]).sort_values(["SYMBOL", "DATE"])
    return full, str(full["DATE"].max())

def extract_col(cols_dict, keywords):
    for k, v in cols_dict.items():
        kl = k.lower()
        if any(kw in kl for kw in keywords):
            return v
    return "-"

def run_multibagger_scan():
    raw_records = fetch_multibagger_table()
    print(f"Screener.in Multibaggers (#4080390): {len(raw_records)} NSE companies loaded.")

    full_df, latest_date = load_cached_bhavcopy()
    bhav_groups = {sym: grp for sym, grp in full_df.groupby("SYMBOL", sort=False)} if not full_df.empty else {}

    sym_sectors = {}
    sec_map_path = os.path.join(INDEX_CACHE, "symbol_sectors.json")
    if os.path.exists(sec_map_path):
        with open(sec_map_path, "r") as f:
            sym_sectors = json.load(f)

    high_deliv_map = {}
    deliv_path = os.path.join(OUTPUT_DIR, "latest_results.json")
    if os.path.exists(deliv_path):
        with open(deliv_path, "r") as f:
            for s in json.load(f).get("stocks", []):
                high_deliv_map[s["SYMBOL"]] = s["DELIV_MULTIPLE"]

    enriched = []
    for rec in raw_records:
        sym = rec["SYMBOL"]
        sc = rec.get("SCREENER_COLS", {})
        mar_cap = extract_col(sc, ["mar cap", "market cap"])
        pe = extract_col(sc, ["p/e", "price to earning"])
        roce = extract_col(sc, ["roce"])
        roe = extract_col(sc, ["roe"])
        peg = extract_col(sc, ["peg"])
        prom = extract_col(sc, ["prom", "holding"])

        close_px = None
        chg_pct = None
        ret_1y = None
        ema220_status = "N/A"
        vol_ratio = None

        if sym in bhav_groups and len(bhav_groups[sym]) >= 2:
            grp = bhav_groups[sym].tail(260)
            c = grp["CLOSE"].values
            v = grp["VOLUME"].values
            close_px = round(float(c[-1]), 2)
            chg_pct = round(float(((c[-1] - c[-2]) / c[-2]) * 100.0), 2) if c[-2] > 0 else 0.0
            lb = min(252, len(c) - 1)
            ret_1y = round(float(((c[-1] / c[-lb - 1]) - 1.0) * 100.0), 1)
            ema220 = float(pd.Series(c).ewm(span=220, adjust=False).mean().iloc[-1])
            ema220_status = "Above 220 EMA" if c[-1] > ema220 else "Below 220 EMA"
            if len(v) >= 21 and v[-21:-1].mean() > 0:
                vol_ratio = round(float(v[-1] / v[-21:-1].mean()), 2)

        badges = []
        if sym in high_deliv_map:
            badges.append(f"{high_deliv_map[sym]}x Deliv")
        if ema220_status == "Above 220 EMA":
            badges.append(">220 EMA")

        enriched.append({
            "SYMBOL": sym,
            "NAME": rec["NAME"],
            "SECTORS": sym_sectors.get(sym, []),
            "CLOSE": close_px,
            "CHG_PCT": chg_pct,
            "RET_1Y_PCT": ret_1y,
            "VOL_RATIO": vol_ratio,
            "EMA_220_STATUS": ema220_status,
            "MAR_CAP": mar_cap,
            "PE": pe,
            "ROCE": roce,
            "ROE": roe,
            "PEG": peg,
            "PROMOTER": prom,
            "BADGES": badges
        })

    # Sort stocks above 220 EMA & highest 1Y return first
    enriched.sort(key=lambda x: (0 if x["EMA_220_STATUS"] == "Above 220 EMA" else 1, -(x["RET_1Y_PCT"] or -999)))

    excel_path = os.path.join(OUTPUT_DIR, "nse_multibaggers_report.xlsx")
    if enriched:
        pd.DataFrame(enriched).to_excel(excel_path, index=False)
    else:
        pd.DataFrame({"Status": ["No matches returned from Screener #4080390"]}).to_excel(excel_path, index=False)

    payload = {
        "scan_date": latest_date,
        "screener_url": MULTIBAGGER_URL,
        "criteria": "MCap < 1000Cr | Sales & EPS 3Y > 10% | MCap/Sales < 6 | P/E < 40 | OPM 5Y > 10% | D/E < 1 | Prom > 50% | PEG <= 1 | ROE & ROCE > 20%",
        "count": len(enriched),
        "stocks": enriched
    }
    with open(os.path.join(OUTPUT_DIR, "multibagger_results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[{latest_date}] Saved {len(enriched)} Multibagger candidates.")

if __name__ == "__main__":
    run_multibagger_scan()
