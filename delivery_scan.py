import os
import io
import time
import requests
import pandas as pd
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

CACHE_DIR = "data_cache"
OUTPUT_DIR = "docs"  # GitHub Pages serves directly from /docs
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_mcap_above_100cr():
    print("Fetching Market Cap > 100 Cr universe from Screener.in...")
    headers = {"User-Agent": "Mozilla/5.0"}
    url = "https://www.screener.in/screen/raw/?sort=&order=&source_id=&query=Market+Capitalization+%3E+100"
    valid_symbols = set()
    for page in range(1, 35):
        try:
            r = requests.get(f"{url}&page={page}", headers=headers, timeout=12)
            tables = pd.read_html(io.StringIO(r.text))
            if not tables or tables[0].empty:
                break
            links = pd.Series(r.text).str.extractall(r'href="/company/([^/"]+)/"')[0].unique()
            for sym in links:
                if not sym.isdigit():
                    valid_symbols.add(sym.strip())
            if len(tables[0]) < 50:
                break
            time.sleep(0.3)
        except Exception:
            break
    print(f"Loaded {len(valid_symbols)} NSE companies with Market Cap > 100 Cr.")
    return valid_symbols


def fetch_bhavcopy(dt):
    date_str = dt.strftime("%d%m%Y")
    cache_path = os.path.join(CACHE_DIR, f"bhav_{date_str}.csv")

    if os.path.exists(cache_path):
        return pd.read_csv(cache_path)

    url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{date_str}.csv"
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
        "Referer": "https://www.nseindia.com/"
    }
    try:
        r = requests.get(url, headers=headers, timeout=12)
        if r.status_code == 200 and "SYMBOL" in r.text[:200]:
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = df.columns.str.strip()
            df = df[df["SERIES"].str.strip() == "EQ"].copy()
            df["DATE"] = pd.to_datetime(df["DATE1"].str.strip()).dt.strftime("%Y-%m-%d")
            for col in ["PREV_CLOSE", "CLOSE_PRICE", "DELIV_QTY", "DELIV_PER", "TURNOVER_LACS"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            clean_df = df[["SYMBOL", "DATE", "PREV_CLOSE", "CLOSE_PRICE", "DELIV_QTY", "DELIV_PER", "TURNOVER_LACS"]]
            clean_df.to_csv(cache_path, index=False)
            return clean_df
    except Exception:
        pass
    return None


def cleanup_old_cache(keep_days=110):
    cutoff = datetime.now() - timedelta(days=keep_days)
    for fname in os.listdir(CACHE_DIR):
        if fname.startswith("bhav_") and fname.endswith(".csv"):
            try:
                fdate = datetime.strptime(fname[5:13], "%d%m%Y")
                if fdate < cutoff:
                    os.remove(os.path.join(CACHE_DIR, fname))
            except Exception:
                pass


def run_scan():
    mcap_set = get_mcap_above_100cr()

    today = datetime.now()
    dates = [today - timedelta(days=i) for i in range(100) if (today - timedelta(days=i)).weekday() < 5]

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(fetch_bhavcopy, dates))

    dfs = [df for df in results if df is not None and not df.empty]
    if len(dfs) < 6:
        raise RuntimeError("Insufficient NSE Bhavcopy files retrieved.")

    full_df = pd.concat(dfs).sort_values(["SYMBOL", "DATE"]).drop_duplicates(["SYMBOL", "DATE"])
    latest_date = full_df["DATE"].max()

    latest = full_df[full_df["DATE"] == latest_date].copy()
    latest["PCT_CHANGE"] = ((latest["CLOSE_PRICE"] - latest["PREV_CLOSE"]) / latest["PREV_CLOSE"]) * 100

    prev_dates = sorted(full_df["DATE"].unique())[-6:-1]
    avg_5d = (
        full_df[full_df["DATE"].isin(prev_dates)]
        .groupby("SYMBOL")["DELIV_QTY"]
        .mean()
        .reset_index()
        .rename(columns={"DELIV_QTY": "AVG_5D_DELIV"})
    )

    max_3m = (
        full_df.groupby("SYMBOL")["DELIV_QTY"]
        .max()
        .reset_index()
        .rename(columns={"DELIV_QTY": "MAX_3M_DELIV"})
    )

    merged = latest.merge(avg_5d, on="SYMBOL").merge(max_3m, on="SYMBOL")
    merged["DELIV_MULTIPLE"] = merged["DELIV_QTY"] / merged["AVG_5D_DELIV"]

    filtered = merged[
        (merged["SYMBOL"].isin(mcap_set)) &               # 1. Market Cap > 100 Cr
        (merged["PCT_CHANGE"] > 0) &                      # 2. % Change > 0%
        (merged["DELIV_QTY"] > 10000) &                   # 3. Delivery Qty > 10,000
        (merged["DELIV_MULTIPLE"] > 4.0) &                # 4. > 4x 5-day avg delivery
        (merged["DELIV_QTY"] >= merged["MAX_3M_DELIV"])   # 5. 3-Month Highest Delivery Qty
    ].sort_values("DELIV_MULTIPLE", ascending=False)

    out_cols = ["SYMBOL", "CLOSE_PRICE", "PCT_CHANGE", "DELIV_QTY", "AVG_5D_DELIV", "DELIV_MULTIPLE", "DELIV_PER"]
    final_df = filtered[out_cols].round(2)

    final_df.to_excel(os.path.join(OUTPUT_DIR, "latest_high_delivery.xlsx"), index=False)
    payload = {
        "scan_date": latest_date,
        "count": len(final_df),
        "stocks": final_df.to_dict(orient="records")
    }
    import json
    with open(os.path.join(OUTPUT_DIR, "latest_results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    cleanup_old_cache()
    print(f"[{latest_date}] Scan complete. Matches: {len(final_df)}")


if __name__ == "__main__":
    run_scan()
