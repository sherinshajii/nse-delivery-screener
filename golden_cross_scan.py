import os
import json
import numpy as np
import pandas as pd

DATA_CACHE = "data_cache"
INDEX_CACHE = "index_cache"
OUTPUT_DIR = "docs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_bhavcopy_ohlc():
    dfs = []
    if not os.path.exists(DATA_CACHE):
        return pd.DataFrame(), "N/A"
    for fname in sorted(os.listdir(DATA_CACHE)):
        if not fname.endswith(".csv"):
            continue
        try:
            df = pd.read_csv(os.path.join(DATA_CACHE, fname))
            cols = {c.upper(): c for c in df.columns}
            if "SYMBOL" in cols and ("CLOSE" in cols or "CLOSE_PRICE" in cols or "CLSPRIC" in cols):
                c_close = cols.get("CLOSE") or cols.get("CLOSE_PRICE") or cols.get("CLSPRIC")
                c_high = cols.get("HIGH") or cols.get("HIGH_PRICE") or cols.get("HGHPRIC") or c_close
                c_low = cols.get("LOW") or cols.get("LOW_PRICE") or cols.get("LWPRIC") or c_close
                c_date = cols.get("DATE") or cols.get("DATE1") or cols.get("TRADDT")
                if c_date:
                    norm = pd.DataFrame({
                        "SYMBOL": df[cols["SYMBOL"]].astype(str).str.strip().str.upper(),
                        "DATE": pd.to_datetime(df[c_date]),
                        "HIGH": pd.to_numeric(df[c_high], errors="coerce"),
                        "LOW": pd.to_numeric(df[c_low], errors="coerce"),
                        "CLOSE": pd.to_numeric(df[c_close], errors="coerce"),
                    }).dropna(subset=["SYMBOL", "DATE", "CLOSE"])
                    if not norm.empty:
                        dfs.append(norm)
        except Exception:
            continue

    if not dfs:
        return pd.DataFrame(), "N/A"
    full = pd.concat(dfs, ignore_index=True).drop_duplicates(["SYMBOL", "DATE"]).sort_values(["SYMBOL", "DATE"])
    latest_dt = full["DATE"].max().strftime("%Y-%m-%d")
    return full, latest_dt

def run_golden_cross_scan():
    full_df, latest_date = load_bhavcopy_ohlc()
    if full_df.empty:
        payload = {"scan_date": "N/A", "count": 0, "stocks": []}
        with open(os.path.join(OUTPUT_DIR, "golden_cross_results.json"), "w") as f:
            json.dump(payload, f, indent=2)
        return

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
                high_deliv_map[s["SYMBOL"].upper()] = s["DELIV_MULTIPLE"]

    mom_map = {}
    mom_path = os.path.join(OUTPUT_DIR, "momentum_results.json")
    if os.path.exists(mom_path):
        with open(mom_path, "r") as f:
            for s in json.load(f).get("stocks", []):
                mom_map[s["SYMBOL"].upper()] = s["SCORE"]

    matches = []
    for sym, grp in full_df.groupby("SYMBOL", sort=False):
        grp = grp.sort_values("DATE").set_index("DATE")
        if len(grp) < 60:
            continue

        # 1-Day EMA 50 & EMA 200
        d_close = grp["CLOSE"]
        d_low = grp["LOW"]
        ema50_d = d_close.ewm(span=50, adjust=False).mean()
        ema200_d = d_close.ewm(span=200, adjust=False).mean()

        curr_c = float(d_close.iloc[-1])
        curr_l = float(d_low.iloc[-1])
        e50_d_val = float(ema50_d.iloc[-1])
        e200_d_val = float(ema200_d.iloc[-1])

        daily_gc = (e50_d_val > e200_d_val) and (curr_c > e50_d_val) and (curr_l > e50_d_val)
        if not daily_gc:
            continue

        # 1-Week OHLC & EMA 50 / EMA 200
        wk = grp.resample("W-FRI").agg({
            "HIGH": "max",
            "LOW": "min",
            "CLOSE": "last"
        }).dropna(subset=["CLOSE"])

        if len(wk) < 10:
            continue

        w_close = wk["CLOSE"]
        w_low = wk["LOW"]
        ema50_w = w_close.ewm(span=50, adjust=False, min_periods=10).mean()
        ema200_w = w_close.ewm(span=200, adjust=False, min_periods=10).mean()

        curr_w_c = float(w_close.iloc[-1])
        curr_w_l = float(w_low.iloc[-1])
        e50_w_val = float(ema50_w.iloc[-1])
        e200_w_val = float(ema200_w.iloc[-1])

        weekly_gc = (e50_w_val > e200_w_val) and (curr_w_c > e50_w_val) and (curr_w_l > e50_w_val)
        if not weekly_gc:
            continue

        prev_c = float(d_close.iloc[-2]) if len(d_close) >= 2 else curr_c
        chg_pct = round(((curr_c - prev_c) / prev_c) * 100.0, 2) if prev_c > 0 else 0.0
        spread_1d_pct = round(((e50_d_val - e200_d_val) / e200_d_val) * 100.0, 2) if e200_d_val > 0 else 0.0
        spread_1w_pct = round(((e50_w_val - e200_w_val) / e200_w_val) * 100.0, 2) if e200_w_val > 0 else 0.0

        badges = ["1D+1W GC"]
        if sym in high_deliv_map:
            badges.append(f"{high_deliv_map[sym]}x Deliv")
        if sym in mom_map:
            badges.append(f"Mom {mom_map[sym]}/8")

        matches.append({
            "SYMBOL": sym,
            "SECTORS": sym_sectors.get(sym, []),
            "CLOSE": round(curr_c, 2),
            "CHG_PCT": chg_pct,
            "EMA50_1D": round(e50_d_val, 2),
            "EMA200_1D": round(e200_d_val, 2),
            "SPREAD_1D_PCT": spread_1d_pct,
            "EMA50_1W": round(e50_w_val, 2),
            "EMA200_1W": round(e200_w_val, 2),
            "SPREAD_1W_PCT": spread_1w_pct,
            "BADGES": badges
        })

    matches.sort(key=lambda x: (-x["SPREAD_1D_PCT"], -x["SPREAD_1W_PCT"]))

    excel_path = os.path.join(OUTPUT_DIR, "nse_golden_cross_report.xlsx")
    if matches:
        pd.DataFrame(matches).to_excel(excel_path, index=False)
    else:
        pd.DataFrame({"Status": ["No stocks met 1D & 1W Golden Cross + candle > 50 EMA"]}).to_excel(excel_path, index=False)

    payload = {
        "scan_date": latest_date,
        "criteria": "1D & 1W: 50 EMA > 200 EMA and Candle (Low & Close) > 50 EMA",
        "count": len(matches),
        "stocks": matches
    }
    with open(os.path.join(OUTPUT_DIR, "golden_cross_results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[{latest_date}] Golden Cross (1D & 1W + Candle > 50 EMA) matches: {len(matches)}")

if __name__ == "__main__":
    run_golden_cross_scan()
