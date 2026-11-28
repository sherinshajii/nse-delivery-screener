import os
import json
import numpy as np
import pandas as pd

DATA_CACHE = "data_cache"
INDEX_CACHE = "index_cache"
OUTPUT_DIR = "docs"

os.makedirs(DATA_CACHE, exist_ok=True)
os.makedirs(INDEX_CACHE, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_bhavcopy_history():
    dfs = []
    for fname in sorted(os.listdir(DATA_CACHE)):
        if not fname.endswith(".csv"):
            continue
        path = os.path.join(DATA_CACHE, fname)
        try:
            df = pd.read_csv(path)
            cols = {c.upper().strip(): c for c in df.columns}
            c_sym = cols.get("SYMBOL") or cols.get("TCKR_SYMB") or cols.get("SECURITY")
            c_close = cols.get("CLOSE") or cols.get("CLOSE_PRICE") or cols.get("CLSPRIC") or cols.get("LAST_PRIC")
            c_date = cols.get("DATE") or cols.get("DATE1") or cols.get("TRADDT") or cols.get("BIZDT")
            if c_sym and c_close and c_date:
                norm = pd.DataFrame({
                    "SYMBOL": df[c_sym].astype(str).str.strip().str.upper(),
                    "DATE": pd.to_datetime(df[c_date], errors="coerce").dt.strftime("%Y-%m-%d"),
                    "CLOSE": pd.to_numeric(df[c_close], errors="coerce"),
                }).dropna(subset=["SYMBOL", "DATE", "CLOSE"])
                norm = norm[norm["CLOSE"] > 0]
                if not norm.empty:
                    dfs.append(norm)
        except Exception:
            continue

    if not dfs:
        return pd.DataFrame(columns=["SYMBOL", "DATE", "CLOSE"])

    full = (
        pd.concat(dfs, ignore_index=True)
        .drop_duplicates(["SYMBOL", "DATE"])
        .sort_values(["SYMBOL", "DATE"])
    )
    return full


def load_nifty500_series(bhav_df):
    idx_file = os.path.join(INDEX_CACHE, "nifty500_history.csv")
    if os.path.exists(idx_file):
        try:
            idf = pd.read_csv(idx_file)
            cols = {c.upper().strip(): c for c in idf.columns}
            c_date = cols.get("DATE") or cols.get("TRADDT") or cols.get("BIZDT")
            c_close = cols.get("CLOSE") or cols.get("CLSPRIC") or cols.get("CLOSE_PRICE")
            if c_date and c_close:
                s = pd.Series(
                    pd.to_numeric(idf[c_close], errors="coerce").values,
                    index=pd.to_datetime(idf[c_date], errors="coerce").dt.strftime("%Y-%m-%d"),
                ).dropna()
                s = s[~s.index.isna()].sort_index()
                if len(s) >= 30:
                    return s
        except Exception:
            pass

    # Fallback proxy from median daily return across liquid Bhavcopy stocks
    piv = bhav_df.pivot(index="DATE", columns="SYMBOL", values="CLOSE").sort_index()
    rets = piv.pct_change().median(axis=1, skipna=True).fillna(0.0)
    proxy = (1.0 + rets).cumprod() * 20000.0
    proxy.index = proxy.index.astype(str)
    return proxy


def compute_rs_ranking(bhav_df, bench_series, sym_sectors):
    bench = bench_series.sort_index()
    bench = bench[~bench.index.duplicated(keep="last")]
    rows = []

    for sym, grp in bhav_df.groupby("SYMBOL", sort=False):
        s = grp.set_index("DATE")["CLOSE"].sort_index()
        s = s[~s.index.duplicated(keep="last")]
        aligned = pd.DataFrame({"stock": s, "bench": bench}).dropna()
        if len(aligned) < 40:
            continue

        rp = (aligned["stock"] / aligned["bench"]) * 100.0
        lb = min(252, len(rp))
        rp_sma = rp.rolling(lb, min_periods=min(30, lb)).mean()
        mrs = ((rp / rp_sma) - 1.0) * 100.0

        mrs_now = float(mrs.iloc[-1])
        mrs_prev = float(mrs.iloc[-21]) if len(mrs) >= 21 else mrs_now
        rs_slope_1m = round(mrs_now - mrs_prev, 2)

        def rel_ret(days):
            if len(aligned) <= days:
                return 0.0
            s_r = (aligned["stock"].iloc[-1] / aligned["stock"].iloc[-days - 1]) - 1.0
            b_r = (aligned["bench"].iloc[-1] / aligned["bench"].iloc[-days - 1]) - 1.0
            return (s_r - b_r) * 100.0

        r_3m = rel_ret(63)
        r_6m = rel_ret(126)
        r_9m = rel_ret(189)
        r_12m = rel_ret(252)
        comp_alpha = (0.40 * r_3m) + (0.20 * r_6m) + (0.20 * r_9m) + (0.20 * r_12m)

        rp_win = rp.tail(min(252, len(rp)))
        rs_new_high = bool(rp.iloc[-1] >= rp_win.max() * 0.995)

        rows.append({
            "SYMBOL": sym,
            "SECTORS": sym_sectors.get(sym, []),
            "CLOSE": round(float(aligned["stock"].iloc[-1]), 2),
            "MANSFIELD_RS": round(mrs_now, 2),
            "RS_SLOPE_1M": rs_slope_1m,
            "ALPHA_3M_PCT": round(r_3m, 2),
            "ALPHA_1Y_PCT": round(r_12m, 2),
            "COMP_ALPHA": round(comp_alpha, 2),
            "RS_NEW_HIGH": rs_new_high,
        })

    if not rows:
        return []

    df = pd.DataFrame(rows)
    df["RS_RANK"] = (df["COMP_ALPHA"].rank(pct=True) * 99).round().clip(1, 99).astype(int)
    df = df.sort_values(["RS_RANK", "MANSFIELD_RS"], ascending=[False, False])
    return df.to_dict(orient="records")


def run_rs_ranking_scan():
    bhav_df = load_bhavcopy_history()
    if bhav_df.empty:
        payload = {"scan_date": "N/A", "count": 0, "stocks": []}
        with open(os.path.join(OUTPUT_DIR, "rs_ranking.json"), "w") as f:
            json.dump(payload, f, indent=2)
        return payload

    scan_date = str(bhav_df["DATE"].max())
    bench_series = load_nifty500_series(bhav_df)

    sym_sectors = {}
    sec_map_path = os.path.join(INDEX_CACHE, "symbol_sectors.json")
    if os.path.exists(sec_map_path):
        try:
            with open(sec_map_path, "r") as f:
                sym_sectors = json.load(f)
        except Exception:
            pass

    ranked = compute_rs_ranking(bhav_df, bench_series, sym_sectors)

    excel_rows = []
    for r in ranked:
        excel_rows.append({
            **r,
            "SECTORS": ", ".join(r.get("SECTORS") or []),
        })
    pd.DataFrame(excel_rows or [{"Status": "No data"}]).to_excel(
        os.path.join(OUTPUT_DIR, "nse_rs_ranking.xlsx"), index=False
    )

    payload = {
        "scan_date": scan_date,
        "benchmark": "NIFTY 500",
        "count": len(ranked),
        "stocks": ranked,
    }
    with open(os.path.join(OUTPUT_DIR, "rs_ranking.json"), "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote {len(ranked)} RS-ranked stocks to docs/rs_ranking.json")
    return payload


if __name__ == "__main__":
    run_rs_ranking_scan()
