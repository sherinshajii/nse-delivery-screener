import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pandas as pd
import requests

from sector_intel_config import (
    ALL_SECTOR_SLUGS,
    BENCHMARK_LEGACY,
    BENCHMARK_PRIMARY,
    CACHE_DIR,
    OUTPUT_DIR,
    SNAPSHOT_DIR,
    build_freshness_record,
    utc_now_iso,
)

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/csv,text/plain,*/*",
    "Referer": "https://www.nseindia.com/",
}


def _normalize_index_df(df: pd.DataFrame, dt: datetime) -> pd.DataFrame | None:
    df.columns = [str(c).strip() for c in df.columns]
    cols_upper = {c.upper(): c for c in df.columns}
    c_name = cols_upper.get("INDEX NAME") or cols_upper.get("INDEX") or cols_upper.get("SYMBOL")
    c_close = cols_upper.get("CLOSING INDEX VALUE") or cols_upper.get("CLOSE") or cols_upper.get("CLOSE_PRICE")
    if not c_name or not c_close:
        return None

    c_vol = cols_upper.get("TOTAL TRADED VOLUME") or cols_upper.get("VOLUME")
    out = pd.DataFrame({
        "Index Name": df[c_name].astype(str).str.strip().str.upper(),
        "DATE": dt.strftime("%Y-%m-%d"),
        "Closing Index Value": pd.to_numeric(
            df[c_close].astype(str).str.replace(",", "").str.strip(), errors="coerce"
        ),
    })
    if c_vol:
        out["Volume"] = pd.to_numeric(
            df[c_vol].astype(str).str.replace(",", "").str.strip(), errors="coerce"
        )
    else:
        out["Volume"] = pd.NA

    out = out.dropna(subset=["Index Name", "Closing Index Value"])
    out = out[out["Closing Index Value"] > 0]
    return out if not out.empty else None


def fetch_single_index_bhavcopy(dt: datetime, force_refresh: bool = False) -> pd.DataFrame | None:
    date_str = dt.strftime("%d%m%Y")
    cache_path = os.path.join(CACHE_DIR, f"ind_{date_str}.csv")

    if not force_refresh and os.path.exists(cache_path):
        try:
            cached = pd.read_csv(cache_path)
            norm = _normalize_index_df(cached, dt)
            if norm is not None:
                return norm
        except Exception:
            pass

    url = f"https://nsearchives.nseindia.com/content/indices/ind_close_all_{date_str}.csv"
    for _ in range(2):
        try:
            time.sleep(0.12)
            resp = requests.get(url, headers=NSE_HEADERS, timeout=15)
            if resp.status_code == 200 and "Index Name" in resp.text[:400]:
                raw = pd.read_csv(io.StringIO(resp.text))
                clean = _normalize_index_df(raw, dt)
                if clean is not None:
                    clean.to_csv(cache_path, index=False)
                    return clean
            elif resp.status_code == 404:
                break
        except Exception:
            time.sleep(0.35)
    return None


def fetch_incremental_index_history(lookback_days: int = 420) -> tuple[pd.DataFrame, dict]:
    """Fetches NSE index history incrementally using local cache + NSE bhavcopy."""
    today = datetime.now()
    weekday_dates = [
        today - timedelta(days=i)
        for i in range(lookback_days)
        if (today - timedelta(days=i)).weekday() < 5
    ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch_single_index_bhavcopy, weekday_dates))

    valid_dfs = [df for df in results if df is not None and not df.empty]
    if not valid_dfs:
        freshness = build_freshness_record(
            "NSE India Index Bhavcopy",
            None,
            notes="No index bhavcopy files could be loaded or fetched",
        )
        return pd.DataFrame(), freshness

    combined = pd.concat(valid_dfs, ignore_index=True).drop_duplicates(["Index Name", "DATE"])
    pivot_close = (
        combined.pivot(index="DATE", columns="Index Name", values="Closing Index Value")
        .sort_index()
        .ffill(limit=2)
    )
    latest_date = str(pivot_close.index.max())[:10]
    freshness = build_freshness_record(
        "NSE India Index Bhavcopy",
        latest_date,
        stale_after_days=4,
        notes=f"{len(valid_dfs)} trading-day files | {len(pivot_close.columns)} indices",
    )
    return pivot_close, freshness


def fetch_sector_constituents_and_weights(max_age_days: int = 7) -> tuple[dict, dict]:
    """Fetches constituent symbols and weights (where published) for NSE sectoral slugs."""
    out_path = os.path.join(CACHE_DIR, "sector_constituents_detail.json")
    legacy_sym_map_path = os.path.join(CACHE_DIR, "symbol_sectors.json")

    if os.path.exists(out_path):
        age_days = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(out_path))).days
        if age_days < max_age_days:
            try:
                with open(out_path, "r") as f:
                    cached = json.load(f)
                freshness = build_freshness_record(
                    "NSE India Index Constituent CSVs",
                    cached.get("fetched_date"),
                    stale_after_days=max_age_days,
                    notes=f"Cached ({age_days}d old)",
                )
                return cached.get("sectors", {}), freshness
            except Exception:
                pass

    def _fetch_one(item: tuple[str, str]) -> tuple[str, list[dict]]:
        sec_name, slug = item
        url = f"https://nsearchives.nseindia.com/content/indices/ind_{slug}.csv"
        try:
            time.sleep(0.12)
            resp = requests.get(url, headers=NSE_HEADERS, timeout=12)
            if resp.status_code == 200 and "Symbol" in resp.text[:300]:
                df = pd.read_csv(io.StringIO(resp.text))
                df.columns = [str(c).strip() for c in df.columns]
                cols_up = {c.upper(): c for c in df.columns}
                sym_col = cols_up.get("SYMBOL")
                wt_col = cols_up.get("WEIGHTAGE") or cols_up.get("WEIGHT (%)") or cols_up.get("WEIGHT")
                if not sym_col:
                    return sec_name, []

                constituents = []
                for _, r in df.iterrows():
                    sym = str(r.get(sym_col, "")).strip().upper()
                    if not sym or sym == "NAN":
                        continue
                    wt_val = None
                    if wt_col:
                        parsed_wt = pd.to_numeric(str(r.get(wt_col, "")).replace("%", "").strip(), errors="coerce")
                        if pd.notna(parsed_wt):
                            wt_val = round(float(parsed_wt), 4)
                    constituents.append({"symbol": sym, "weight_pct": wt_val})
                return sec_name, constituents
        except Exception:
            pass
        return sec_name, []

    with ThreadPoolExecutor(max_workers=4) as pool:
        pairs = list(pool.map(_fetch_one, ALL_SECTOR_SLUGS.items()))

    sectors_detail = {}
    legacy_map = {}
    populated_count = 0

    for sec_name, items in pairs:
        has_weights = any(x["weight_pct"] is not None for x in items)
        if items:
            populated_count += 1
        sectors_detail[sec_name] = {
            "constituent_count": len(items),
            "has_explicit_weights": has_weights,
            "constituents": items,
        }
        for x in items:
            legacy_map.setdefault(x["symbol"], []).append(sec_name)

    today_str = datetime.now().strftime("%Y-%m-%d")
    payload = {
        "fetched_at_utc": utc_now_iso(),
        "fetched_date": today_str,
        "sectors": sectors_detail,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    if legacy_map:
        with open(legacy_sym_map_path, "w") as f:
            json.dump(legacy_map, f)

    freshness = build_freshness_record(
        "NSE India Index Constituent CSVs",
        today_str if populated_count > 0 else None,
        stale_after_days=max_age_days,
        notes=f"{populated_count}/{len(ALL_SECTOR_SLUGS)} sector lists populated",
    )
    return sectors_detail, freshness


def save_point_in_time_snapshot(pivot_close: pd.DataFrame, latest_date: str) -> str:
    """Stores a point-in-time index close snapshot for non-lookahead historical validation."""
    snap_dir = os.path.join(SNAPSHOT_DIR, latest_date)
    os.makedirs(snap_dir, exist_ok=True)
    snap_file = os.path.join(snap_dir, "index_closes.parquet")
    try:
        pivot_close.to_parquet(snap_file)
    except Exception:
        snap_file = os.path.join(snap_dir, "index_closes.csv")
        pivot_close.to_csv(snap_file)
    return snap_file


def build_phase1_health_report(pivot_close: pd.DataFrame, index_freshness: dict, const_freshness: dict) -> dict:
    cols = set(pivot_close.columns) if not pivot_close.empty else set()
    tracked_sectors = list(ALL_SECTOR_SLUGS.keys())
    available_sectors = [s for s in tracked_sectors if s in cols]
    missing_sectors = [s for s in tracked_sectors if s not in cols]

    report = {
        "generated_at_utc": utc_now_iso(),
        "latest_index_date": str(pivot_close.index.max())[:10] if not pivot_close.empty else None,
        "trading_days_available": int(len(pivot_close)),
        "benchmarks": {
            BENCHMARK_PRIMARY: BENCHMARK_PRIMARY in cols,
            BENCHMARK_LEGACY: BENCHMARK_LEGACY in cols,
        },
        "sector_coverage": {
            "tracked_count": len(tracked_sectors),
            "available_count": len(available_sectors),
            "coverage_pct": round((len(available_sectors) / len(tracked_sectors)) * 100.0, 1) if tracked_sectors else 0.0,
            "missing_sectors": missing_sectors,
        },
        "data_freshness": {
            "nse_indices": index_freshness,
            "nse_constituents": const_freshness,
        },
    }

    health_path = os.path.join(OUTPUT_DIR, "sector_data_health.json")
    with open(health_path, "w") as f:
        json.dump(report, f, indent=2)
    return report


def run_phase1_data_layer():
    pivot_close, idx_fresh = fetch_incremental_index_history(lookback_days=420)
    if pivot_close.empty:
        raise RuntimeError("Phase 1 failed: No NSE index close data available.")

    latest_date = str(pivot_close.index.max())[:10]
    save_point_in_time_snapshot(pivot_close, latest_date)
    _, const_fresh = fetch_sector_constituents_and_weights()
    report = build_phase1_health_report(pivot_close, idx_fresh, const_fresh)
    print(
        f"[Phase 1 OK] Date: {latest_date} | Days: {report['trading_days_available']} | "
        f"Sectors: {report['sector_coverage']['available_count']}/{report['sector_coverage']['tracked_count']} | "
        f"NIFTY 500 present: {report['benchmarks'][BENCHMARK_PRIMARY]}"
    )
    return pivot_close, report


if __name__ == "__main__":
    run_phase1_data_layer()
