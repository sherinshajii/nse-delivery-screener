import io
import json
import os
import time
from typing import Any

import pandas as pd
import requests
import yfinance as yf

from sector_intel_config import (
    ALL_SECTOR_SLUGS,
    BENCHMARK_LEGACY,
    BENCHMARK_PRIMARY,
    CACHE_DIR,
    CONSTITUENT_COVERAGE_THRESHOLDS,
    FRESHNESS_THRESHOLDS_DAYS,
    INDEX_CACHE_DIR,
    NSE_ARCHIVE_CSV_SLUGS,
    OUTPUT_DIR,
    SECTOR_ONLY_KEYS,
    build_freshness_record,
    utc_now_iso,
)

INDEX_HISTORY_CACHE_PARQUET = os.path.join(CACHE_DIR, "sector_index_history.parquet")
INDEX_HISTORY_CACHE_CSV = os.path.join(CACHE_DIR, "sector_index_history.csv")
CONSTITUENTS_CACHE_JSON = os.path.join(INDEX_CACHE_DIR, "sector_constituents.json")
CONSTITUENT_HISTORY_JSON = os.path.join(INDEX_CACHE_DIR, "constituent_history.json")
CONSTITUENT_OHLCV_CSV = os.path.join(CACHE_DIR, "constituent_daily_close.csv")


def _parse_nse_date_safe(raw_val: Any) -> pd.Timestamp | None:
    """Safely parses NSE timestamps ('27-Nov-2026 15:30:00' or '2026-11-27') and rejects malformed years."""
    if raw_val is None:
        return None
    txt = str(raw_val).strip()
    if not txt:
        return None
    date_part = txt.split()[0] if " " in txt else txt
    dt = pd.to_datetime(date_part, dayfirst=True, errors="coerce")
    if pd.isna(dt):
        dt = pd.to_datetime(txt, errors="coerce")
    if pd.isna(dt) or int(dt.year) < 2000 or int(dt.year) > 2100:
        return None
    return pd.Timestamp(dt).tz_localize(None).normalize()


def _nse_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    })
    try:
        s.get("https://www.nseindia.com", timeout=8)
    except Exception:
        pass
    return s


def _fetch_nse_archive_csv_constituents(session: requests.Session, sector_name: str) -> list[str]:
    """Fallback constituent loader using official NSE index CSV files."""
    slug = NSE_ARCHIVE_CSV_SLUGS.get(sector_name)
    if not slug:
        return []
    url = f"https://nsearchives.nseindia.com/content/indices/{slug}.csv"
    try:
        resp = session.get(url, timeout=12)
        if resp.status_code != 200 or not resp.text.strip():
            return []
        df = pd.read_csv(io.StringIO(resp.text))
        col_candidates = [c for c in df.columns if str(c).strip().upper() in ("SYMBOL", "TICKER")]
        if not col_candidates:
            return []
        symbols = (
            df[col_candidates[0]]
            .dropna()
            .astype(str)
            .str.strip()
            .str.upper()
            .tolist()
        )
        return [sym for sym in dict.fromkeys(symbols) if sym and sym != "SYMBOL"]
    except Exception:
        return []


def _read_cached_index_history() -> pd.DataFrame:
    if os.path.exists(INDEX_HISTORY_CACHE_PARQUET):
        try:
            df = pd.read_parquet(INDEX_HISTORY_CACHE_PARQUET)
            if not df.empty:
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                df = df.dropna(subset=["Date"])
                df = df[(df["Date"].dt.year >= 2000) & (df["Date"].dt.year <= 2100)]
                return df
        except Exception:
            pass
    if os.path.exists(INDEX_HISTORY_CACHE_CSV):
        try:
            df = pd.read_csv(INDEX_HISTORY_CACHE_CSV)
            if not df.empty:
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                df = df.dropna(subset=["Date"])
                df = df[(df["Date"].dt.year >= 2000) & (df["Date"].dt.year <= 2100)]
                return df
        except Exception:
            pass
    return pd.DataFrame(columns=["Date", "Index_Name", "Close", "Source"])


def _write_cached_index_history(df: pd.DataFrame) -> None:
    if df.empty:
        return
    clean = df.copy()
    clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce")
    clean = clean.dropna(subset=["Date"])
    clean = clean[(clean["Date"].dt.year >= 2000) & (clean["Date"].dt.year <= 2100)]
    if clean.empty:
        return
    clean = clean.sort_values(["Date", "Index_Name"]).drop_duplicates(subset=["Date", "Index_Name"], keep="last")
    try:
        clean.to_parquet(INDEX_HISTORY_CACHE_PARQUET, index=False)
    except Exception:
        pass
    clean.to_csv(INDEX_HISTORY_CACHE_CSV, index=False)


def _load_existing_sector_results_history() -> pd.DataFrame:
    """Converts prior docs/sector_results.json / index_cache snapshots into long index history."""
    records: list[dict[str, Any]] = []
    sec_json_path = os.path.join(OUTPUT_DIR, "sector_results.json")
    if os.path.exists(sec_json_path):
        try:
            with open(sec_json_path, "r") as f:
                data = json.load(f)
            dt_parsed = _parse_nse_date_safe(data.get("scan_date"))
            if dt_parsed is not None:
                for row in data.get("rrg_finding", []):
                    name = row.get("index_name")
                    close_val = row.get("close")
                    if name and close_val is not None:
                        records.append({
                            "Date": dt_parsed,
                            "Index_Name": str(name).strip().upper(),
                            "Close": float(close_val),
                            "Source": "NSE_SECTOR_RESULTS_JSON",
                        })
        except Exception:
            pass

    if os.path.isdir(INDEX_CACHE_DIR):
        for fname in sorted(os.listdir(INDEX_CACHE_DIR)):
            if fname.endswith(".json") and fname not in ("sector_constituents.json", "constituent_history.json"):
                fpath = os.path.join(INDEX_CACHE_DIR, fname)
                try:
                    with open(fpath, "r") as f:
                        snap = json.load(f)
                    if isinstance(snap, dict):
                        dt_parsed = _parse_nse_date_safe(snap.get("date") or fname.replace(".json", ""))
                        if dt_parsed is not None:
                            for k, v in snap.items():
                                if k != "date" and isinstance(v, (int, float)):
                                    records.append({
                                        "Date": dt_parsed,
                                        "Index_Name": str(k).strip().upper(),
                                        "Close": float(v),
                                        "Source": "INDEX_CACHE_SNAPSHOT",
                                    })
                except Exception:
                    pass

    if not records:
        return pd.DataFrame(columns=["Date", "Index_Name", "Close", "Source"])
    return pd.DataFrame(records).dropna(subset=["Date", "Close"])


def _fetch_nse_live_index_snapshot(session: requests.Session) -> pd.DataFrame:
    """Fetches current NSE all-indices snapshot with validated YYYY-MM-DD dates."""
    rows: list[dict[str, Any]] = []
    try:
        resp = session.get("https://www.nseindia.com/api/allIndices", timeout=12)
        if resp.status_code == 200:
            payload = resp.json()
            dt_parsed = _parse_nse_date_safe(payload.get("timestamp"))
            if dt_parsed is None:
                dt_parsed = pd.Timestamp.utcnow().tz_localize(None).normalize()
            for item in payload.get("data", []):
                idx_name = str(item.get("index") or item.get("indexName") or "").strip().upper()
                last_val = item.get("last")
                if idx_name in ALL_SECTOR_SLUGS and last_val is not None:
                    rows.append({
                        "Date": dt_parsed,
                        "Index_Name": idx_name,
                        "Close": float(last_val),
                        "Source": "NSE_ALL_INDICES_API",
                    })
    except Exception:
        pass
    return pd.DataFrame(rows)


def _fetch_nse_index_bhavcopy_history(session: requests.Session, max_days: int = 320) -> pd.DataFrame:
    """Backfills official daily NSE Index Bhavcopy CSVs (ind_close_all_DDMMYYYY.csv) into history cache."""
    rows: list[dict[str, Any]] = []
    end_dt = pd.Timestamp.utcnow().tz_localize(None).normalize()
    bdays = pd.bdate_range(end=end_dt, periods=max_days)
    for dt in bdays:
        ddmmyyyy = dt.strftime("%d%m%Y")
        url = f"https://nsearchives.nseindia.com/content/indices/ind_close_all_{ddmmyyyy}.csv"
        try:
            resp = session.get(url, timeout=8)
            if resp.status_code != 200 or "Index Name" not in resp.text:
                continue
            df = pd.read_csv(io.StringIO(resp.text))
            df.columns = [str(c).strip() for c in df.columns]
            if "Index Name" not in df.columns or "Closing Index Value" not in df.columns:
                continue
            for _, r in df.iterrows():
                idx_name = str(r["Index Name"]).strip().upper()
                if idx_name in ALL_SECTOR_SLUGS:
                    val = pd.to_numeric(r["Closing Index Value"], errors="coerce")
                    if pd.notna(val) and float(val) > 0:
                        rows.append({
                            "Date": pd.Timestamp(dt).tz_localize(None).normalize(),
                            "Index_Name": idx_name,
                            "Close": float(val),
                            "Source": "NSE_INDEX_BHAVCOPY",
                        })
        except Exception:
            continue
    return pd.DataFrame(rows)


def fetch_incremental_index_history(lookback_days: int = 600) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Returns (pivot_close_df, health_summary) using cached history + NSE Bhavcopy & live snapshot updates.
    Never overwrites valid cached history with empty frames on transient network issues.
    """
    cached = _read_cached_index_history()
    legacy_hist = _load_existing_sector_results_history()
    combined = pd.concat([cached, legacy_hist], ignore_index=True)

    if not combined.empty:
        combined["Date"] = pd.to_datetime(combined["Date"], errors="coerce")
        combined = combined.dropna(subset=["Date"])
        combined = combined[(combined["Date"].dt.year >= 2000) & (combined["Date"].dt.year <= 2100)]

    session = _nse_session()
    existing_dates = set(combined["Date"].dt.strftime("%Y-%m-%d").unique()) if not combined.empty else set()
    if len(existing_dates) < 260:
        bhav_df = _fetch_nse_index_bhavcopy_history(session, max_days=320)
        if not bhav_df.empty:
            combined = pd.concat([combined, bhav_df], ignore_index=True)

    live_df = _fetch_nse_live_index_snapshot(session)
    if not live_df.empty:
        combined = pd.concat([combined, live_df], ignore_index=True)

    if not combined.empty:
        combined["Date"] = pd.to_datetime(combined["Date"], errors="coerce").dt.tz_localize(None)
        combined = combined.dropna(subset=["Date"])
        combined = combined[(combined["Date"].dt.year >= 2000) & (combined["Date"].dt.year <= 2100)]
        combined["Index_Name"] = combined["Index_Name"].astype(str).str.strip().str.upper()
        combined["Close"] = pd.to_numeric(combined["Close"], errors="coerce")
        combined = combined.dropna(subset=["Index_Name", "Close"])
        combined = combined[combined["Close"] > 0]
        combined = combined.sort_values(["Date", "Index_Name"]).drop_duplicates(subset=["Date", "Index_Name"], keep="last")
        _write_cached_index_history(combined)

    if combined.empty:
        return pd.DataFrame(), {
            "rows": 0,
            "trading_days": 0,
            "last_date": None,
            "indices_present": [],
            "sectors_present_count": 0,
            "sectors_expected_count": len(SECTOR_ONLY_KEYS),
            "nifty_500_present": False,
            "nifty_50_present": False,
        }

    pivot = combined.pivot(index="Date", columns="Index_Name", values="Close").sort_index()
    if lookback_days > 0 and len(pivot) > lookback_days:
        pivot = pivot.iloc[-lookback_days:]

    present_cols = set(pivot.columns)
    sectors_present = [k for k in SECTOR_ONLY_KEYS if k in present_cols]

    info = {
        "rows": int(len(combined)),
        "trading_days": int(len(pivot)),
        "last_date": str(pivot.index.max())[:10],
        "indices_present": sorted(list(present_cols)),
        "sectors_present_count": len(sectors_present),
        "sectors_expected_count": len(SECTOR_ONLY_KEYS),
        "nifty_500_present": BENCHMARK_PRIMARY in present_cols,
        "nifty_50_present": BENCHMARK_LEGACY in present_cols,
    }
    return pivot, info


def _update_constituent_history_log(constituents_map: dict[str, list[str]], as_of_date: str) -> dict[str, Any]:
    """
    Tracks constituent additions, removals, and effective dates when historical records exist.
    Explicitly notes when point-in-time historical constituent archives are limited to observed snapshots.
    """
    history_payload: dict[str, Any] = {
        "updated_at_utc": utc_now_iso(),
        "historical_point_in_time_note": (
            "Tracks observed constituent snapshots and symbol additions/removals from recorded runs; "
            "full historical index reconstitution archives prior to recorded snapshots may be incomplete "
            "(survivorship limitation applies if older periods use current constituents)."
        ),
        "sectors": {},
    }
    if os.path.exists(CONSTITUENT_HISTORY_JSON):
        try:
            with open(CONSTITUENT_HISTORY_JSON, "r") as f:
                existing = json.load(f)
            if isinstance(existing, dict) and isinstance(existing.get("sectors"), dict):
                history_payload["sectors"] = existing["sectors"]
        except Exception:
            pass

    for sec, syms in constituents_map.items():
        clean_syms = sorted(list({str(s).strip().upper() for s in syms if str(s).strip()}))
        sec_hist = history_payload["sectors"].get(sec) or {
            "snapshots": [],
            "changes": [],
        }
        snaps = sec_hist.get("snapshots", [])
        prev_set = set(snaps[-1]["constituents"]) if snaps else None

        if prev_set is not None:
            curr_set = set(clean_syms)
            added = sorted(list(curr_set - prev_set))
            removed = sorted(list(prev_set - curr_set))
            if added or removed:
                sec_hist.setdefault("changes", []).append({
                    "effective_date": as_of_date,
                    "added": added,
                    "removed": removed,
                    "weights_available": False,
                })

        if not snaps or snaps[-1].get("constituents") != clean_syms:
            snaps.append({
                "as_of_date": as_of_date,
                "count": len(clean_syms),
                "constituents": clean_syms,
                "weights_available": False,
            })
            sec_hist["snapshots"] = snaps[-30:]

        history_payload["sectors"][sec] = sec_hist

    with open(CONSTITUENT_HISTORY_JSON, "w") as f:
        json.dump(history_payload, f, indent=2)

    return history_payload


def load_sector_constituents(refresh_missing_via_archive: bool = True) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """
    Loads sector constituent lists and reports constituent coverage separately from index coverage.
    Attempts NSE archive CSV fallback for sectors missing constituents in cache.
    """
    constituents: dict[str, list[str]] = {k: [] for k in ALL_SECTOR_SLUGS.keys()}
    if os.path.exists(CONSTITUENTS_CACHE_JSON):
        try:
            with open(CONSTITUENTS_CACHE_JSON, "r") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                for k, v in raw.items():
                    key_up = str(k).strip().upper()
                    if key_up in constituents and isinstance(v, list):
                        constituents[key_up] = [str(x).strip().upper() for x in v if str(x).strip()]
        except Exception:
            pass

    archive_backfilled = 0
    if refresh_missing_via_archive:
        missing_targets = [sec for sec, syms in constituents.items() if len(syms) == 0 and sec in NSE_ARCHIVE_CSV_SLUGS]
        if missing_targets:
            session = _nse_session()
            for sec in missing_targets:
                fetched = _fetch_nse_archive_csv_constituents(session, sec)
                if fetched:
                    constituents[sec] = fetched
                    archive_backfilled += 1
                time.sleep(0.15)

    with open(CONSTITUENTS_CACHE_JSON, "w") as f:
        json.dump(constituents, f, indent=2)

    as_of_date = utc_now_iso()[:10]
    _update_constituent_history_log(constituents, as_of_date)

    sector_keys = SECTOR_ONLY_KEYS
    populated_sectors = [sec for sec in sector_keys if len(constituents.get(sec, [])) > 0]
    missing_constituent_sectors = [sec for sec in sector_keys if len(constituents.get(sec, [])) == 0]

    min_cov = float(CONSTITUENT_COVERAGE_THRESHOLDS["min_valid_coverage_pct"])
    min_cnt = int(CONSTITUENT_COVERAGE_THRESHOLDS["min_constituents_for_breadth"])
    per_sector_cov = {}
    sufficient_breadth_sectors = []
    insufficient_breadth_sectors = []

    for sec in sector_keys:
        cnt = len(constituents.get(sec, []))
        denom = max(cnt, min_cnt) if cnt > 0 else min_cnt
        cov_pct = round((cnt / denom) * 100.0, 1) if cnt > 0 else 0.0
        has_enough = cnt >= min_cnt and cov_pct >= min_cov
        per_sector_cov[sec] = {
            "constituents_available": cnt,
            "constituents_expected_min": min_cnt,
            "coverage_pct": cov_pct,
            "has_sufficient_constituents": has_enough,
            "status": "OK" if has_enough else "INSUFFICIENT DATA",
        }
        if has_enough:
            sufficient_breadth_sectors.append(sec)
        else:
            insufficient_breadth_sectors.append(sec)

    summary = {
        "sectors_with_constituents": len(populated_sectors),
        "sectors_total": len(sector_keys),
        "constituent_list_coverage_pct": round((len(populated_sectors) / max(len(sector_keys), 1)) * 100.0, 1),
        "archive_csv_backfilled_count": archive_backfilled,
        "populated_sectors": populated_sectors,
        "missing_constituent_sectors": missing_constituent_sectors,
        "sufficient_breadth_sectors_count": len(sufficient_breadth_sectors),
        "insufficient_breadth_sectors": insufficient_breadth_sectors,
        "per_sector": per_sector_cov,
    }
    return constituents, summary


def fetch_and_cache_constituent_closes(
    constituents: dict[str, list[str]],
    lookback_period: str = "1y",
    max_symbols: int = 350,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Fetches and caches daily close prices for constituent NSE symbols via yfinance (.NS).
    Returns (close_df, fetch_meta) without fabricating prices for missing symbols.
    """
    unique_syms: list[str] = []
    for sec in SECTOR_ONLY_KEYS:
        for sym in constituents.get(sec, []):
            s_clean = str(sym).strip().upper()
            if s_clean and s_clean not in unique_syms:
                unique_syms.append(s_clean)

    target_syms = unique_syms[:max_symbols]
    cached_df = pd.DataFrame()
    if os.path.exists(CONSTITUENT_OHLCV_CSV):
        try:
            cached_df = pd.read_csv(CONSTITUENT_OHLCV_CSV, index_col=0)
            cached_df.index = pd.to_datetime(cached_df.index, errors="coerce")
            cached_df = cached_df[cached_df.index.notna()]
        except Exception:
            cached_df = pd.DataFrame()

    if not target_syms:
        return cached_df, {
            "requested_symbols": 0,
            "available_symbols": int(len(cached_df.columns)) if not cached_df.empty else 0,
            "last_date": str(cached_df.index.max())[:10] if not cached_df.empty else None,
        }

    yf_tickers = [f"{s}.NS" for s in target_syms]
    downloaded_map: dict[str, pd.Series] = {}

    chunk_size = 75
    for i in range(0, len(yf_tickers), chunk_size):
        chunk = yf_tickers[i : i + chunk_size]
        try:
            data = yf.download(
                tickers=" ".join(chunk),
                period=lookback_period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if data is None or data.empty:
                continue
            if isinstance(data.columns, pd.MultiIndex):
                close_block = data["Close"] if "Close" in data.columns.get_level_values(0) else data.iloc[:, 0]
                if isinstance(close_block, pd.DataFrame):
                    for col in close_block.columns:
                        base_sym = str(col).replace(".NS", "").strip().upper()
                        ser = close_block[col].dropna()
                        if len(ser) > 0:
                            downloaded_map[base_sym] = ser
            else:
                if "Close" in data.columns and len(chunk) == 1:
                    base_sym = chunk[0].replace(".NS", "").strip().upper()
                    ser = data["Close"].dropna()
                    if len(ser) > 0:
                        downloaded_map[base_sym] = ser
        except Exception:
            continue

    if downloaded_map:
        new_df = pd.DataFrame(downloaded_map)
        new_df.index = pd.to_datetime(new_df.index, errors="coerce").tz_localize(None)
        if not cached_df.empty:
            cached_df.index = pd.to_datetime(cached_df.index, errors="coerce").tz_localize(None)
            merged = pd.concat([cached_df, new_df], axis=0)
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        else:
            merged = new_df.sort_index()
        merged.to_csv(CONSTITUENT_OHLCV_CSV)
        cached_df = merged

    available_syms = [s for s in target_syms if (not cached_df.empty and s in cached_df.columns)]
    return cached_df, {
        "requested_symbols": len(target_syms),
        "available_symbols": len(available_syms),
        "missing_price_symbols_count": max(0, len(target_syms) - len(available_syms)),
        "last_date": str(cached_df.index.max())[:10] if not cached_df.empty else None,
    }


def save_point_in_time_snapshot(pivot_close: pd.DataFrame) -> str | None:
    if pivot_close.empty:
        return None
    latest_dt = pivot_close.index.max()
    if pd.isna(latest_dt) or int(latest_dt.year) < 2000:
        return None
    latest_date = str(latest_dt)[:10]
    snap_path = os.path.join(INDEX_CACHE_DIR, f"{latest_date}.json")
    row_series = pivot_close.iloc[-1].dropna()
    payload = {"date": latest_date}
    for col, val in row_series.items():
        if float(val) > 0:
            payload[str(col)] = round(float(val), 4)
    with open(snap_path, "w") as f:
        json.dump(payload, f, indent=2)
    return snap_path


def run_data_foundation(fetch_constituent_prices: bool = True) -> dict[str, Any]:
    """
    Executes Phase 1 data foundation and writes docs/sector_data_health.json.
    Explicitly separates index coverage from constituent coverage and reports missing data.
    """
    pivot_close, idx_info = fetch_incremental_index_history(lookback_days=600)
    save_point_in_time_snapshot(pivot_close)

    constituents, const_summary = load_sector_constituents(refresh_missing_via_archive=True)
    const_ohlcv, const_price_meta = (
        fetch_and_cache_constituent_closes(constituents, lookback_period="1y")
        if fetch_constituent_prices
        else (pd.DataFrame(), {"requested_symbols": 0, "available_symbols": 0, "last_date": None})
    )

    idx_fresh = build_freshness_record(
        "NSE Official Indices & Cached History",
        idx_info.get("last_date"),
        stale_after_days=int(FRESHNESS_THRESHOLDS_DAYS["index_max_age_days"]),
        notes=(
            f"Index series coverage: {idx_info.get('sectors_present_count', 0)}/{idx_info.get('sectors_expected_count', 38)} sectors "
            f"(separate from constituent coverage: {const_summary.get('sectors_with_constituents', 0)}/{const_summary.get('sectors_total', 38)})."
        ),
    )

    const_fresh = build_freshness_record(
        "NSE Constituent Lists & Daily Stock Closes",
        const_price_meta.get("last_date") or idx_info.get("last_date"),
        stale_after_days=int(FRESHNESS_THRESHOLDS_DAYS["constituent_max_age_days"]),
        notes=(
            f"Constituent lists populated: {const_summary.get('sectors_with_constituents', 0)}/{const_summary.get('sectors_total', 38)} sectors; "
            f"stock close series cached: {const_price_meta.get('available_symbols', 0)}/{const_price_meta.get('requested_symbols', 0)}."
        ),
    )

    health_report = {
        "module": "SECTOR_DATA_FOUNDATION_HEALTH",
        "generated_at_utc": utc_now_iso(),
        "as_of_date": idx_info.get("last_date"),
        "coverage_distinction_notice": (
            "Index price coverage (e.g. 38/38 sectors) measures index-level closes only and is NOT equivalent "
            "to constituent-level coverage or breadth readiness."
        ),
        "index_coverage": {
            "trading_days": idx_info.get("trading_days", 0),
            "sectors_present": idx_info.get("sectors_present_count", 0),
            "sectors_expected": idx_info.get("sectors_expected_count", len(SECTOR_ONLY_KEYS)),
            "nifty_500_present": idx_info.get("nifty_500_present", False),
            "nifty_50_present": idx_info.get("nifty_50_present", False),
            "last_data_date": idx_info.get("last_date"),
        },
        "constituent_coverage": {
            "sectors_with_constituents": const_summary.get("sectors_with_constituents", 0),
            "sectors_total": const_summary.get("sectors_total", len(SECTOR_ONLY_KEYS)),
            "constituent_list_coverage_pct": const_summary.get("constituent_list_coverage_pct", 0.0),
            "sufficient_breadth_sectors_count": const_summary.get("sufficient_breadth_sectors_count", 0),
            "insufficient_breadth_sectors": const_summary.get("insufficient_breadth_sectors", []),
            "archive_csv_backfilled_count": const_summary.get("archive_csv_backfilled_count", 0),
            "stock_ohlcv_symbols_available": const_price_meta.get("available_symbols", 0),
            "stock_ohlcv_symbols_requested": const_price_meta.get("requested_symbols", 0),
            "stock_ohlcv_last_date": const_price_meta.get("last_date"),
            "per_sector": const_summary.get("per_sector", {}),
        },
        "data_freshness": {
            "nse_indices": idx_fresh,
            "constituents_and_prices": const_fresh,
        },
        "missing_data_flags": [
            f"Missing constituent list for {sec}" for sec in const_summary.get("missing_constituent_sectors", [])
        ],
    }

    out_path = os.path.join(OUTPUT_DIR, "sector_data_health.json")
    with open(out_path, "w") as f:
        json.dump(health_report, f, indent=2)

    print(
        f"[Phase 1 OK] Date: {idx_info.get('last_date')} | Days: {idx_info.get('trading_days')} | "
        f"Index Sectors: {idx_info.get('sectors_present_count')}/{idx_info.get('sectors_expected_count')} | "
        f"Constituent Sectors: {const_summary.get('sectors_with_constituents')}/{const_summary.get('sectors_total')} | "
        f"Nifty 500: {idx_info.get('nifty_500_present')}"
    )
    return health_report


if __name__ == "__main__":
    run_data_foundation(fetch_constituent_prices=True)
