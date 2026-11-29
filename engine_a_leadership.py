import json
import os
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from sector_intel_config import (
    BENCHMARK_LEGACY,
    BENCHMARK_PRIMARY,
    CACHE_DIR,
    CONSTITUENT_COVERAGE_THRESHOLDS,
    ENGINE_A_WEIGHTS,
    FRESHNESS_THRESHOLDS_DAYS,
    OUTPUT_DIR,
    RETURN_HORIZONS_DAYS,
    RRG_CONFIG,
    RRG_WINDOWS_WEEKS,
    SECTOR_ONLY_KEYS,
    build_freshness_record,
    utc_now_iso,
)
from sector_data_layer import (
    CONSTITUENT_OHLCV_CSV,
    fetch_incremental_index_history,
    load_sector_constituents,
)

FII_DII_CACHE_JSON = os.path.join(CACHE_DIR, "fii_dii_flows.json")
RBI_POLICY_CACHE_JSON = os.path.join(CACHE_DIR, "rbi_policy_state.json")


def _pct_return(series: pd.Series, lookback_days: int) -> float | None:
    s = series.dropna()
    if len(s) <= lookback_days:
        return None
    prev_val = float(s.iloc[-(lookback_days + 1)])
    curr_val = float(s.iloc[-1])
    if prev_val <= 0:
        return None
    return round(((curr_val / prev_val) - 1.0) * 100.0, 2)


def _rank_descending(values_by_sector: dict[str, float | None]) -> dict[str, int | None]:
    valid = [(k, float(v)) for k, v in values_by_sector.items() if v is not None and not np.isnan(v)]
    valid.sort(key=lambda x: x[1], reverse=True)
    ranks: dict[str, int | None] = {k: None for k in values_by_sector}
    for idx, (sec, _) in enumerate(valid, start=1):
        ranks[sec] = idx
    return ranks


def _compute_rrg_series(
    sec_series: pd.Series,
    bench_series: pd.Series,
    window_weeks: int,
    trail_weeks: int = 8,
) -> dict[str, Any]:
    """
    Computes JdK-style RS-Ratio and RS-Momentum on weekly close series
    with historical rotation trails and quadrant movement detection.
    """
    df = pd.DataFrame({"sec": sec_series, "bench": bench_series}).dropna()
    if len(df) < 30:
        return {
            "window_weeks": window_weeks,
            "status": "INSUFFICIENT_DATA",
            "rs_ratio": None,
            "rs_momentum": None,
            "quadrant": "INSUFFICIENT_DATA",
            "direction": "Unknown",
            "transition": "None",
            "trail": [],
        }

    weekly = df.resample("W-FRI").last().dropna()
    min_req = max(window_weeks * 2 + 4, trail_weeks + window_weeks + 2)
    if len(weekly) < min_req:
        return {
            "window_weeks": window_weeks,
            "status": "INSUFFICIENT_DATA",
            "rs_ratio": None,
            "rs_momentum": None,
            "quadrant": "INSUFFICIENT_DATA",
            "direction": "Unknown",
            "transition": "None",
            "trail": [],
        }

    rs = (weekly["sec"] / weekly["bench"]).replace([np.inf, -np.inf], np.nan).dropna()
    if len(rs) < min_req:
        return {
            "window_weeks": window_weeks,
            "status": "INSUFFICIENT_DATA",
            "rs_ratio": None,
            "rs_momentum": None,
            "quadrant": "INSUFFICIENT_DATA",
            "direction": "Unknown",
            "transition": "None",
            "trail": [],
        }

    rs_mean = rs.rolling(window=window_weeks, min_periods=max(4, window_weeks // 2)).mean()
    rs_std = rs.rolling(window=window_weeks, min_periods=max(4, window_weeks // 2)).std().replace(0, np.nan)
    rs_ratio = 100.0 + ((rs - rs_mean) / rs_std) * 10.0

    rs_mom_raw = rs_ratio.pct_change(periods=max(1, window_weeks // 2)) * 100.0 + 100.0
    rs_momentum = rs_mom_raw.rolling(window=3, min_periods=1).mean()

    valid_idx = rs_ratio.dropna().index.intersection(rs_momentum.dropna().index)
    if len(valid_idx) < 2:
        return {
            "window_weeks": window_weeks,
            "status": "INSUFFICIENT_DATA",
            "rs_ratio": None,
            "rs_momentum": None,
            "quadrant": "INSUFFICIENT_DATA",
            "direction": "Unknown",
            "transition": "None",
            "trail": [],
        }

    def _quad(r_val: float, m_val: float) -> str:
        if r_val >= 100.0 and m_val >= 100.0:
            return "Leading"
        if r_val >= 100.0 and m_val < 100.0:
            return "Weakening"
        if r_val < 100.0 and m_val >= 100.0:
            return "Improving"
        return "Lagging"

    trail_points: list[dict[str, Any]] = []
    for dt in valid_idx[-trail_weeks:]:
        rv = round(float(rs_ratio.loc[dt]), 2)
        mv = round(float(rs_momentum.loc[dt]), 2)
        trail_points.append({
            "week_ending": str(dt)[:10],
            "rs_ratio": rv,
            "rs_momentum": mv,
            "quadrant": _quad(rv, mv),
        })

    curr_pt = trail_points[-1]
    prev_pt = trail_points[-2]
    d_ratio = round(curr_pt["rs_ratio"] - prev_pt["rs_ratio"], 2)
    d_mom = round(curr_pt["rs_momentum"] - prev_pt["rs_momentum"], 2)

    if d_ratio > 0 and d_mom > 0:
        direction = "Advancing / Strengthening (Northeast)"
    elif d_ratio < 0 and d_mom > 0:
        direction = "Rotating Toward Leadership (Northwest)"
    elif d_ratio > 0 and d_mom < 0:
        direction = "Moderating / Topping (Southeast)"
    else:
        direction = "Pulling Back / Weakening (Southwest)"

    transition = (
        f"{prev_pt['quadrant']} -> {curr_pt['quadrant']}"
        if prev_pt["quadrant"] != curr_pt["quadrant"]
        else f"Stays {curr_pt['quadrant']}"
    )

    return {
        "window_weeks": window_weeks,
        "status": "OK",
        "rs_ratio": curr_pt["rs_ratio"],
        "rs_momentum": curr_pt["rs_momentum"],
        "rs_ratio_delta_1w": d_ratio,
        "rs_momentum_delta_1w": d_mom,
        "quadrant": curr_pt["quadrant"],
        "previous_quadrant": prev_pt["quadrant"],
        "transition": transition,
        "direction": direction,
        "trail": trail_points,
    }


def _fetch_roro_market_context(pivot_close: pd.DataFrame) -> dict[str, Any]:
    """
    Gathers RORO indicators (India VIX, Nifty 500, Nifty 50, DXY, US 10Y,
    Brent crude, Gold, USD/INR, FII/DII flows, and RBI rate stance) and classifies regime.
    """
    tickers = {
        "india_vix": "^INDIAVIX",
        "dxy": "DX-Y.NYB",
        "us_10y": "^TNX",
        "brent_crude": "BZ=F",
        "gold": "GC=F",
        "usd_inr": "INR=X",
    }
    latest_vals: dict[str, float | None] = {}
    chg_1m_vals: dict[str, float | None] = {}
    as_of_dates: dict[str, str | None] = {}

    if not pivot_close.empty:
        for key, col in [("nifty_500", BENCHMARK_PRIMARY), ("nifty_50", BENCHMARK_LEGACY)]:
            if col in pivot_close.columns:
                s = pivot_close[col].dropna()
                latest_vals[key] = round(float(s.iloc[-1]), 2) if len(s) > 0 else None
                chg_1m_vals[key] = _pct_return(s, 21)
                as_of_dates[key] = str(s.index.max())[:10] if len(s) > 0 else None

    for key, ysym in tickers.items():
        try:
            hist = yf.Ticker(ysym).history(period="3mo", interval="1d", auto_adjust=True)
            if hist is not None and not hist.empty and "Close" in hist.columns:
                s = hist["Close"].dropna()
                latest_vals[key] = round(float(s.iloc[-1]), 2) if len(s) > 0 else None
                chg_1m_vals[key] = _pct_return(s, 21)
                as_of_dates[key] = str(s.index.max())[:10] if len(s) > 0 else None
            else:
                latest_vals[key] = None
                chg_1m_vals[key] = None
                as_of_dates[key] = None
        except Exception:
            latest_vals[key] = None
            chg_1m_vals[key] = None
            as_of_dates[key] = None

    fii_dii_info: dict[str, Any] = {
        "scope": "MARKET_WIDE_CONTEXT_ONLY",
        "sector_level_flows_available": False,
        "fii_net_cr": None,
        "dii_net_cr": None,
        "as_of_date": None,
        "status": "MISSING",
    }
    if os.path.exists(FII_DII_CACHE_JSON):
        try:
            with open(FII_DII_CACHE_JSON, "r") as f:
                fii_dii_info.update(json.load(f))
                fii_dii_info["status"] = "CACHED" if fii_dii_info.get("fii_net_cr") is not None else "MISSING"
        except Exception:
            pass

    rbi_info: dict[str, Any] = {
        "repo_rate_pct": None,
        "policy_stance": "UNVERIFIED",
        "as_of_date": None,
        "status": "MISSING",
    }
    if os.path.exists(RBI_POLICY_CACHE_JSON):
        try:
            with open(RBI_POLICY_CACHE_JSON, "r") as f:
                rbi_info.update(json.load(f))
                rbi_info["status"] = "CACHED" if rbi_info.get("repo_rate_pct") is not None else "MISSING"
        except Exception:
            pass

    supporting: list[str] = []
    conflicting: list[str] = []
    risk_on_votes = 0
    risk_off_votes = 0

    n500_1m = chg_1m_vals.get("nifty_500")
    if n500_1m is not None:
        if n500_1m > 0:
            risk_on_votes += 1
            supporting.append(f"NIFTY 500 1M return positive ({n500_1m:+.2f}%).")
        else:
            risk_off_votes += 1
            conflicting.append(f"NIFTY 500 1M return negative ({n500_1m:+.2f}%).")

    vix_val = latest_vals.get("india_vix")
    if vix_val is not None:
        if vix_val < 15.0:
            risk_on_votes += 1
            supporting.append(f"India VIX subdued ({vix_val:.2f} < 15), indicating contained implied volatility.")
        elif vix_val > 20.0:
            risk_off_votes += 1
            conflicting.append(f"India VIX elevated ({vix_val:.2f} > 20), signaling heightened risk aversion.")
        else:
            supporting.append(f"India VIX moderate ({vix_val:.2f} in 15–20 band).")

    dxy_1m = chg_1m_vals.get("dxy")
    if dxy_1m is not None:
        if dxy_1m <= 0:
            risk_on_votes += 1
            supporting.append(f"US Dollar Index (DXY) non-surging over 1M ({dxy_1m:+.2f}%).")
        else:
            risk_off_votes += 1
            conflicting.append(f"US Dollar Index (DXY) rising over 1M ({dxy_1m:+.2f}%), a headwind for EM flows.")

    brent_1m = chg_1m_vals.get("brent_crude")
    if brent_1m is not None:
        if brent_1m > 8.0:
            risk_off_votes += 1
            conflicting.append(f"Brent crude up sharply over 1M ({brent_1m:+.2f}%), raising India import/inflation pressure.")
        else:
            supporting.append(f"Brent crude 1M move contained ({brent_1m:+.2f}%).")

    if fii_dii_info.get("fii_net_cr") is not None:
        if float(fii_dii_info["fii_net_cr"]) > 0:
            supporting.append(f"Market-wide FII net inflow: ₹{fii_dii_info['fii_net_cr']} Cr.")
        else:
            conflicting.append(f"Market-wide FII net outflow: ₹{fii_dii_info['fii_net_cr']} Cr.")

    if risk_on_votes > risk_off_votes + 1:
        regime = "Risk-On"
    elif risk_off_votes > risk_on_votes + 1:
        regime = "Risk-Off"
    else:
        regime = "Neutral"

    return {
        "regime": regime,
        "risk_on_votes": risk_on_votes,
        "risk_off_votes": risk_off_votes,
        "indicators": {
            "india_vix": {"latest": latest_vals.get("india_vix"), "chg_1m_pct": chg_1m_vals.get("india_vix"), "date": as_of_dates.get("india_vix")},
            "nifty_500": {"latest": latest_vals.get("nifty_500"), "chg_1m_pct": n500_1m, "date": as_of_dates.get("nifty_500")},
            "nifty_50": {"latest": latest_vals.get("nifty_50"), "chg_1m_pct": chg_1m_vals.get("nifty_50"), "date": as_of_dates.get("nifty_50")},
            "dxy": {"latest": latest_vals.get("dxy"), "chg_1m_pct": dxy_1m, "date": as_of_dates.get("dxy")},
            "us_10y_yield": {"latest": latest_vals.get("us_10y"), "chg_1m_pct": chg_1m_vals.get("us_10y"), "date": as_of_dates.get("us_10y")},
            "brent_crude": {"latest": latest_vals.get("brent_crude"), "chg_1m_pct": brent_1m, "date": as_of_dates.get("brent_crude")},
            "gold": {"latest": latest_vals.get("gold"), "chg_1m_pct": chg_1m_vals.get("gold"), "date": as_of_dates.get("gold")},
            "usd_inr": {"latest": latest_vals.get("usd_inr"), "chg_1m_pct": chg_1m_vals.get("usd_inr"), "date": as_of_dates.get("usd_inr")},
        },
        "fii_dii_context": fii_dii_info,
        "rbi_policy_context": rbi_info,
        "supporting_evidence": supporting,
        "conflicting_signals": conflicting,
        "regime_sensitivity_note": (
            "Different Indian sectors react differently to the same RORO regime; historical sector "
            "outperformance by market regime is computed per sector in the output rows below."
        ),
    }


def _compute_historical_regime_sensitivity(
    pivot_close: pd.DataFrame,
    sectors: list[str],
    bench_col: str | None,
    fwd_days: int = 21,
) -> dict[str, dict[str, Any]]:
    """
    Computes historical forward sector return and excess return vs benchmark
    conditioned on prior 21-day benchmark return regime (Risk-On vs Risk-Off/Weak).
    """
    result: dict[str, dict[str, Any]] = {
        s: {
            "risk_on_avg_fwd_1m_pct": None,
            "risk_on_excess_vs_bench_pct": None,
            "risk_off_avg_fwd_1m_pct": None,
            "risk_off_excess_vs_bench_pct": None,
            "sample_count": 0,
        }
        for s in sectors
    }
    if pivot_close.empty or not bench_col or bench_col not in pivot_close.columns:
        return result

    b_ser = pivot_close[bench_col].dropna()
    if len(b_ser) < 45:
        return result

    for sec in sectors:
        if sec not in pivot_close.columns:
            continue
        s_ser = pivot_close[sec].dropna()
        aligned = pd.DataFrame({"sec": s_ser, "bench": b_ser}).dropna()
        if len(aligned) < 45:
            continue

        ro_sec, ro_ex, rf_sec, rf_ex = [], [], [], []
        for idx in range(21, len(aligned) - fwd_days, 5):
            prior_b = (float(aligned["bench"].iloc[idx]) / float(aligned["bench"].iloc[idx - 21])) - 1.0
            fwd_s = ((float(aligned["sec"].iloc[idx + fwd_days]) / float(aligned["sec"].iloc[idx])) - 1.0) * 100.0
            fwd_b = ((float(aligned["bench"].iloc[idx + fwd_days]) / float(aligned["bench"].iloc[idx])) - 1.0) * 100.0
            excess = fwd_s - fwd_b
            if prior_b >= 0:
                ro_sec.append(fwd_s)
                ro_ex.append(excess)
            else:
                rf_sec.append(fwd_s)
                rf_ex.append(excess)

        result[sec] = {
            "risk_on_avg_fwd_1m_pct": round(float(np.mean(ro_sec)), 2) if ro_sec else None,
            "risk_on_excess_vs_bench_pct": round(float(np.mean(ro_ex)), 2) if ro_ex else None,
            "risk_off_avg_fwd_1m_pct": round(float(np.mean(rf_sec)), 2) if rf_sec else None,
            "risk_off_excess_vs_bench_pct": round(float(np.mean(rf_ex)), 2) if rf_ex else None,
            "sample_count": len(ro_sec) + len(rf_sec),
        }

    return result


def _compute_sector_breadth(
    sector_name: str,
    syms: list[str],
    const_closes: pd.DataFrame,
    cap_weighted_ret_1m: float | None,
) -> dict[str, Any]:
    """
    Calculates constituent-level breadth metrics:
    - % above 20, 50, 100, 200 EMA
    - % with positive 1M, 3M, 6M returns
    - % making new 52W highs / lows
    - Advancing vs declining stocks
    - Equal-weighted vs market-cap-weighted (index) return spread
    Strictly returns 'INSUFFICIENT DATA' without positive breadth scores when data is missing.
    """
    min_cnt = int(CONSTITUENT_COVERAGE_THRESHOLDS["min_constituents_for_breadth"])
    min_cov = float(CONSTITUENT_COVERAGE_THRESHOLDS["min_valid_coverage_pct"])

    avail_syms = [s for s in syms if not const_closes.empty and s in const_closes.columns]
    total_listed = len(syms)
    avail_cnt = len(avail_syms)
    denom = max(total_listed, min_cnt) if total_listed > 0 else min_cnt
    cov_pct = round((avail_cnt / denom) * 100.0, 1) if avail_cnt > 0 else 0.0

    if avail_cnt < min_cnt or cov_pct < min_cov:
        return {
            "status": "INSUFFICIENT DATA",
            "breadth_score": None,
            "constituents_available": avail_cnt,
            "constituents_total": total_listed,
            "coverage_pct": cov_pct,
            "pct_above_20_ema": None,
            "pct_above_50_ema": None,
            "pct_above_100_ema": None,
            "pct_above_200_ema": None,
            "pct_pos_1m": None,
            "pct_pos_3m": None,
            "pct_pos_6m": None,
            "pct_52w_high": None,
            "pct_52w_low": None,
            "advancing": None,
            "declining": None,
            "equal_weight_1m_pct": None,
            "cap_weight_1m_pct": cap_weighted_ret_1m,
            "equal_vs_cap_spread_1m_pct": None,
            "participation_pattern": "INSUFFICIENT DATA",
        }

    ema20_ok, ema50_ok, ema100_ok, ema200_ok = [], [], [], []
    pos_1m, pos_3m, pos_6m = [], [], []
    high_52w, low_52w = [], []
    ret_1m_list = []
    adv, dec = 0, 0

    for s in avail_syms:
        ser = const_closes[s].dropna()
        if len(ser) < 22:
            continue
        last_p = float(ser.iloc[-1])
        prev_1d = float(ser.iloc[-2])
        if last_p > prev_1d:
            adv += 1
        elif last_p < prev_1d:
            dec += 1

        if len(ser) >= 20:
            ema20_ok.append(1.0 if last_p > float(ser.ewm(span=20, adjust=False).mean().iloc[-1]) else 0.0)
        if len(ser) >= 50:
            ema50_ok.append(1.0 if last_p > float(ser.ewm(span=50, adjust=False).mean().iloc[-1]) else 0.0)
        if len(ser) >= 100:
            ema100_ok.append(1.0 if last_p > float(ser.ewm(span=100, adjust=False).mean().iloc[-1]) else 0.0)
        if len(ser) >= 200:
            ema200_ok.append(1.0 if last_p > float(ser.ewm(span=200, adjust=False).mean().iloc[-1]) else 0.0)

        r1 = _pct_return(ser, 21)
        if r1 is not None:
            ret_1m_list.append(r1)
            pos_1m.append(1.0 if r1 > 0 else 0.0)

        r3 = _pct_return(ser, 63)
        if r3 is not None:
            pos_3m.append(1.0 if r3 > 0 else 0.0)

        r6 = _pct_return(ser, 126)
        if r6 is not None:
            pos_6m.append(1.0 if r6 > 0 else 0.0)

        win_52w = ser.iloc[-min(len(ser), 252):]
        max_52w = float(win_52w.max())
        min_52w = float(win_52w.min())
        if max_52w > 0:
            high_52w.append(1.0 if last_p >= max_52w * 0.995 else 0.0)
        if min_52w > 0:
            low_52w.append(1.0 if last_p <= min_52w * 1.005 else 0.0)

    if not ema20_ok and not pos_1m:
        return {
            "status": "INSUFFICIENT DATA",
            "breadth_score": None,
            "constituents_available": avail_cnt,
            "constituents_total": total_listed,
            "coverage_pct": cov_pct,
            "participation_pattern": "INSUFFICIENT DATA",
        }

    p20 = round(float(np.mean(ema20_ok)) * 100.0, 1) if ema20_ok else None
    p50 = round(float(np.mean(ema50_ok)) * 100.0, 1) if ema50_ok else None
    p100 = round(float(np.mean(ema100_ok)) * 100.0, 1) if ema100_ok else None
    p200 = round(float(np.mean(ema200_ok)) * 100.0, 1) if ema200_ok else None
    pm1 = round(float(np.mean(pos_1m)) * 100.0, 1) if pos_1m else None
    pm3 = round(float(np.mean(pos_3m)) * 100.0, 1) if pos_3m else None
    pm6 = round(float(np.mean(pos_6m)) * 100.0, 1) if pos_6m else None
    p52h = round(float(np.mean(high_52w)) * 100.0, 1) if high_52w else None
    p52l = round(float(np.mean(low_52w)) * 100.0, 1) if low_52w else None

    eq_1m = round(float(np.mean(ret_1m_list)), 2) if ret_1m_list else None
    spread_1m = round(eq_1m - cap_weighted_ret_1m, 2) if (eq_1m is not None and cap_weighted_ret_1m is not None) else None

    score_parts = [x for x in [p50, p200, pm1, pm3] if x is not None]
    breadth_score = round(float(np.mean(score_parts)), 1) if score_parts else None

    if p50 is not None and p50 >= 65.0 and (pm1 is None or pm1 >= 60.0):
        pattern = "Broad-Based Rally"
    elif cap_weighted_ret_1m is not None and cap_weighted_ret_1m > 2.0 and p50 is not None and p50 < 45.0:
        pattern = "Narrow Rally (Heavyweight-Driven)"
    elif p20 is not None and p50 is not None and p20 > p50 + 8.0 and (pm1 is not None and pm1 >= 55.0):
        pattern = "Early Breadth Expansion"
    elif p20 is not None and p50 is not None and p20 < p50 - 8.0:
        pattern = "Weakening Participation"
    else:
        pattern = "Mixed / Neutral Participation"

    return {
        "status": "OK",
        "breadth_score": breadth_score,
        "constituents_available": avail_cnt,
        "constituents_total": total_listed,
        "coverage_pct": cov_pct,
        "pct_above_20_ema": p20,
        "pct_above_50_ema": p50,
        "pct_above_100_ema": p100,
        "pct_above_200_ema": p200,
        "pct_pos_1m": pm1,
        "pct_pos_3m": pm3,
        "pct_pos_6m": pm6,
        "pct_52w_high": p52h,
        "pct_52w_low": p52l,
        "advancing": adv,
        "declining": dec,
        "equal_weight_1m_pct": eq_1m,
        "cap_weight_1m_pct": cap_weighted_ret_1m,
        "equal_vs_cap_spread_1m_pct": spread_1m,
        "participation_pattern": pattern,
    }


def _compute_rrg_window_correlations(rrg_by_window: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Computes correlation of RS-Ratio across RRG windows so they are not assumed independent."""
    windows = list(RRG_WINDOWS_WEEKS.keys())
    matrix: dict[str, dict[str, float | None]] = {w: {} for w in windows}
    for w1 in windows:
        vec1 = []
        secs = []
        for s in SECTOR_ONLY_KEYS:
            r1 = rrg_by_window.get(w1, {}).get(s, {}).get("rs_ratio")
            if r1 is not None:
                vec1.append(float(r1))
                secs.append(s)
        for w2 in windows:
            vec2 = [
                float(rrg_by_window.get(w2, {}).get(s, {}).get("rs_ratio"))
                for s in secs
                if rrg_by_window.get(w2, {}).get(s, {}).get("rs_ratio") is not None
            ]
            if len(vec1) >= 5 and len(vec1) == len(vec2) and np.std(vec1) > 0 and np.std(vec2) > 0:
                corr = float(np.corrcoef(vec1, vec2)[0, 1])
                matrix[w1][w2] = round(corr, 3)
            else:
                matrix[w1][w2] = None

    return {
        "note": "Correlation of RS-Ratio across lookback windows; high correlation indicates overlapping information rather than independent signals.",
        "rs_ratio_correlation_matrix": matrix,
    }


def run_engine_a_leadership() -> dict[str, Any]:
    """
    Executes Phase 2 Current Sector Leadership Engine and writes docs/engine_a_leadership.json.
    """
    pivot_close, _ = fetch_incremental_index_history(lookback_days=600)
    constituents, _ = load_sector_constituents(refresh_missing_via_archive=False)

    const_closes = pd.DataFrame()
    if os.path.exists(CONSTITUENT_OHLCV_CSV):
        try:
            const_closes = pd.read_csv(CONSTITUENT_OHLCV_CSV, index_col=0)
            const_closes.index = pd.to_datetime(const_closes.index, errors="coerce")
            const_closes = const_closes[const_closes.index.notna()]
        except Exception:
            const_closes = pd.DataFrame()

    bench_col = BENCHMARK_PRIMARY if (not pivot_close.empty and BENCHMARK_PRIMARY in pivot_close.columns) else (
        BENCHMARK_LEGACY if (not pivot_close.empty and BENCHMARK_LEGACY in pivot_close.columns) else None
    )
    bench_series = pivot_close[bench_col].dropna() if bench_col else pd.Series(dtype=float)

    roro_context = _fetch_roro_market_context(pivot_close)
    regime_sensitivity = _compute_historical_regime_sensitivity(pivot_close, SECTOR_ONLY_KEYS, bench_col, fwd_days=21)

    horizons = RETURN_HORIZONS_DAYS
    perf_by_h: dict[str, dict[str, float | None]] = {h: {} for h in horizons}
    excess_by_h: dict[str, dict[str, float | None]] = {h: {} for h in horizons}

    for sec in SECTOR_ONLY_KEYS:
        s_ser = pivot_close[sec].dropna() if (not pivot_close.empty and sec in pivot_close.columns) else pd.Series(dtype=float)
        for h_label, days in horizons.items():
            s_ret = _pct_return(s_ser, days)
            b_ret = _pct_return(bench_series, days) if not bench_series.empty else None
            perf_by_h[h_label][sec] = s_ret
            excess_by_h[h_label][sec] = round(s_ret - b_ret, 2) if (s_ret is not None and b_ret is not None) else None

    ranks_by_h = {h: _rank_descending(perf_by_h[h]) for h in horizons}
    rs_ranks_by_h = {h: _rank_descending(excess_by_h[h]) for h in horizons if h != "1W"}

    trail_weeks = int(RRG_CONFIG.get("trail_weeks", 8))
    rrg_by_window: dict[str, dict[str, dict[str, Any]]] = {w: {} for w in RRG_WINDOWS_WEEKS}
    for w_label, w_weeks in RRG_WINDOWS_WEEKS.items():
        for sec in SECTOR_ONLY_KEYS:
            if not pivot_close.empty and sec in pivot_close.columns and not bench_series.empty:
                rrg_by_window[w_label][sec] = _compute_rrg_series(
                    pivot_close[sec], bench_series, window_weeks=w_weeks, trail_weeks=trail_weeks
                )
            else:
                rrg_by_window[w_label][sec] = {
                    "window_weeks": w_weeks,
                    "status": "INSUFFICIENT_DATA",
                    "rs_ratio": None,
                    "rs_momentum": None,
                    "quadrant": "INSUFFICIENT_DATA",
                    "direction": "Unknown",
                    "transition": "None",
                    "trail": [],
                }

    rrg_corr = _compute_rrg_window_correlations(rrg_by_window)
    default_rrg_win = str(RRG_CONFIG.get("default_window", "10W"))

    sector_rows: list[dict[str, Any]] = []
    for sec in SECTOR_ONLY_KEYS:
        s_ser = pivot_close[sec].dropna() if (not pivot_close.empty and sec in pivot_close.columns) else pd.Series(dtype=float)

        r_1w = perf_by_h["1W"].get(sec)
        r_1m = perf_by_h["1M"].get(sec)
        r_3m = perf_by_h["3M"].get(sec)
        r_6m = perf_by_h["6M"].get(sec)
        r_12m = perf_by_h["12M"].get(sec)

        ex_1m = excess_by_h["1M"].get(sec)
        ex_3m = excess_by_h["3M"].get(sec)
        ex_6m = excess_by_h["6M"].get(sec)
        ex_12m = excess_by_h["12M"].get(sec)

        rs_slope_1m: float | None = None
        rs_accel_1m: float | None = None
        if len(s_ser) > 42 and len(bench_series) > 42:
            rel_series = (s_ser / bench_series.reindex(s_ser.index).ffill()).dropna()
            if len(rel_series) > 42:
                sl_curr = ((float(rel_series.iloc[-1]) / float(rel_series.iloc[-22])) - 1.0) * 100.0
                sl_prev = ((float(rel_series.iloc[-22]) / float(rel_series.iloc[-43])) - 1.0) * 100.0
                rs_slope_1m = round(sl_curr, 2)
                rs_accel_1m = round(sl_curr - sl_prev, 2)

        if rs_slope_1m is None:
            rs_trend = "Insufficient Data"
        elif rs_slope_1m > 1.0 and (rs_accel_1m is not None and rs_accel_1m > 0):
            rs_trend = "Accelerating Outperformance"
        elif rs_slope_1m > 0:
            rs_trend = "Improving / Outperforming"
        elif rs_accel_1m is not None and rs_accel_1m > 1.5:
            rs_trend = "Recovering RS (Decelerating Drawdown)"
        else:
            rs_trend = "Underperforming / Lagging"

        if r_1m is None and r_3m is None and r_6m is None:
            perf_tag = "Insufficient Data"
        elif (r_1m is not None and r_1m > 0) and (r_3m is not None and r_3m > 0) and (r_6m is not None and r_6m > 0):
            perf_tag = "Consistent Leader"
        elif ((r_1w is not None and r_1w > 4.0) or (r_1m is not None and r_1m > 6.0)) and (r_6m is None or r_6m <= 0):
            perf_tag = "Short-Term Spike / Weak Long-Term"
        elif (r_1m is not None and r_3m is not None and r_1m > r_3m) and (ex_1m is not None and ex_1m > 0):
            perf_tag = "Improving Momentum"
        elif (r_3m is not None and r_3m > 5.0) and (r_1m is not None and r_1m < 0):
            perf_tag = "Losing Momentum"
        else:
            perf_tag = "Mixed / Lagging"

        rrg_default = rrg_by_window.get(default_rrg_win, {}).get(sec, {})
        rrg_quad = rrg_default.get("quadrant", "INSUFFICIENT_DATA")

        breadth = _compute_sector_breadth(sec, constituents.get(sec, []), const_closes, r_1m)

        perf_sub = None
        if r_1m is not None or r_3m is not None or r_6m is not None:
            pts = [float(np.clip(50.0 + x * 2.0, 0.0, 100.0)) for x in [r_1m, r_3m, r_6m] if x is not None]
            perf_sub = round(float(np.mean(pts)), 1) if pts else None

        rs_sub = None
        if ex_1m is not None or ex_3m is not None or ex_6m is not None:
            rpts = [float(np.clip(50.0 + x * 2.5, 0.0, 100.0)) for x in [ex_1m, ex_3m, ex_6m] if x is not None]
            rs_sub = round(float(np.mean(rpts)), 1) if rpts else None

        rrg_map_score = {"Leading": 85.0, "Improving": 70.0, "Weakening": 45.0, "Lagging": 25.0}
        rrg_sub = rrg_map_score.get(rrg_quad)

        roro_regime = roro_context["regime"]
        roro_sub = 65.0 if roro_regime == "Risk-On" else (35.0 if roro_regime == "Risk-Off" else 50.0)

        breadth_sub = breadth.get("breadth_score")

        weighted_items = [
            (perf_sub, ENGINE_A_WEIGHTS["multi_period_performance"]),
            (rs_sub, ENGINE_A_WEIGHTS["relative_strength"]),
            (rrg_sub, ENGINE_A_WEIGHTS["rrg_positioning"]),
            (roro_sub, ENGINE_A_WEIGHTS["roro_alignment"]),
            (breadth_sub, ENGINE_A_WEIGHTS["sector_breadth"]),
        ]
        avail_items = [(val, wt) for val, wt in weighted_items if val is not None]
        if avail_items:
            w_sum = sum(wt for _, wt in avail_items)
            leadership_score = round(sum(val * wt for val, wt in avail_items) / w_sum, 1)
        else:
            leadership_score = None

        total_w = sum(ENGINE_A_WEIGHTS.values())
        used_w = sum(wt for _, wt in avail_items)
        evidence_coverage_pct = round((used_w / total_w) * 100.0, 1) if total_w > 0 else 0.0

        sector_rows.append({
            "sector": sec,
            "leadership_score": leadership_score,
            "evidence_coverage_pct": evidence_coverage_pct,
            "component_scores": {
                "multi_period_performance": perf_sub,
                "relative_strength": rs_sub,
                "rrg_positioning": rrg_sub,
                "roro_alignment": roro_sub,
                "sector_breadth": breadth_sub,
            },
            "returns_pct": {
                "1W": r_1w,
                "1M": r_1m,
                "3M": r_3m,
                "6M": r_6m,
                "12M": r_12m,
            },
            "period_ranks": {
                "1W": ranks_by_h["1W"].get(sec),
                "1M": ranks_by_h["1M"].get(sec),
                "3M": ranks_by_h["3M"].get(sec),
                "6M": ranks_by_h["6M"].get(sec),
                "12M": ranks_by_h["12M"].get(sec),
            },
            "performance_pattern": perf_tag,
            "relative_strength": {
                "benchmark": bench_col or "NONE",
                "excess_1m_pct": ex_1m,
                "excess_3m_pct": ex_3m,
                "excess_6m_pct": ex_6m,
                "excess_12m_pct": ex_12m,
                "rs_ranks_vs_benchmark": {
                    "1M": rs_ranks_by_h.get("1M", {}).get(sec),
                    "3M": rs_ranks_by_h.get("3M", {}).get(sec),
                    "6M": rs_ranks_by_h.get("6M", {}).get(sec),
                    "12M": rs_ranks_by_h.get("12M", {}).get(sec),
                },
                "rs_slope_21d_pct": rs_slope_1m,
                "rs_acceleration_21d_pct": rs_accel_1m,
                "rs_trend_status": rs_trend,
            },
            "rrg": {
                "default_window": default_rrg_win,
                "methodology": RRG_CONFIG.get("methodology"),
                "benchmark": bench_col or "NONE",
                "active": rrg_default,
                "windows": rrg_by_window,
            },
            "breadth": breadth,
            "roro_regime_sensitivity": regime_sensitivity.get(sec, {}),
        })

    sector_rows.sort(key=lambda x: (x["leadership_score"] is not None, x["leadership_score"] or -1.0), reverse=True)
    for idx, row in enumerate(sector_rows, start=1):
        row["leadership_rank"] = idx if row["leadership_score"] is not None else None

    as_of_date = str(pivot_close.index.max())[:10] if not pivot_close.empty else None
    payload = {
        "module": "ENGINE_A_CURRENT_SECTOR_LEADERSHIP",
        "generated_at_utc": utc_now_iso(),
        "as_of_date": as_of_date,
        "benchmark": bench_col or "NONE",
        "weights": ENGINE_A_WEIGHTS,
        "rrg_methodology": {
            "windows_supported": list(RRG_WINDOWS_WEEKS.keys()),
            "default_window": default_rrg_win,
            "trail_weeks": trail_weeks,
            "benchmark": bench_col or "NONE",
            "cross_window_correlation": rrg_corr,
        },
        "roro_analysis": roro_context,
        "data_freshness": build_freshness_record(
            "Engine A Index & Constituent Breadth",
            as_of_date,
            stale_after_days=int(FRESHNESS_THRESHOLDS_DAYS["index_max_age_days"]),
        ),
        "sectors": sector_rows,
    }

    out_path = os.path.join(OUTPUT_DIR, "engine_a_leadership.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    top5 = [r["sector"] for r in sector_rows[:5] if r["leadership_score"] is not None]
    print(f"[Engine A OK] Date: {as_of_date} | Benchmark: {bench_col} | RORO: {roro_regime} | Top 5: {top5}")
    return payload


if __name__ == "__main__":
    run_engine_a_leadership()
