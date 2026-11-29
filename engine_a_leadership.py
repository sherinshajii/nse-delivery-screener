import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sector_intel_config import (
    ALL_SECTOR_SLUGS,
    BENCHMARK_LEGACY,
    BENCHMARK_PRIMARY,
    CACHE_DIR,
    DEFAULT_RRG_TAIL_WEEKS,
    DEFAULT_RRG_WINDOW,
    ENGINE_A_WEIGHTS,
    OUTPUT_DIR,
    RETURN_HORIZONS_DAYS,
    RRG_WINDOW_OPTIONS,
    build_freshness_record,
    utc_now_iso,
)
from sector_data_layer import (
    fetch_incremental_index_history,
    fetch_sector_constituents_and_weights,
    save_point_in_time_snapshot,
)


def _wma(series: pd.Series, window: int) -> pd.Series:
    weights = np.arange(1, window + 1, dtype=float)
    denom = weights.sum()
    return series.rolling(window).apply(lambda x: float(np.dot(x, weights) / denom), raw=True)


def _period_return_pct(series: pd.Series, trading_days: int) -> float | None:
    s = series.dropna()
    if len(s) <= trading_days:
        return None
    prev_val = float(s.iloc[-(trading_days + 1)])
    curr_val = float(s.iloc[-1])
    if prev_val <= 0:
        return None
    return round(((curr_val / prev_val) - 1.0) * 100.0, 2)


def compute_multi_period_returns(pivot_close: pd.DataFrame) -> dict[str, dict]:
    """Calculates 1M, 3M, 6M, and 12M returns independently across all sectors."""
    results = {}
    for sec in ALL_SECTOR_SLUGS.keys():
        if sec not in pivot_close.columns:
            results[sec] = {
                "status": "MISSING",
                "ret_1m_pct": None,
                "ret_3m_pct": None,
                "ret_6m_pct": None,
                "ret_12m_pct": None,
                "ranks": {"1m": None, "3m": None, "6m": None, "12m": None},
                "top_badges": [],
                "consistency_label": "Insufficient Data",
                "consistency_score": None,
            }
            continue

        col = pivot_close[sec].dropna()
        r1m = _period_return_pct(col, RETURN_HORIZONS_DAYS["1m"])
        r3m = _period_return_pct(col, RETURN_HORIZONS_DAYS["3m"])
        r6m = _period_return_pct(col, RETURN_HORIZONS_DAYS["6m"])
        r12m = _period_return_pct(col, RETURN_HORIZONS_DAYS["12m"])

        results[sec] = {
            "status": "AVAILABLE",
            "ret_1m_pct": r1m,
            "ret_3m_pct": r3m,
            "ret_6m_pct": r6m,
            "ret_12m_pct": r12m,
            "ranks": {"1m": None, "3m": None, "6m": None, "12m": None},
            "top_badges": [],
            "consistency_label": "Mixed / Developing",
            "consistency_score": 50.0,
        }

    # Rank independently per period (higher return = rank 1)
    top_limits = {"1m": 3, "3m": 5, "6m": 5, "12m": 5}
    for horizon, field in [("1m", "ret_1m_pct"), ("3m", "ret_3m_pct"), ("6m", "ret_6m_pct"), ("12m", "ret_12m_pct")]:
        valid_secs = [(s, d[field]) for s, d in results.items() if d[field] is not None]
        valid_secs.sort(key=lambda x: x[1], reverse=True)
        for idx_rank, (s, _) in enumerate(valid_secs, start=1):
            results[s]["ranks"][horizon] = idx_rank
            if idx_rank <= top_limits[horizon]:
                results[s]["top_badges"].append(f"Top {top_limits[horizon]} ({horizon.upper()})")

    # Classify multi-period persistence vs short-term 1M-only bounce
    for sec, d in results.items():
        if d["status"] != "AVAILABLE":
            continue
        r1m, r3m, r6m, r12m = d["ret_1m_pct"], d["ret_3m_pct"], d["ret_6m_pct"], d["ret_12m_pct"]
        pos_periods = [x for x in [r1m, r3m, r6m, r12m] if x is not None]
        if not pos_periods:
            d["consistency_label"] = "Insufficient History"
            d["consistency_score"] = None
            continue

        pos_ratio = sum(1 for x in pos_periods if x > 0) / len(pos_periods)
        c_score = round(pos_ratio * 100.0, 1)
        d["consistency_score"] = c_score

        if (r1m is not None and r1m > 0) and ((r3m is not None and r3m <= 0) or (r6m is not None and r6m <= 0)):
            d["consistency_label"] = "1M Spike / Weak Longer Trend"
        elif pos_ratio >= 0.75 and (r3m is None or r3m > 0):
            d["consistency_label"] = "Sustained Multi-Period Leader"
        elif pos_ratio >= 0.5:
            d["consistency_label"] = "Moderate / Improving Trend"
        else:
            d["consistency_label"] = "Broadly Weak / Lagging"

    return results


def compute_relative_strength_vs_nifty500(pivot_close: pd.DataFrame) -> tuple[dict[str, dict], str]:
    """Computes Sector / NIFTY 500 relative strength, RS momentum, and rate of change."""
    bench_col = BENCHMARK_PRIMARY if BENCHMARK_PRIMARY in pivot_close.columns else (
        BENCHMARK_LEGACY if BENCHMARK_LEGACY in pivot_close.columns else None
    )
    bench_used = bench_col or "MISSING"
    if not bench_col:
        return {
            sec: {
                "benchmark": "MISSING",
                "rs_ratio_raw": None,
                "rs_mom_1m_pct": None,
                "rs_roc_2w_pct": None,
                "rs_vs_50d_pct": None,
                "rs_trend_status": "Benchmark Missing",
                "rs_score": None,
            }
            for sec in ALL_SECTOR_SLUGS.keys()
        }, bench_used

    bench_series = pivot_close[bench_col].dropna()
    out = {}
    for sec in ALL_SECTOR_SLUGS.keys():
        if sec not in pivot_close.columns:
            out[sec] = {
                "benchmark": bench_used,
                "rs_ratio_raw": None,
                "rs_mom_1m_pct": None,
                "rs_roc_2w_pct": None,
                "rs_vs_50d_pct": None,
                "rs_trend_status": "Sector Missing",
                "rs_score": None,
            }
            continue

        df_pair = pd.DataFrame({"sec": pivot_close[sec], "bench": bench_series}).dropna()
        if len(df_pair) < 25:
            out[sec] = {
                "benchmark": bench_used,
                "rs_ratio_raw": None,
                "rs_mom_1m_pct": None,
                "rs_roc_2w_pct": None,
                "rs_vs_50d_pct": None,
                "rs_trend_status": "Insufficient History",
                "rs_score": None,
            }
            continue

        rs = (df_pair["sec"] / df_pair["bench"]) * 100.0
        rs_curr = float(rs.iloc[-1])
        rs_21d_ago = float(rs.iloc[-22]) if len(rs) >= 22 else float(rs.iloc[0])
        rs_10d_ago = float(rs.iloc[-11]) if len(rs) >= 11 else float(rs.iloc[0])
        rs_5d_ago = float(rs.iloc[-6]) if len(rs) >= 6 else float(rs.iloc[0])

        rs_mom_1m = ((rs_curr / rs_21d_ago) - 1.0) * 100.0 if rs_21d_ago > 0 else 0.0
        mom_now = ((rs_curr / rs_5d_ago) - 1.0) * 100.0 if rs_5d_ago > 0 else 0.0
        mom_prev = ((rs_10d_ago / rs_21d_ago) - 1.0) * 100.0 if rs_21d_ago > 0 else 0.0
        rs_roc = mom_now - mom_prev

        sma50 = float(rs.rolling(min(50, len(rs))).mean().iloc[-1])
        rs_vs_50 = ((rs_curr / sma50) - 1.0) * 100.0 if sma50 > 0 else 0.0

        if rs_vs_50 > 0 and rs_mom_1m > 0:
            status = "Outperforming & Rising"
        elif rs_vs_50 > 0 and rs_mom_1m <= 0:
            status = "Outperforming / Decelerating"
        elif rs_vs_50 <= 0 and rs_mom_1m > 0 and rs_roc >= 0:
            status = "Underperforming / Improving RS"
        else:
            status = "Underperforming & Weakening"

        # Normalize into 0-100 score
        raw_signal = (rs_vs_50 * 2.5) + (rs_mom_1m * 3.0) + (rs_roc * 2.0)
        rs_score = round(float(np.clip(50.0 + raw_signal, 0.0, 100.0)), 1)

        out[sec] = {
            "benchmark": bench_used,
            "rs_ratio_raw": round(rs_curr, 4),
            "rs_mom_1m_pct": round(rs_mom_1m, 2),
            "rs_roc_2w_pct": round(rs_roc, 2),
            "rs_vs_50d_pct": round(rs_vs_50, 2),
            "rs_trend_status": status,
            "rs_score": rs_score,
        }

    return out, bench_used


def compute_rrg_metrics(
    pivot_close: pd.DataFrame,
    window: int = DEFAULT_RRG_WINDOW,
    tail_weeks: int = DEFAULT_RRG_TAIL_WEEKS,
) -> tuple[dict[str, dict], dict]:
    """Implements JdK RS-Ratio and RS-Momentum vs NIFTY 500 (with NIFTY 50 fallback)."""
    if window not in RRG_WINDOW_OPTIONS:
        window = DEFAULT_RRG_WINDOW

    df_idx = pivot_close.copy()
    df_idx.index = pd.to_datetime(df_idx.index)
    weekly = df_idx.resample("W-FRI").last().dropna(how="all")

    bench_col = BENCHMARK_PRIMARY if BENCHMARK_PRIMARY in weekly.columns else (
        BENCHMARK_LEGACY if BENCHMARK_LEGACY in weekly.columns else None
    )
    meta = {
        "methodology": "Julius de Kempenaer (JdK) double-WMA smoothed RS-Ratio and RS-Momentum (research/rotation tool, not a trade directive)",
        "smoothing_window_weeks": window,
        "available_windows": RRG_WINDOW_OPTIONS,
        "tail_weeks": tail_weeks,
        "benchmark_used": bench_col or "MISSING",
        "weekly_bars_available": int(len(weekly)),
    }

    if not bench_col or len(weekly) < max(12, 2 * window + tail_weeks):
        return {
            sec: {
                "rs_ratio": None,
                "rs_momentum": None,
                "quadrant": "Insufficient Data",
                "direction": "Unknown",
                "tail_r": [],
                "tail_m": [],
                "rrg_score": None,
            }
            for sec in ALL_SECTOR_SLUGS.keys()
        }, meta

    bench = weekly[bench_col].dropna()
    eff_win = max(3, min(window, max(3, (len(weekly) - tail_weeks) // 4)))
    meta["effective_window_weeks"] = eff_win

    rrg_map = {}
    for sec in ALL_SECTOR_SLUGS.keys():
        if sec not in weekly.columns:
            rrg_map[sec] = {
                "rs_ratio": None,
                "rs_momentum": None,
                "quadrant": "Missing",
                "direction": "Unknown",
                "tail_r": [],
                "tail_m": [],
                "rrg_score": None,
            }
            continue

        pair = pd.DataFrame({"sec": weekly[sec], "bench": bench}).dropna()
        if len(pair) < eff_win * 2 + 2:
            rrg_map[sec] = {
                "rs_ratio": None,
                "rs_momentum": None,
                "quadrant": "Insufficient Weekly Bars",
                "direction": "Unknown",
                "tail_r": [],
                "tail_m": [],
                "rrg_score": None,
            }
            continue

        rs = 100.0 * (pair["sec"] / pair["bench"])
        w1 = _wma(rs, eff_win)
        w2 = _wma(w1, eff_win)
        rs_ratio = 100.0 + ((w1 - w2) / w2.replace(0, np.nan)) * 100.0

        m1 = _wma(rs_ratio, eff_win)
        m2 = _wma(m1, eff_win)
        rs_mom = 100.0 + ((m1 - m2) / m2.replace(0, np.nan)) * 100.0

        tail = pd.DataFrame({"r": rs_ratio, "m": rs_mom}).dropna().tail(tail_weeks)
        if tail.empty:
            rrg_map[sec] = {
                "rs_ratio": None,
                "rs_momentum": None,
                "quadrant": "Insufficient Smoothed Bars",
                "direction": "Unknown",
                "tail_r": [],
                "tail_m": [],
                "rrg_score": None,
            }
            continue

        curr_r = float(tail["r"].iloc[-1])
        curr_m = float(tail["m"].iloc[-1])

        if curr_r >= 100.0 and curr_m >= 100.0:
            quad = "Leading"
            base_score = 80.0
        elif curr_r < 100.0 and curr_m >= 100.0:
            quad = "Improving"
            base_score = 65.0
        elif curr_r >= 100.0 and curr_m < 100.0:
            quad = "Weakening"
            base_score = 45.0
        else:
            quad = "Lagging"
            base_score = 25.0

        if len(tail) >= 2:
            dr = curr_r - float(tail["r"].iloc[-2])
            dm = curr_m - float(tail["m"].iloc[-2])
            if dr > 0 and dm > 0:
                direction = "Clockwise / NE Drift"
                base_score += 5.0
            elif dr < 0 and dm < 0:
                direction = "SW / Deteriorating Drift"
                base_score -= 5.0
            else:
                direction = "Rotating / Mixed"
        else:
            direction = "Single Point"

        rrg_map[sec] = {
            "rs_ratio": round(curr_r, 2),
            "rs_momentum": round(curr_m, 2),
            "quadrant": quad,
            "direction": direction,
            "tail_r": [round(float(x), 2) for x in tail["r"].values],
            "tail_m": [round(float(x), 2) for x in tail["m"].values],
            "rrg_score": round(float(np.clip(base_score, 0.0, 100.0)), 1),
        }

    return rrg_map, meta


def compute_roro_regime(pivot_close: pd.DataFrame, macro_json: dict | None = None) -> dict:
    """Evaluates Risk-On / Risk-Off regime using available market & macro indicators."""
    indicators = []
    scores = []

    def _add_series_z(label: str, series: pd.Series, invert: bool = False):
        s = series.dropna()
        if len(s) < 25:
            indicators.append({"indicator": label, "status": "INSUFFICIENT_DATA", "z_21d": None, "vote": "Unavailable"})
            return
        roc21 = s.pct_change(21)
        roll_m = roc21.rolling(min(60, max(15, len(roc21) - 21))).mean()
        roll_s = roc21.rolling(min(60, max(15, len(roc21) - 21))).std()
        if pd.isna(roll_s.iloc[-1]) or float(roll_s.iloc[-1]) == 0:
            indicators.append({"indicator": label, "status": "FLAT_SERIES", "z_21d": None, "vote": "Unavailable"})
            return
        z_val = float(np.clip((float(roc21.iloc[-1]) - float(roll_m.iloc[-1])) / float(roll_s.iloc[-1]), -2.5, 2.5))
        if invert:
            z_val = -z_val
        vote = "Risk-On" if z_val > 0.2 else ("Risk-Off" if z_val < -0.2 else "Neutral")
        indicators.append({"indicator": label, "status": "AVAILABLE", "z_21d": round(z_val, 2), "vote": vote})
        scores.append(z_val)

    for col, lbl, inv in [
        ("INDIA VIX", "India VIX (Inverted)", True),
        ("NIFTY 500", "Nifty 500 21D Trend", False),
        ("NIFTY 50", "Nifty 50 21D Trend", False),
    ]:
        if col in pivot_close.columns:
            _add_series_z(lbl, pivot_close[col], invert=inv)
        else:
            indicators.append({"indicator": lbl, "status": "MISSING", "z_21d": None, "vote": "Unavailable"})

    # Optional external macro indicators if present in macro_policy.json (never fabricated)
    live_m = (macro_json or {}).get("live_market_macro", {})
    optional_meta = [
        ("dxy", "US Dollar Index (DXY)", True),
        ("us_10y", "US 10Y Treasury Yield", True),
        ("brent", "Brent Crude", True),
        ("usdinr", "USD/INR", True),
    ]
    for key, lbl, inv in optional_meta:
        chg1m = live_m.get(key, {}).get("chg_1m_pct")
        if chg1m is not None:
            z_approx = float(np.clip((float(chg1m) / 4.0) * (-1.0 if inv else 1.0), -2.5, 2.5))
            vote = "Risk-On" if z_approx > 0.2 else ("Risk-Off" if z_approx < -0.2 else "Neutral")
            indicators.append({"indicator": lbl, "status": "AVAILABLE (1M Proxy)", "z_21d": round(z_approx, 2), "vote": vote})
            scores.append(z_approx)
        else:
            indicators.append({"indicator": lbl, "status": "NOT_IN_FEED", "z_21d": None, "vote": "Unavailable"})

    for extra_lbl in ["Gold", "Global Equity / PMI", "FII / DII Flows"]:
        indicators.append({"indicator": extra_lbl, "status": "NOT_CONFIGURED", "z_21d": None, "vote": "Unavailable"})

    if not scores:
        return {
            "regime": "INSUFFICIENT_DATA",
            "composite_z": None,
            "confidence_pct": 0.0,
            "indicators": indicators,
            "historical_note": "Insufficient market/macro indicators available to determine RORO regime.",
        }

    comp_z = round(float(np.mean(scores)), 2)
    spread = round(float(np.max(scores) - np.min(scores)), 2)
    avail_cnt = len(scores)
    conf_pct = round(min(100.0, (avail_cnt / 7.0) * 100.0 * (0.75 if spread > 2.2 else 1.0)), 1)

    if spread > 2.2 and abs(comp_z) < 0.35:
        regime = "Transitioning"
    elif comp_z >= 0.25:
        regime = "Risk-On"
    elif comp_z <= -0.25:
        regime = "Risk-Off"
    else:
        regime = "Neutral"

    return {
        "regime": regime,
        "composite_z": comp_z,
        "confidence_pct": conf_pct,
        "indicators": indicators,
        "historical_note": "Evaluated from historical rolling Z-scores; macro-sector relationships shift across rate and liquidity cycles.",
    }


def compute_sector_breadth(constituents_map: dict) -> dict[str, dict]:
    """Aggregates constituent breadth from existing cached screener JSONs when present."""
    stock_signals = {}
    for fname in ["rs_ranking.json", "momentum_results.json", "golden_cross_results.json", "latest_results.json"]:
        fpath = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(fpath):
            continue
        try:
            with open(fpath, "r") as f:
                data = json.load(f)
            for row in data.get("stocks", []):
                sym = str(row.get("SYMBOL", "")).strip().upper()
                if sym:
                    stock_signals.setdefault(sym, {}).update(row)
        except Exception:
            pass

    breadth_out = {}
    for sec in ALL_SECTOR_SLUGS.keys():
        c_list = [x.get("symbol") for x in constituents_map.get(sec, {}).get("constituents", []) if x.get("symbol")]
        matched = [stock_signals[s] for s in c_list if s in stock_signals]

        if not c_list or not matched:
            breadth_out[sec] = {
                "constituents_total": len(c_list),
                "constituents_with_data": len(matched),
                "pct_above_50ema": None,
                "pct_above_200ema": None,
                "pct_above_20ema": None,
                "pct_pos_1m": None,
                "pct_pos_3m": None,
                "new_52w_high_count": None,
                "new_ath_count": None,
                "advancing_count": None,
                "declining_count": None,
                "breadth_status": "Awaiting Constituent Technical Cache",
                "breadth_score": None,
            }
            continue

        above_50 = 0
        above_200 = 0
        above_50_known = 0
        above_200_known = 0
        adv = 0
        dec = 0
        pos_1m = 0
        pos_1m_known = 0

        for m in matched:
            chg = m.get("PCT_CHANGE") if m.get("PCT_CHANGE") is not None else m.get("CHG_PCT")
            if chg is not None:
                if float(chg) > 0:
                    adv += 1
                elif float(chg) < 0:
                    dec += 1

            r1m = m.get("RET_1M_PCT") if m.get("RET_1M_PCT") is not None else m.get("ALPHA_3M_PCT")
            if r1m is not None:
                pos_1m_known += 1
                if float(r1m) > 0:
                    pos_1m += 1

            close_v = m.get("CLOSE") if m.get("CLOSE") is not None else m.get("CLOSE_PRICE")
            e50 = m.get("EMA50_1D")
            e200 = m.get("EMA200_1D") or m.get("EMA_220")
            if close_v is not None and e50 is not None:
                above_50_known += 1
                if float(close_v) > float(e50):
                    above_50 += 1
            if close_v is not None and e200 is not None:
                above_200_known += 1
                if float(close_v) > float(e200):
                    above_200 += 1

        pct_50 = round((above_50 / above_50_known) * 100.0, 1) if above_50_known else None
        pct_200 = round((above_200 / above_200_known) * 100.0, 1) if above_200_known else None
        pct_p1m = round((pos_1m / pos_1m_known) * 100.0, 1) if pos_1m_known else None

        score_parts = [x for x in [pct_50, pct_200, pct_p1m] if x is not None]
        b_score = round(float(np.mean(score_parts)), 1) if score_parts else None

        breadth_out[sec] = {
            "constituents_total": len(c_list),
            "constituents_with_data": len(matched),
            "pct_above_20ema": None,
            "pct_above_50ema": pct_50,
            "pct_above_200ema": pct_200,
            "pct_pos_1m": pct_p1m,
            "pct_pos_3m": None,
            "new_52w_high_count": None,
            "new_ath_count": None,
            "advancing_count": adv,
            "declining_count": dec,
            "breadth_status": "Broad-Based" if (b_score is not None and b_score >= 60.0) else "Selective / Mixed",
            "breadth_score": b_score,
        }

    return breadth_out


def compute_engine_a_leadership(rrg_window: int = DEFAULT_RRG_WINDOW) -> dict:
    """Runs Engine A independently and writes docs/engine_a_leadership.json."""
    pivot_close, idx_fresh = fetch_incremental_index_history(lookback_days=420)
    if pivot_close.empty:
        raise RuntimeError("Engine A failed: No NSE index close history available.")

    latest_date = str(pivot_close.index.max())[:10]
    save_point_in_time_snapshot(pivot_close, latest_date)
    constituents_map, const_fresh = fetch_sector_constituents_and_weights()

    macro_json = None
    macro_path = os.path.join(OUTPUT_DIR, "macro_policy.json")
    if os.path.exists(macro_path):
        try:
            with open(macro_path, "r") as f:
                macro_json = json.load(f)
        except Exception:
            macro_json = None

    perf_map = compute_multi_period_returns(pivot_close)
    rs_map, rs_bench = compute_relative_strength_vs_nifty500(pivot_close)
    rrg_map, rrg_meta = compute_rrg_metrics(pivot_close, window=rrg_window, tail_weeks=DEFAULT_RRG_TAIL_WEEKS)
    roro_info = compute_roro_regime(pivot_close, macro_json=macro_json)
    breadth_map = compute_sector_breadth(constituents_map)

    sector_rows = []
    for sec in ALL_SECTOR_SLUGS.keys():
        p = perf_map[sec]
        rs = rs_map[sec]
        rg = rrg_map[sec]
        br = breadth_map[sec]

        # Multi-period return component score (0-100) from available horizons
        ret_vals = [v for v in [p["ret_1m_pct"], p["ret_3m_pct"], p["ret_6m_pct"], p["ret_12m_pct"]] if v is not None]
        if ret_vals:
            avg_ret = float(np.mean(ret_vals))
            ret_score = round(float(np.clip(50.0 + avg_ret * 1.5, 0.0, 100.0)), 1)
        else:
            ret_score = None

        # Momentum & volume/trend confirmation score (0-100)
        mom_parts = []
        if p["consistency_score"] is not None:
            mom_parts.append(p["consistency_score"])
        if br["pct_pos_1m"] is not None:
            mom_parts.append(br["pct_pos_1m"])
        mom_confirm_score = round(float(np.mean(mom_parts)), 1) if mom_parts else None

        weighted_pairs = [
            ("multi_period_return", ret_score, ENGINE_A_WEIGHTS["multi_period_return"]),
            ("relative_strength_n500", rs["rs_score"], ENGINE_A_WEIGHTS["relative_strength_n500"]),
            ("rrg_positioning", rg["rrg_score"], ENGINE_A_WEIGHTS["rrg_positioning"]),
            ("sector_breadth", br["breadth_score"], ENGINE_A_WEIGHTS["sector_breadth"]),
            ("momentum_volume_confirm", mom_confirm_score, ENGINE_A_WEIGHTS["momentum_volume_confirm"]),
        ]
        present_pairs = [(k, sc, wt) for k, sc, wt in weighted_pairs if sc is not None]
        total_wt = sum(wt for _, _, wt in present_pairs)
        coverage_pct = round((total_wt / sum(ENGINE_A_WEIGHTS.values())) * 100.0, 1)

        if total_wt > 0:
            leadership_score = round(sum(sc * wt for _, sc, wt in present_pairs) / total_wt, 1)
        else:
            leadership_score = None

        sector_rows.append({
            "sector": sec,
            "data_status": p["status"],
            "leadership_score": leadership_score,
            "data_coverage_pct": coverage_pct,
            "confidence_level": "HIGH" if coverage_pct >= 75 else ("MEDIUM" if coverage_pct >= 45 else "LOW"),
            "performance": p,
            "relative_strength": rs,
            "rrg": rg,
            "breadth": br,
            "sub_scores": {
                "multi_period_return": ret_score,
                "relative_strength_n500": rs["rs_score"],
                "rrg_positioning": rg["rrg_score"],
                "sector_breadth": br["breadth_score"],
                "momentum_volume_confirm": mom_confirm_score,
            },
        })

    sector_rows.sort(key=lambda x: (x["leadership_score"] is not None, x["leadership_score"] or -1), reverse=True)

    # Independent leader lists for dashboard & validation
    top_3_1m = [s["sector"] for s in sorted(sector_rows, key=lambda x: x["performance"]["ret_1m_pct"] if x["performance"]["ret_1m_pct"] is not None else -999, reverse=True)[:3]]
    top_5_3m = [s["sector"] for s in sorted(sector_rows, key=lambda x: x["performance"]["ret_3m_pct"] if x["performance"]["ret_3m_pct"] is not None else -999, reverse=True)[:5]]
    top_5_6m = [s["sector"] for s in sorted(sector_rows, key=lambda x: x["performance"]["ret_6m_pct"] if x["performance"]["ret_6m_pct"] is not None else -999, reverse=True)[:5]]
    top_5_12m = [s["sector"] for s in sorted(sector_rows, key=lambda x: x["performance"]["ret_12m_pct"] if x["performance"]["ret_12m_pct"] is not None else -999, reverse=True)[:5]]
    top_5_overall = [s["sector"] for s in sector_rows[:5]]

    payload = {
        "engine": "ENGINE_A_CURRENT_SECTOR_LEADERSHIP",
        "generated_at_utc": utc_now_iso(),
        "as_of_date": latest_date,
        "benchmark_primary": rs_bench,
        "weights": ENGINE_A_WEIGHTS,
        "freshness": {
            "nse_indices": idx_fresh,
            "nse_constituents": const_fresh,
        },
        "rrg_config": rrg_meta,
        "roro": roro_info,
        "period_leaders": {
            "top_3_1m": top_3_1m,
            "top_5_3m": top_5_3m,
            "top_5_6m": top_5_6m,
            "top_5_12m": top_5_12m,
            "top_5_leadership_score": top_5_overall,
        },
        "sectors": sector_rows,
    }

    out_path = os.path.join(OUTPUT_DIR, "engine_a_leadership.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[Engine A OK] Date: {latest_date} | Benchmark: {rs_bench} | RORO: {roro_info['regime']} | Top 5: {top_5_overall}")
    return payload


if __name__ == "__main__":
    compute_engine_a_leadership()
