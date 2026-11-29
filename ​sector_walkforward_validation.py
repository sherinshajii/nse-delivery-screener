import json
import os
from typing import Any

import numpy as np
import pandas as pd

from sector_intel_config import (
    ALL_SECTOR_SLUGS,
    BENCHMARK_LEGACY,
    BENCHMARK_PRIMARY,
    OUTPUT_DIR,
    RETURN_HORIZONS_DAYS,
    utc_now_iso,
)
from sector_data_layer import fetch_incremental_index_history


def _max_drawdown_pct(returns_series: list[float]) -> float | None:
    if not returns_series:
        return None
    wealth = np.cumprod([1.0 + (r / 100.0) for r in returns_series])
    peaks = np.maximum.accumulate(wealth)
    drawdowns = ((wealth - peaks) / peaks) * 100.0
    return round(float(np.min(drawdowns)), 2)


def _rank_sectors_point_in_time(hist_slice: pd.DataFrame, sectors: list[str]) -> list[str]:
    """Ranks sectors at date t using only data <= t (composite of available 1M/3M/6M returns)."""
    scored: list[tuple[str, float]] = []
    for sec in sectors:
        if sec not in hist_slice.columns:
            continue
        s = hist_slice[sec].dropna()
        if len(s) < 22:
            continue

        parts = []
        for h_days, wt in [(21, 0.35), (63, 0.40), (126, 0.25)]:
            if len(s) > h_days:
                prev_v = float(s.iloc[-(h_days + 1)])
                curr_v = float(s.iloc[-1])
                if prev_v > 0:
                    parts.append((((curr_v / prev_v) - 1.0) * 100.0, wt))

        if parts:
            w_sum = sum(w for _, w in parts)
            comp = sum(val * w for val, w in parts) / w_sum
            scored.append((sec, comp))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [sec for sec, _ in scored]


def _rank_simple_momentum(hist_slice: pd.DataFrame, sectors: list[str], lookback_days: int) -> list[str]:
    """Simple benchmark ranking using pure trailing N-day return up to date t."""
    scored: list[tuple[str, float]] = []
    for sec in sectors:
        if sec not in hist_slice.columns:
            continue
        s = hist_slice[sec].dropna()
        if len(s) > lookback_days:
            prev_v = float(s.iloc[-(lookback_days + 1)])
            curr_v = float(s.iloc[-1])
            if prev_v > 0:
                scored.append((sec, ((curr_v / prev_v) - 1.0) * 100.0))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [sec for sec, _ in scored]


def _forward_return_pct(series: pd.Series, start_idx: int, fwd_days: int) -> float | None:
    end_idx = start_idx + fwd_days
    if end_idx >= len(series):
        return None
    v0 = series.iloc[start_idx]
    v1 = series.iloc[end_idx]
    if pd.isna(v0) or pd.isna(v1) or float(v0) <= 0:
        return None
    return ((float(v1) / float(v0)) - 1.0) * 100.0


def run_walkforward_validation(step_days: int = 21, min_history_days: int = 126) -> dict[str, Any]:
    """Runs walk-forward historical validation across 1M, 3M, 6M, and 12M forward horizons."""
    pivot_close, _ = fetch_incremental_index_history(lookback_days=600)
    if pivot_close.empty or len(pivot_close) < min_history_days + 25:
        payload = {
            "module": "WALK_FORWARD_HISTORICAL_VALIDATION",
            "generated_at_utc": utc_now_iso(),
            "status": "INSUFFICIENT_HISTORY",
            "message": "Not enough historical trading days in cache for walk-forward validation.",
            "horizons": {},
        }
        with open(os.path.join(OUTPUT_DIR, "sector_walkforward_validation.json"), "w") as f:
            json.dump(payload, f, indent=2)
        return payload

    sectors = [s for s in ALL_SECTOR_SLUGS.keys() if s in pivot_close.columns]
    bench_col = BENCHMARK_PRIMARY if BENCHMARK_PRIMARY in pivot_close.columns else (
        BENCHMARK_LEGACY if BENCHMARK_LEGACY in pivot_close.columns else None
    )

    n_rows = len(pivot_close)
    eval_indices = list(range(min_history_days, n_rows - 22, step_days))

    horizon_results: dict[str, Any] = {}
    prev_top5_by_h: dict[str, set[str]] = {}

    for h_label, fwd_days in RETURN_HORIZONS_DAYS.items():
        top3_rets: list[float] = []
        top5_rets: list[float] = []
        bench_rets: list[float] = []
        top5_hits: list[float] = []
        mom3m_top5_rets: list[float] = []
        mom6m_top5_rets: list[float] = []
        turnovers: list[float] = []
        regime_breakdown: dict[str, list[float]] = {"Risk-On / Positive Bench": [], "Weak / Negative Bench": []}

        for idx in eval_indices:
            if idx + fwd_days >= n_rows:
                continue

            hist_slice = pivot_close.iloc[: idx + 1]
            ranked = _rank_sectors_point_in_time(hist_slice, sectors)
            if len(ranked) < 5:
                continue

            top3 = ranked[:3]
            top5 = ranked[:5]

            t3_vals = [r for s in top3 if (r := _forward_return_pct(pivot_close[s], idx, fwd_days)) is not None]
            t5_vals = [r for s in top5 if (r := _forward_return_pct(pivot_close[s], idx, fwd_days)) is not None]
            if not t5_vals:
                continue

            avg_t3 = float(np.mean(t3_vals)) if t3_vals else float(np.mean(t5_vals))
            avg_t5 = float(np.mean(t5_vals))
            top3_rets.append(avg_t3)
            top5_rets.append(avg_t5)

            # Benchmark forward return
            b_ret = _forward_return_pct(pivot_close[bench_col], idx, fwd_days) if bench_col else None
            if b_ret is not None:
                bench_rets.append(b_ret)
                excess = avg_t5 - b_ret
                top5_hits.append(1.0 if excess > 0 else 0.0)
                bucket = "Risk-On / Positive Bench" if b_ret >= 0 else "Weak / Negative Bench"
                regime_breakdown[bucket].append(excess)

            # Simple 3M and 6M trailing momentum benchmarks
            r_3m = _rank_simple_momentum(hist_slice, sectors, 63)[:5]
            m3_vals = [r for s in r_3m if (r := _forward_return_pct(pivot_close[s], idx, fwd_days)) is not None]
            if m3_vals:
                mom3m_top5_rets.append(float(np.mean(m3_vals)))

            r_6m = _rank_simple_momentum(hist_slice, sectors, 126)[:5]
            m6_vals = [r for s in r_6m if (r := _forward_return_pct(pivot_close[s], idx, fwd_days)) is not None]
            if m6_vals:
                mom6m_top5_rets.append(float(np.mean(m6_vals)))

            # Ranking turnover / stability
            curr_set = set(top5)
            if h_label in prev_top5_by_h and prev_top5_by_h[h_label]:
                overlap = len(curr_set.intersection(prev_top5_by_h[h_label])) / 5.0
                turnovers.append(round((1.0 - overlap) * 100.0, 1))
            prev_top5_by_h[h_label] = curr_set

        sample_cnt = len(top5_rets)
        if sample_cnt == 0:
            horizon_results[h_label] = {
                "samples_evaluated": 0,
                "status": "NO_COMPLETED_FORWARD_WINDOWS",
                "note": f"Requires at least {min_history_days + fwd_days} trading days in cache.",
            }
            continue

        avg_excess = (
            round(float(np.mean([t5 - b for t5, b in zip(top5_rets, bench_rets)])), 2)
            if len(bench_rets) == sample_cnt
            else None
        )

        horizon_results[h_label] = {
            "samples_evaluated": sample_cnt,
            "forward_days": fwd_days,
            "top3_avg_return_pct": round(float(np.mean(top3_rets)), 2),
            "top5_avg_return_pct": round(float(np.mean(top5_rets)), 2),
            "benchmark_avg_return_pct": round(float(np.mean(bench_rets)), 2) if bench_rets else None,
            "top5_avg_excess_vs_benchmark_pct": avg_excess,
            "top5_outperform_hit_rate_pct": round(float(np.mean(top5_hits)) * 100.0, 1) if top5_hits else None,
            "top5_max_drawdown_pct": _max_drawdown_pct(top5_rets),
            "avg_top5_turnover_pct": round(float(np.mean(turnovers)), 1) if turnovers else None,
            "benchmarks_comparison": {
                "trailing_3m_mom_top5_avg_pct": round(float(np.mean(mom3m_top5_rets)), 2) if mom3m_top5_rets else None,
                "trailing_6m_mom_top5_avg_pct": round(float(np.mean(mom6m_top5_rets)), 2) if mom6m_top5_rets else None,
            },
            "regime_excess_returns_pct": {
                k: round(float(np.mean(v)), 2) if v else None for k, v in regime_breakdown.items()
            },
        }

    payload = {
        "module": "WALK_FORWARD_HISTORICAL_VALIDATION",
        "generated_at_utc": utc_now_iso(),
        "as_of_date": str(pivot_close.index.max())[:10],
        "benchmark_used": bench_col or "NONE",
        "step_trading_days": step_days,
        "methodology_notes": [
            "Point-in-time evaluation only: rankings at index t use data <= t with zero look-ahead.",
            "Weights are fixed rules rather than tuned on historical test outcomes.",
            "Past walk-forward performance does not guarantee future returns.",
        ],
        "horizons": horizon_results,
    }

    out_path = os.path.join(OUTPUT_DIR, "sector_walkforward_validation.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[Phase 5 OK] Benchmark: {bench_col} | Horizons evaluated: {list(horizon_results.keys())}")
    return payload


if __name__ == "__main__":
    run_walkforward_validation()
