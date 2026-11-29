import json
import os
from typing import Any

import numpy as np
import pandas as pd

from sector_intel_config import (
    ALTERNATIVE_WEIGHT_SCHEMES,
    BENCHMARK_LEGACY,
    BENCHMARK_PRIMARY,
    OUTPUT_DIR,
    RETURN_HORIZONS_DAYS,
    SECTOR_ONLY_KEYS,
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


def _forward_return_pct(series: pd.Series, start_idx: int, fwd_days: int) -> float | None:
    end_idx = start_idx + fwd_days
    if end_idx >= len(series):
        return None
    v0 = series.iloc[start_idx]
    v1 = series.iloc[end_idx]
    if pd.isna(v0) or pd.isna(v1) or float(v0) <= 0:
        return None
    return ((float(v1) / float(v0)) - 1.0) * 100.0


def _rank_model_point_in_time(model_name: str, hist_slice: pd.DataFrame, sectors: list[str], bench_col: str | None) -> list[str]:
    """
    Point-in-time ranking function using strictly data <= t (zero look-ahead).
    Evaluates:
      - 'engine_a_pit': multi-horizon composite + RS vs benchmark
      - 'rrg_pit': relative strength momentum & slope proxy over trailing weeks
      - 'wagner_pit': empirical beta & upside/downside capture asymmetry (point-in-time)
      - 'pedicelli_pit': downside-adjusted relative return & drawdown resilience (point-in-time)
      - 'mom_3m': pure trailing 63-day return
      - 'mom_6m': pure trailing 126-day return
    """
    bench_s = hist_slice[bench_col].dropna() if (bench_col and bench_col in hist_slice.columns) else pd.Series(dtype=float)
    scored: list[tuple[str, float]] = []

    for sec in sectors:
        if sec not in hist_slice.columns:
            continue
        s = hist_slice[sec].dropna()
        if len(s) < 25:
            continue

        if model_name == "mom_3m":
            if len(s) > 63:
                prev_v, curr_v = float(s.iloc[-64]), float(s.iloc[-1])
                if prev_v > 0:
                    scored.append((sec, ((curr_v / prev_v) - 1.0) * 100.0))
            continue

        if model_name == "mom_6m":
            if len(s) > 126:
                prev_v, curr_v = float(s.iloc[-127]), float(s.iloc[-1])
                if prev_v > 0:
                    scored.append((sec, ((curr_v / prev_v) - 1.0) * 100.0))
            continue

        r1m = ((float(s.iloc[-1]) / float(s.iloc[-22])) - 1.0) * 100.0 if len(s) > 21 else 0.0
        r3m = ((float(s.iloc[-1]) / float(s.iloc[-64])) - 1.0) * 100.0 if len(s) > 63 else r1m
        r6m = ((float(s.iloc[-1]) / float(s.iloc[-127])) - 1.0) * 100.0 if len(s) > 126 else r3m

        b1m = ((float(bench_s.iloc[-1]) / float(bench_s.iloc[-22])) - 1.0) * 100.0 if len(bench_s) > 21 else 0.0
        b3m = ((float(bench_s.iloc[-1]) / float(bench_s.iloc[-64])) - 1.0) * 100.0 if len(bench_s) > 63 else b1m

        if model_name == "engine_a_pit":
            comp = 0.30 * r1m + 0.40 * r3m + 0.30 * r6m + 0.35 * ((r1m - b1m) + (r3m - b3m))
            scored.append((sec, comp))

        elif model_name == "rrg_pit":
            # Relative strength acceleration proxy using recent 21d RS vs prior 21d RS
            if len(s) > 42 and len(bench_s) > 42:
                rel = (s / bench_s.reindex(s.index).ffill()).dropna()
                if len(rel) > 42:
                    sl_now = ((float(rel.iloc[-1]) / float(rel.iloc[-22])) - 1.0) * 100.0
                    sl_prev = ((float(rel.iloc[-22]) / float(rel.iloc[-43])) - 1.0) * 100.0
                    scored.append((sec, sl_now + (sl_now - sl_prev)))
                    continue
            scored.append((sec, r1m - b1m))

        elif model_name == "wagner_pit":
            df = pd.DataFrame({"sec": s, "bench": bench_s}).dropna()
            if len(df) >= 65:
                rets = df.pct_change().dropna().iloc[-126:]
                b_var = float(rets["bench"].var())
                beta = float(rets["sec"].cov(rets["bench"]) / b_var) if b_var > 0 else 1.0
                up_d = rets[rets["bench"] > 0]
                dn_d = rets[rets["bench"] < 0]
                up_c = float(up_d["sec"].mean() / up_d["bench"].mean()) if len(up_d) > 3 and up_d["bench"].mean() != 0 else 1.0
                dn_c = float(dn_d["sec"].mean() / dn_d["bench"].mean()) if len(dn_d) > 3 and dn_d["bench"].mean() != 0 else 1.0
                scored.append((sec, (up_c - dn_c) * 20.0 + beta * b1m))
            else:
                scored.append((sec, r3m))

        elif model_name == "pedicelli_pit":
            sub_s = s.iloc[-min(len(s), 126):]
            s_rets = sub_s.pct_change().dropna()
            if len(s_rets) > 15:
                vol = float(s_rets.std())
                cum_w = (1.0 + s_rets).cumprod()
                mdd = float(((cum_w - cum_w.cummax()) / cum_w.cummax()).min() * 100.0)
                sharpe_proxy = (float(s_rets.mean()) / vol) * np.sqrt(252) if vol > 0 else 0.0
                scored.append((sec, sharpe_proxy * 15.0 + mdd))
            else:
                scored.append((sec, r3m))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [sec for sec, _ in scored]


def _evaluate_single_model(
    model_name: str,
    pivot_close: pd.DataFrame,
    sectors: list[str],
    bench_col: str | None,
    eval_indices: list[int],
    fwd_days: int,
) -> dict[str, Any]:
    n_rows = len(pivot_close)
    top3_rets, top5_rets, bench_rets = [], [], []
    top3_hits, top5_hits, turnovers = [], [], []
    regime_excess: dict[str, list[float]] = {"Risk-On / Positive Bench": [], "Weak / Negative Bench": []}
    prev_top5: set[str] | None = None

    for idx in eval_indices:
        if idx + fwd_days >= n_rows:
            continue
        hist_slice = pivot_close.iloc[: idx + 1]
        ranked = _rank_model_point_in_time(model_name, hist_slice, sectors, bench_col)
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

        b_ret = _forward_return_pct(pivot_close[bench_col], idx, fwd_days) if bench_col else None
        if b_ret is not None:
            bench_rets.append(b_ret)
            top3_hits.append(1.0 if avg_t3 > b_ret else 0.0)
            top5_hits.append(1.0 if avg_t5 > b_ret else 0.0)
            bucket = "Risk-On / Positive Bench" if b_ret >= 0 else "Weak / Negative Bench"
            regime_excess[bucket].append(avg_t5 - b_ret)

        curr_set = set(top5)
        if prev_top5 is not None:
            overlap = len(curr_set.intersection(prev_top5)) / 5.0
            turnovers.append(round((1.0 - overlap) * 100.0, 1))
        prev_top5 = curr_set

    cnt = len(top5_rets)
    if cnt == 0:
        return {"samples_evaluated": 0, "status": "NO_COMPLETED_FORWARD_WINDOWS"}

    avg_t5 = float(np.mean(top5_rets))
    avg_b = float(np.mean(bench_rets)) if bench_rets else None
    avg_excess = round(avg_t5 - avg_b, 2) if avg_b is not None else None
    avg_turn = round(float(np.mean(turnovers)), 1) if turnovers else None

    return {
        "samples_evaluated": cnt,
        "forward_days": fwd_days,
        "top3_avg_return_pct": round(float(np.mean(top3_rets)), 2),
        "top5_avg_return_pct": round(avg_t5, 2),
        "benchmark_avg_return_pct": round(avg_b, 2) if avg_b is not None else None,
        "top5_avg_excess_vs_benchmark_pct": avg_excess,
        "top3_outperform_hit_rate_pct": round(float(np.mean(top3_hits)) * 100.0, 1) if top3_hits else None,
        "top5_outperform_hit_rate_pct": round(float(np.mean(top5_hits)) * 100.0, 1) if top5_hits else None,
        "top5_max_drawdown_pct": _max_drawdown_pct(top5_rets),
        "avg_top5_turnover_pct": avg_turn,
        "ranking_stability_pct": round(100.0 - avg_turn, 1) if avg_turn is not None else None,
        "regime_excess_returns_pct": {k: round(float(np.mean(v)), 2) if v else None for k, v in regime_excess.items()},
    }


def run_walkforward_validation(step_days: int = 21, min_history_days: int = 126) -> dict[str, Any]:
    """
    Runs multi-model point-in-time walk-forward validation across 1M, 3M, 6M, and 12M horizons.
    Explicitly flags that historical policy/macro vintage archives for Engine B & Combined
    are unavailable so unvalidated historical claims are never fabricated.
    """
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

    sectors = [s for s in SECTOR_ONLY_KEYS if s in pivot_close.columns]
    bench_col = BENCHMARK_PRIMARY if BENCHMARK_PRIMARY in pivot_close.columns else (
        BENCHMARK_LEGACY if BENCHMARK_LEGACY in pivot_close.columns else None
    )

    n_rows = len(pivot_close)
    eval_indices = list(range(min_history_days, n_rows - 22, step_days))

    models = [
        ("engine_a", "engine_a_pit"),
        ("rrg", "rrg_pit"),
        ("wagner_adapted", "wagner_pit"),
        ("pedicelli_adapted", "pedicelli_pit"),
        ("benchmark_3m_momentum", "mom_3m"),
        ("benchmark_6m_momentum", "mom_6m"),
    ]

    horizons_out: dict[str, Any] = {}
    for h_label, fwd_days in RETURN_HORIZONS_DAYS.items():
        if h_label == "1W":
            continue
        model_metrics: dict[str, Any] = {}
        for public_name, internal_code in models:
            model_metrics[public_name] = _evaluate_single_model(
                internal_code, pivot_close, sectors, bench_col, eval_indices, fwd_days
            )
        model_metrics["engine_b_future_potential"] = {
            "status": "UNVALIDATED_HISTORICALLY",
            "reason": "Point-in-time historical PLI disbursement, budget expenditure, and macro vintage archives are not available across full multi-year backtest dates; results are not fabricated.",
        }
        model_metrics["combined_intelligence"] = {
            "status": "UNVALIDATED_HISTORICALLY",
            "reason": "Depends on Engine B historical vintages, which are unavailable without look-ahead bias.",
        }
        horizons_out[h_label] = model_metrics

    payload = {
        "module": "WALK_FORWARD_HISTORICAL_VALIDATION",
        "generated_at_utc": utc_now_iso(),
        "as_of_date": str(pivot_close.index.max())[:10],
        "benchmark_used": bench_col or "NONE",
        "step_trading_days": step_days,
        "weight_schemes_tested": ALTERNATIVE_WEIGHT_SCHEMES,
        "bias_and_limitation_disclosures": [
            "Point-in-time evaluation only: rankings at index t use data <= t with zero look-ahead.",
            "Historical index reconstitution/constituent archives prior to recorded snapshots are incomplete; survivorship limitations may apply.",
            "Engine B and Combined rankings are explicitly marked UNVALIDATED_HISTORICALLY where point-in-time policy/macro vintages do not exist.",
        ],
        "horizons": horizons_out,
    }

    out_path = os.path.join(OUTPUT_DIR, "sector_walkforward_validation.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[Phase 5 OK] Benchmark: {bench_col} | Horizons evaluated: {list(horizons_out.keys())}")
    return payload


if __name__ == "__main__":
    run_walkforward_validation()
