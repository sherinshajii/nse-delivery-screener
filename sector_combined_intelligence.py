import json
import os
from typing import Any

import numpy as np

from sector_intel_config import (
    COMBINED_ENGINE_WEIGHTS,
    CONFIDENCE_THRESHOLDS,
    CONSTITUENT_COVERAGE_THRESHOLDS,
    FINAL_CLASSIFICATIONS,
    FRESHNESS_THRESHOLDS_DAYS,
    OUTPUT_DIR,
    SECTOR_ONLY_KEYS,
    build_freshness_record,
    utc_now_iso,
)
from sector_data_layer import INDEX_CACHE_DIR, fetch_incremental_index_history
from engine_a_leadership import run_engine_a_leadership
from engine_b_potential import run_engine_b_potential

SCORE_HISTORY_JSON = os.path.join(INDEX_CACHE_DIR, "sector_score_history.json")


def _determine_confidence_and_classification(
    sector: str,
    lead_row: dict[str, Any],
    pot_row: dict[str, Any],
) -> tuple[str, str, str]:
    """
    Assigns confidence level ('HIGH', 'MEDIUM', 'LOW', 'INSUFFICIENT') and one of the
    8 required sector classifications without inflating low-coverage sectors.
    """
    lead_score = lead_row.get("leadership_score")
    pot_score = pot_row.get("future_potential_score")
    lead_cov = float(lead_row.get("evidence_coverage_pct") or 0.0)
    pot_cov = float(pot_row.get("evidence_coverage_pct") or 0.0)

    breadth = lead_row.get("breadth", {})
    breadth_status = breadth.get("status", "INSUFFICIENT DATA")
    breadth_cov = float(breadth.get("coverage_pct") or 0.0) if breadth_status == "OK" else 0.0

    rs_info = lead_row.get("relative_strength", {})
    ex_1m = rs_info.get("excess_1m_pct")
    ex_3m = rs_info.get("excess_3m_pct")
    ex_6m = rs_info.get("excess_6m_pct")
    rs_accel = rs_info.get("rs_acceleration_21d_pct")
    perf_tag = lead_row.get("performance_pattern", "")
    rrg_quad = lead_row.get("rrg", {}).get("active", {}).get("quadrant", "INSUFFICIENT_DATA")

    # Overall evidence coverage across index, breadth, and Engine B pillars
    min_req_cov = float(CONSTITUENT_COVERAGE_THRESHOLDS["min_valid_coverage_pct"])
    avg_cov = round(float(np.mean([lead_cov, pot_cov if pot_score is not None else 20.0])), 1)

    if lead_score is None and pot_score is None:
        return "INSUFFICIENT", "INSUFFICIENT DATA", "No valid leadership or future-potential score available."

    if avg_cov < 35.0 or (lead_score is None and pot_cov < 40.0):
        return "INSUFFICIENT", "INSUFFICIENT DATA", f"Evidence coverage too low ({avg_cov:.1f}%) for reliable classification."

    if avg_cov >= 75.0 and breadth_status == "OK" and breadth_cov >= 75.0:
        confidence = "HIGH"
    elif avg_cov >= min_req_cov:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    strong_current = (
        lead_score is not None
        and lead_score >= 60.0
        and ((ex_1m is not None and ex_1m > 0) or (ex_3m is not None and ex_3m > 0))
    )
    weak_current = (
        lead_score is None
        or lead_score < 48.0
        or ((ex_3m is not None and ex_3m < -1.5) and (ex_1m is not None and ex_1m < 0))
    )
    strong_future = pot_score is not None and pot_score >= 62.0
    weak_future = pot_score is None or pot_score < 52.0

    emerging_signal = (
        (rrg_quad == "Improving")
        or (rs_accel is not None and rs_accel > 0.75 and (ex_1m is not None and ex_1m > -1.0))
        or (breadth.get("participation_pattern") == "Early Breadth Expansion")
    )
    weakening_signal = (
        perf_tag == "Losing Momentum"
        or rrg_quad == "Weakening"
        or (lead_score is not None and lead_score >= 55.0 and rs_accel is not None and rs_accel < -1.0)
    )
    recovery_signal = (
        (ex_6m is not None and ex_6m < 0)
        and ((ex_1m is not None and ex_1m > 0.5) or (rs_accel is not None and rs_accel > 1.0) or rrg_quad == "Improving")
        and not strong_current
    )

    if strong_current and not weakening_signal:
        return confidence, "STRONG LEADERS", "Positive current performance and relative strength vs. benchmark."
    if weakening_signal and (lead_score is not None and lead_score >= 45.0):
        return confidence, "WEAKENING LEADERS", "Prior strength showing momentum/RS deceleration or RRG weakening."
    if emerging_signal and not weak_future:
        return confidence, "EMERGING LEADERS", "Improving relative strength/acceleration or early breadth expansion ahead of full leadership."
    if strong_future and weak_current:
        return confidence, "MACRO-STRONG / MARKET-WEAK", "Constructive policy/macro/fundamental support but current market price action lags."
    if strong_future and not weak_current:
        return confidence, "FUTURE OPPORTUNITIES", "Supported by structural policy/budget/macro/fundamental drivers."
    if recovery_signal:
        return confidence, "RECOVERY CANDIDATES", "Previously lagging longer-term sector showing early short-term RS/momentum improvement."
    return confidence, "LAGGING SECTORS", "Weak current leadership and limited near-term fundamental/policy tailwinds."


def _append_score_history_snapshot(as_of_date: str | None, rows: list[dict[str, Any]]) -> dict[str, Any]:
    history: dict[str, list[dict[str, Any]]] = {}
    if os.path.exists(SCORE_HISTORY_JSON):
        try:
            with open(SCORE_HISTORY_JSON, "r") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                history = raw
        except Exception:
            history = {}

    snap_date = as_of_date or utc_now_iso()[:10]
    for r in rows:
        sec = r["sector"]
        sec_hist = history.setdefault(sec, [])
        entry = {
            "date": snap_date,
            "leadership_score": r.get("leadership_score"),
            "leadership_rank": r.get("leadership_rank"),
            "future_potential_score": r.get("future_potential_score"),
            "future_potential_rank": r.get("future_potential_rank"),
            "combined_score": r.get("combined_score"),
            "classification": r.get("classification"),
            "confidence": r.get("confidence_level"),
        }
        if sec_hist and sec_hist[-1].get("date") == snap_date:
            sec_hist[-1] = entry
        else:
            sec_hist.append(entry)
        history[sec] = sec_hist[-120:]

    with open(SCORE_HISTORY_JSON, "w") as f:
        json.dump(history, f, indent=2)

    return history


def run_combined_intelligence() -> dict[str, Any]:
    """
    Combines Engine A and Engine B into the 8-class Sector Intelligence report
    with transparent scoring, confidence gating, horizon outlooks, and score history.
    Writes docs/combined_sector_intelligence.json.
    """
    lead_path = os.path.join(OUTPUT_DIR, "engine_a_leadership.json")
    pot_path = os.path.join(OUTPUT_DIR, "engine_b_potential.json")

    if os.path.exists(lead_path):
        with open(lead_path, "r") as f:
            lead_data = json.load(f)
    else:
        lead_data = run_engine_a_leadership()

    if os.path.exists(pot_path):
        with open(pot_path, "r") as f:
            pot_data = json.load(f)
    else:
        pot_data = run_engine_b_potential()

    lead_map = {row["sector"]: row for row in lead_data.get("sectors", [])}
    pot_map = {row["sector"]: row for row in pot_data.get("sectors", [])}

    w_lead = float(COMBINED_ENGINE_WEIGHTS.get("current_leadership", 0.50))
    w_pot = float(COMBINED_ENGINE_WEIGHTS.get("future_potential", 0.50))

    combined_rows: list[dict[str, Any]] = []
    for sec in SECTOR_ONLY_KEYS:
        l_row = lead_map.get(sec, {})
        p_row = pot_map.get(sec, {})

        l_score = l_row.get("leadership_score")
        p_score = p_row.get("future_potential_score")
        l_cov = float(l_row.get("evidence_coverage_pct") or 0.0)
        p_cov = float(p_row.get("evidence_coverage_pct") or 0.0)

        parts = []
        if l_score is not None:
            parts.append((float(l_score), w_lead))
        if p_score is not None:
            parts.append((float(p_score), w_pot))

        if parts:
            w_used = sum(w for _, w in parts)
            combined_score = round(sum(val * w for val, w in parts) / w_used, 1)
        else:
            combined_score = None

        conf_level, classification, rationale = _determine_confidence_and_classification(sec, l_row, p_row)
        overall_cov = round(float(np.mean([l_cov, p_cov])), 1)

        combined_rows.append({
            "sector": sec,
            "classification": classification,
            "classification_rationale": rationale,
            "confidence_level": conf_level,
            "data_coverage_pct": overall_cov,
            "leadership_score": l_score,
            "leadership_rank": l_row.get("leadership_rank"),
            "leadership_coverage_pct": l_cov,
            "future_potential_score": p_score,
            "future_potential_rank": p_row.get("future_potential_rank"),
            "future_coverage_pct": p_cov,
            "combined_score": combined_score,
            "scoring_breakdown": {
                "formula": "Weighted average of available Engine A (leadership) and Engine B (future potential) scores; missing components are excluded rather than treated as zero.",
                "weights_configured": COMBINED_ENGINE_WEIGHTS,
                "engine_a_components": l_row.get("component_scores", {}),
                "engine_b_components": p_row.get("component_scores", {}),
                "missing_pillars_engine_b": p_row.get("missing_pillars", []),
            },
            "horizon_outlooks": p_row.get("horizon_outlooks", {}),
            "listed_beneficiaries": p_row.get("listed_beneficiaries", {}),
            "independent_methods": p_row.get("independent_methods", {}),
            "breadth_status": l_row.get("breadth", {}).get("status", "INSUFFICIENT DATA"),
            "rrg_quadrant": l_row.get("rrg", {}).get("active", {}).get("quadrant", "INSUFFICIENT_DATA"),
            "rrg_direction": l_row.get("rrg", {}).get("active", {}).get("direction", "Unknown"),
            "returns_pct": l_row.get("returns_pct", {}),
            "excess_vs_benchmark_pct": {
                "1M": l_row.get("relative_strength", {}).get("excess_1m_pct"),
                "3M": l_row.get("relative_strength", {}).get("excess_3m_pct"),
                "6M": l_row.get("relative_strength", {}).get("excess_6m_pct"),
                "12M": l_row.get("relative_strength", {}).get("excess_12m_pct"),
            },
            "rs_acceleration_21d_pct": l_row.get("relative_strength", {}).get("rs_acceleration_21d_pct"),
        })

    combined_rows.sort(key=lambda x: (x["combined_score"] is not None, x["combined_score"] or -1.0), reverse=True)
    for idx, r in enumerate(combined_rows, start=1):
        r["combined_rank"] = idx if r["combined_score"] is not None else None

    as_of_date = lead_data.get("as_of_date")
    score_history = _append_score_history_snapshot(as_of_date, combined_rows)

    grouped_classifications: dict[str, list[str]] = {c: [] for c in FINAL_CLASSIFICATIONS}
    for r in combined_rows:
        grouped_classifications.setdefault(r["classification"], []).append(r["sector"])

    # Matrix intersections: Strong/Weak Current vs Strong/Weak Future
    matrix_buckets = {
        "strong_current_strong_future": [
            r["sector"] for r in combined_rows
            if (r.get("leadership_score") or 0) >= 60.0 and (r.get("future_potential_score") or 0) >= 60.0
        ],
        "strong_current_weak_future": [
            r["sector"] for r in combined_rows
            if (r.get("leadership_score") or 0) >= 60.0 and (r.get("future_potential_score") or 0) < 55.0
        ],
        "weak_current_strong_future": [
            r["sector"] for r in combined_rows
            if (r.get("leadership_score") or 0) < 52.0 and (r.get("future_potential_score") or 0) >= 60.0
        ],
        "improving_current_improving_future": [
            r["sector"] for r in combined_rows
            if r.get("classification") in ("EMERGING LEADERS", "RECOVERY CANDIDATES") and (r.get("future_potential_score") or 0) >= 55.0
        ],
        "weak_current_weak_future": [
            r["sector"] for r in combined_rows
            if r.get("classification") == "LAGGING SECTORS"
        ],
    }

    payload = {
        "module": "COMBINED_SECTOR_INTELLIGENCE",
        "generated_at_utc": utc_now_iso(),
        "as_of_date": as_of_date,
        "benchmark": lead_data.get("benchmark", "NIFTY 500"),
        "roro_regime": lead_data.get("roro_analysis", {}).get("regime", "Neutral"),
        "classifications_summary": grouped_classifications,
        "matrix_intersections": matrix_buckets,
        "data_freshness": build_freshness_record(
            "Combined Sector Intelligence",
            as_of_date,
            stale_after_days=int(FRESHNESS_THRESHOLDS_DAYS["index_max_age_days"]),
        ),
        "sectors": combined_rows,
        "score_history_by_sector": score_history,
    }

    out_path = os.path.join(OUTPUT_DIR, "combined_sector_intelligence.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[Phase 4 OK] Strong Leaders: {grouped_classifications.get('STRONG LEADERS', [])[:3]} | "
        f"Emerging: {grouped_classifications.get('EMERGING LEADERS', [])[:3]} | "
        f"Macro-Strong/Market-Weak: {grouped_classifications.get('MACRO-STRONG / MARKET-WEAK', [])[:3]}"
    )
    return payload


if __name__ == "__main__":
    run_combined_intelligence()
