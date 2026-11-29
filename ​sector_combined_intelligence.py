import json
import os
from typing import Any

from sector_intel_config import (
    ALL_SECTOR_SLUGS,
    COMBINED_ENGINE_WEIGHTS,
    FINAL_CLASSIFICATIONS,
    OUTPUT_DIR,
    utc_now_iso,
)


def _classify_sector(
    a_score: float | None,
    b_score: float | None,
    rs_trend: str,
    rrg_quad: str,
    breadth_status: str,
    consistency_label: str,
) -> tuple[str, list[str], list[str]]:
    """Classifies a sector into one of the 6 required buckets and surfaces conflicts/reasons."""
    reasons: list[str] = []
    conflicts: list[str] = []

    if a_score is None and b_score is None:
        return "LAGGING SECTORS", ["Insufficient Engine A and Engine B data available"], []

    a_val = float(a_score) if a_score is not None else 50.0
    b_val = float(b_score) if b_score is not None else 50.0

    # Surface disagreements between current market action and forward macro/policy/fundamentals
    if a_val >= 65.0 and b_val < 52.0:
        conflicts.append(
            f"Market vs Forward Divergence: Engine A is strong ({a_val:.1f}) while Engine B is moderate/cautious ({b_val:.1f}); verify whether price action is ahead of fundamentals or valuation-stretched."
        )
    elif b_val >= 65.0 and a_val < 50.0:
        conflicts.append(
            f"Macro/Policy vs Market Lag: Engine B is constructive ({b_val:.1f}) but Engine A lags ({a_val:.1f}); forward catalysts are not yet confirmed by price/breadth."
        )

    if "Spike" in consistency_label and a_val >= 55.0:
        conflicts.append("Short-Term vs Multi-Period Check: Recent 1M strength appears stronger than longer-horizon persistence.")

    # Rule priority aligned with the 6 required classifications
    if a_score is not None and a_val >= 68.0 and rrg_quad in ("Leading", "Improving") and b_val >= 55.0:
        label = "STRONG LEADERS"
        reasons.append(f"Strong Engine A leadership score ({a_val:.1f}) with {rrg_quad} RRG positioning and constructive Engine B support ({b_val:.1f}).")
        if breadth_status == "Broad-Based":
            reasons.append("Constituent breadth is broad-based rather than isolated to one or two heavyweights.")
    elif a_score is not None and (
        rrg_quad == "Improving"
        or "Improving RS" in rs_trend
        or (55.0 <= a_val < 68.0 and b_val >= 55.0)
    ):
        label = "EMERGING LEADERS"
        reasons.append(f"Improving relative strength/rotation ({rs_trend} / RRG: {rrg_quad}) with Engine A at {a_val:.1f} and Engine B at {b_val:.1f}.")
    elif a_score is not None and a_val >= 60.0 and (rrg_quad == "Weakening" or "Decelerating" in rs_trend or "Weakening" in rs_trend):
        label = "WEAKENING LEADERS"
        reasons.append(f"Prior leadership showing momentum/RS deceleration ({rs_trend} / RRG: {rrg_quad}) despite Engine A score of {a_val:.1f}.")
    elif b_val >= 65.0 and (a_score is None or a_val < 55.0):
        label = "MACRO-STRONG / MARKET-WEAK"
        reasons.append(f"Constructive Engine B score ({b_val:.1f}) driven by policy/macro/cycle factors, but Engine A ({a_val:.1f}) has not confirmed leadership yet.")
    elif b_val >= 60.0 and a_val >= 50.0:
        label = "FUTURE OPPORTUNITIES"
        reasons.append(f"Solid forward Engine B potential ({b_val:.1f}) supported by non-weak market posture (Engine A: {a_val:.1f}).")
    else:
        label = "LAGGING SECTORS"
        reasons.append(f"Sub-threshold combined leadership and forward potential (Engine A: {a_val:.1f}, Engine B: {b_val:.1f}).")

    if label not in FINAL_CLASSIFICATIONS:
        label = "LAGGING SECTORS"

    return label, reasons, conflicts


def build_combined_sector_intelligence() -> dict[str, Any]:
    """Combines Engine A and Engine B outputs transparently into docs/combined_sector_intelligence.json."""
    eng_a_path = os.path.join(OUTPUT_DIR, "engine_a_leadership.json")
    eng_b_path = os.path.join(OUTPUT_DIR, "engine_b_potential.json")

    eng_a_data = {}
    eng_b_data = {}

    if os.path.exists(eng_a_path):
        with open(eng_a_path, "r") as f:
            eng_a_data = json.load(f)
    if os.path.exists(eng_b_path):
        with open(eng_b_path, "r") as f:
            eng_b_data = json.load(f)

    a_by_sec = {row["sector"]: row for row in eng_a_data.get("sectors", [])}
    b_by_sec = {row["sector"]: row for row in eng_b_data.get("sectors", [])}

    w_a = COMBINED_ENGINE_WEIGHTS.get("current_leadership", 0.50)
    w_b = COMBINED_ENGINE_WEIGHTS.get("future_potential", 0.50)
    w_sum = (w_a + w_b) if (w_a + w_b) > 0 else 1.0

    combined_rows = []
    for sec in ALL_SECTOR_SLUGS.keys():
        a_row = a_by_sec.get(sec, {})
        b_row = b_by_sec.get(sec, {})

        a_score = a_row.get("leadership_score")
        b_score = b_row.get("future_potential_score")

        if a_score is not None and b_score is not None:
            comb_score = round((float(a_score) * w_a + float(b_score) * w_b) / w_sum, 1)
        elif a_score is not None:
            comb_score = round(float(a_score), 1)
        elif b_score is not None:
            comb_score = round(float(b_score), 1)
        else:
            comb_score = None

        rs_trend = a_row.get("relative_strength", {}).get("rs_trend_status", "Unknown")
        rrg_quad = a_row.get("rrg", {}).get("quadrant", "Unknown")
        breadth_status = a_row.get("breadth", {}).get("breadth_status", "Unknown")
        consistency_label = a_row.get("performance", {}).get("consistency_label", "Unknown")

        classification, reasons, conflicts = _classify_sector(
            a_score=a_score,
            b_score=b_score,
            rs_trend=rs_trend,
            rrg_quad=rrg_quad,
            breadth_status=breadth_status,
            consistency_label=consistency_label,
        )

        # Paired two-engine matrix label
        a_strong = a_score is not None and float(a_score) >= 62.0
        b_strong = b_score is not None and float(b_score) >= 62.0
        if a_strong and b_strong:
            pairing = "Current Leader + Strong Future Potential"
        elif a_strong and not b_strong:
            pairing = "Current Leader + Weakening/Mixed Future Potential"
        elif (not a_strong) and b_strong and (a_score is None or float(a_score) >= 50.0):
            pairing = "Emerging/Developing Sector + Strong Future Potential"
        elif (not a_strong) and b_strong:
            pairing = "Strong Macro Potential + Weak Market Confirmation"
        elif a_score is not None and float(a_score) >= 52.0 and b_score is not None and float(b_score) >= 52.0:
            pairing = "Improving Sector + Constructive Conditions"
        else:
            pairing = "Weak/Neutral Market + Cautious/Mixed Conditions"

        # Research explanation (Section F data)
        pli = b_row.get("pli_analysis", {})
        bud = b_row.get("union_budget_analysis", {})
        g_mac = b_row.get("global_macro_analysis", {})
        i_mac = b_row.get("indian_macro_analysis", {})
        ind_f = b_row.get("industry_fundamentals_analysis", {})
        perf = a_row.get("performance", {})

        research_explanation = {
            "why_performing": (
                f"1M: {perf.get('ret_1m_pct')}%, 3M: {perf.get('ret_3m_pct')}%, 6M: {perf.get('ret_6m_pct')}%, "
                f"12M: {perf.get('ret_12m_pct')}% ({consistency_label}); RS status: {rs_trend}; RRG: {rrg_quad}."
            ),
            "growth_drivers": f"Cycle: {ind_f.get('stage', 'N/A')} ({ind_f.get('growth_type', 'N/A')}). {ind_f.get('note', '')}",
            "policy_support": f"PLI ({pli.get('exposure_type', 'N/A')}): {pli.get('note', '')} | Budget: {bud.get('allocation_trend', 'N/A')}.",
            "global_influences": g_mac.get("note", ""),
            "indian_macro_influences": i_mac.get("note", ""),
            "key_risks": b_row.get("horizons", {}).get("3-6M", {}).get("negative_catalysts", []),
            "invalidation_triggers": [
                "Sustained breakdown below benchmark relative strength & 50-day trend",
                "Adverse shift in interest rates, input costs, or policy execution pace",
            ],
            "market_confirmation": b_row.get("market_confirmation_status", "Awaiting Comparison"),
        }

        combined_rows.append({
            "sector": sec,
            "combined_score": comb_score,
            "engine_a_leadership_score": a_score,
            "engine_b_future_score": b_score,
            "final_classification": classification,
            "engine_pairing": pairing,
            "classification_reasons": reasons,
            "disagreements_and_flags": conflicts,
            "research_explanation": research_explanation,
        })

    combined_rows.sort(key=lambda x: (x["combined_score"] is not None, x["combined_score"] or -1), reverse=True)

    grouped = {k: [r["sector"] for r in combined_rows if r["final_classification"] == k] for k in FINAL_CLASSIFICATIONS}

    payload = {
        "module": "COMBINED_SECTOR_INTELLIGENCE_AND_CLASSIFICATION",
        "generated_at_utc": utc_now_iso(),
        "as_of_date": eng_a_data.get("as_of_date"),
        "engine_a_generated_at": eng_a_data.get("generated_at_utc"),
        "engine_b_generated_at": eng_b_data.get("generated_at_utc"),
        "combined_weights": COMBINED_ENGINE_WEIGHTS,
        "classification_groups": grouped,
        "sectors": combined_rows,
    }

    out_path = os.path.join(OUTPUT_DIR, "combined_sector_intelligence.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[Phase 4 OK] Strong Leaders: {grouped.get('STRONG LEADERS', [])} | "
        f"Emerging: {grouped.get('EMERGING LEADERS', [])} | "
        f"Macro-Strong/Market-Weak: {grouped.get('MACRO-STRONG / MARKET-WEAK', [])}"
    )
    return payload


if __name__ == "__main__":
    build_combined_sector_intelligence()
