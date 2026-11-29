import json
import os
from typing import Any

import numpy as np

from sector_intel_config import (
    ALL_SECTOR_SLUGS,
    ENGINE_B_WEIGHTS,
    FUTURE_HORIZONS,
    OUTPUT_DIR,
    build_freshness_record,
    utc_now_iso,
)

# Structured reference profiles for Engine B (extensible with live macro_policy.json & official updates)
SECTOR_POLICY_PROFILES: dict[str, dict[str, Any]] = {
    "NIFTY AUTO": {
        "pli": {
            "active": True,
            "financial_implementation": "Partial / Tranche-Based",
            "beneficiaries_receiving": True,
            "capacity_rising": True,
            "market_share_gaining": True,
            "exposure_type": "Direct OEM & Auto-Component Exposure",
            "priced_in_note": "Select EV/auto leaders discount near-term volume growth; verify margins",
            "score": 74.0,
            "confidence": "MEDIUM",
            "note": "PLI-Auto & ACC battery push support domestic localization; EV adoption & competition vary by sub-segment.",
        },
        "budget": {
            "allocation_trend": "Higher Capex & Clean Mobility Focus",
            "yoy_growth_pct": None,
            "be_vs_actual_note": "Track official Budget BE vs RE/Actual execution and state/central EV/charging rollouts",
            "timeline": "Medium-to-Long Term (6-12M+)",
            "score": 68.0,
            "confidence": "MEDIUM",
            "note": "Public capex and EV/logistics support aid commercial & utility vehicle demand over multi-quarter cycles.",
        },
        "global_macro": {
            "score": 62.0,
            "confidence": "MEDIUM",
            "note": "Crude oil, global auto supply chains, and export tariff shifts affect margins and export-facing OEMs.",
        },
        "indian_macro": {
            "score": 66.0,
            "confidence": "MEDIUM",
            "note": "Interest-rate cycle, retail financing availability, and rural/urban demand shape 2W and PV volumes.",
        },
        "industry_cycle": {
            "stage": "Accelerating Growth",
            "growth_type": "Cyclical + Structural EV/Premiumization",
            "score": 70.0,
            "confidence": "MEDIUM",
            "note": "Strong domestic demand and premium mix offset cyclical volume swings; watch competitive intensity.",
        },
        "wagner_bias": 72.0,
        "pedicelli_bias": 68.0,
        "catalysts_1_3m": ["Festive/seasonal retail demand & dealer restocking", "Crude/commodity price stability"],
        "catalysts_3_6m": ["RBI rate/liquidity pass-through to auto loans", "New model & EV/hybrid launches"],
        "catalysts_6_12m": ["PLI-Auto disbursements & localization ramp", "Sustained domestic replacement cycle"],
        "risks": ["Rate hikes raising auto finance costs", "Price competition & EV margin compression", "Raw material spikes"],
    },
    "NIFTY INDIA DEFENCE": {
        "pli": {
            "active": True,
            "financial_implementation": "Indigenization & Order-Backed",
            "beneficiaries_receiving": True,
            "capacity_rising": True,
            "market_share_gaining": True,
            "exposure_type": "Direct Defence & Aerospace Manufacturers",
            "priced_in_note": "High-visibility order books carry valuation sensitivity; execution speed is key",
            "score": 78.0,
            "confidence": "MEDIUM",
            "note": "Domestic procurement lists and indigenization push favor indigenous platforms and subsystems.",
        },
        "budget": {
            "allocation_trend": "Sustained Capital Outlay Priority",
            "yoy_growth_pct": None,
            "be_vs_actual_note": "Monitor capital vs revenue defence budget split and actual quarterly delivery/billing",
            "timeline": "Medium-to-Long Term (3-12M+)",
            "score": 76.0,
            "confidence": "MEDIUM",
            "note": "Multi-year defence modernization and capital acquisition drive multi-quarter order pipelines.",
        },
        "global_macro": {
            "score": 67.0,
            "confidence": "LOW",
            "note": "Geopolitical tensions and global supply chains influence defence exports and imported avionics/subsystems.",
        },
        "indian_macro": {
            "score": 70.0,
            "confidence": "MEDIUM",
            "note": "Sovereign fiscal priority anchors spending relative to private rate-sensitive sectors.",
        },
        "industry_cycle": {
            "stage": "Early-to-Accelerating Expansion",
            "growth_type": "Structural Indigenization + Order Cycle",
            "score": 75.0,
            "confidence": "MEDIUM",
            "note": "Long order backlogs support visibility, though execution delays and working-capital cycles require tracking.",
        },
        "wagner_bias": 76.0,
        "pedicelli_bias": 74.0,
        "catalysts_1_3m": ["Order wins, tenders & quarterly execution updates"],
        "catalysts_3_6m": ["Sub-assembly deliveries & export enquiries"],
        "catalysts_6_12m": ["Multi-year order book conversion into revenue"],
        "risks": ["Execution/supply-chain bottlenecks", "Valuation compression after sharp rallies", "Policy/tender timing"],
    },
    "NIFTY INFRASTRUCTURE": {
        "pli": {
            "active": True,
            "financial_implementation": "Indirect via Steel/Cement/Capital Goods",
            "beneficiaries_receiving": False,
            "capacity_rising": True,
            "market_share_gaining": False,
            "exposure_type": "Indirect Beneficiary via Public Capex",
            "priced_in_note": "Execution pace and awarding vs billing drive near-term re-rating",
            "score": 65.0,
            "confidence": "MEDIUM",
            "note": "Indirectly tied to industrial/manufacturing PLI through roads, rail, logistics, and power corridors.",
        },
        "budget": {
            "allocation_trend": "Core Public Capex Pillar",
            "yoy_growth_pct": None,
            "be_vs_actual_note": "Compare central capex monthly run-rate against full-year Budget Estimate",
            "timeline": "Medium-to-Long Term (3-12M)",
            "score": 75.0,
            "confidence": "MEDIUM",
            "note": "Roads, railways, urban transit, and power transmission remain central to government capital spending.",
        },
        "global_macro": {
            "score": 60.0,
            "confidence": "MEDIUM",
            "note": "Global commodity prices and foreign capital flows affect project costs and financing conditions.",
        },
        "indian_macro": {
            "score": 69.0,
            "confidence": "MEDIUM",
            "note": "Domestic capex execution and credit availability underpin contractor and infra asset pipelines.",
        },
        "industry_cycle": {
            "stage": "Accelerating Growth",
            "growth_type": "Policy/Capex-Driven",
            "score": 70.0,
            "confidence": "MEDIUM",
            "note": "Order inflows and balance-sheet deleveraging improved over recent years; watch awarding pace.",
        },
        "wagner_bias": 70.0,
        "pedicelli_bias": 69.0,
        "catalysts_1_3m": ["Monthly government capex & project awarding data"],
        "catalysts_3_6m": ["Monsoon exit and peak construction execution quarter"],
        "catalysts_6_12m": ["Toll/tariff cash flows and order book conversion"],
        "risks": ["Slower project awarding or land/clearance delays", "Margin pressure from bidding competition"],
    },
    "NIFTY IT": {
        "pli": {
            "active": True,
            "financial_implementation": "Electronics/IT Hardware PLI (Selective)",
            "beneficiaries_receiving": False,
            "capacity_rising": True,
            "market_share_gaining": False,
            "exposure_type": "Primarily Export Services (Indirect Hardware Link)",
            "priced_in_note": "US enterprise IT budget recovery and deal conversion are key catalysts",
            "score": 52.0,
            "confidence": "LOW",
            "note": "Software exporters are driven more by global tech spending than domestic PLI schemes.",
        },
        "budget": {
            "allocation_trend": "Selective Digital & AI Initiatives",
            "yoy_growth_pct": None,
            "be_vs_actual_note": "Domestic public digital spend is secondary to US/EU client budgets for large IT exporters",
            "timeline": "Long Term (6-12M+)",
            "score": 54.0,
            "confidence": "LOW",
            "note": "Domestic digital modernization helps select mid/large players, but global clients dominate revenues.",
        },
        "global_macro": {
            "score": 56.0,
            "confidence": "HIGH",
            "note": "US Fed rate path, US growth/PMI, and enterprise discretionary tech budgets directly drive demand.",
        },
        "indian_macro": {
            "score": 60.0,
            "confidence": "MEDIUM",
            "note": "INR depreciation vs USD can cushion margins, partially offset by wage and talent dynamics.",
        },
        "industry_cycle": {
            "stage": "Recovery / Stabilization",
            "growth_type": "Structural Cloud/AI + Global Cycle",
            "score": 58.0,
            "confidence": "MEDIUM",
            "note": "Watch deal wins, TCV/ACV conversion, and AI pilot-to-production scaling.",
        },
        "wagner_bias": 58.0,
        "pedicelli_bias": 60.0,
        "catalysts_1_3m": ["US macro/Fed rate signals & client budget commentary"],
        "catalysts_3_6m": ["Large deal ramp-ups and utilization/margin trends"],
        "catalysts_6_12m": ["Enterprise AI & modernization spending cycle"],
        "risks": ["Prolonged US client budget caution", "Pricing pressure or AI-led scope compression", "USD/INR swings"],
    },
    "NIFTY PHARMA": {
        "pli": {
            "active": True,
            "financial_implementation": "Active PLI for Bulk Drugs / KSMs / Medical Devices",
            "beneficiaries_receiving": True,
            "capacity_rising": True,
            "market_share_gaining": True,
            "exposure_type": "Direct API/Formulation/CDMO & Domestic Healthcare",
            "priced_in_note": "US generic pricing, USFDA inspection outcomes, and CDMO traction differentiate winners",
            "score": 72.0,
            "confidence": "MEDIUM",
            "note": "PLI supports domestic API/key starting material self-reliance alongside specialty/CDMO expansion.",
        },
        "budget": {
            "allocation_trend": "Steady Healthcare & R&D Support",
            "yoy_growth_pct": None,
            "be_vs_actual_note": "Track central healthcare/Ayushman/R&D allocations and execution",
            "timeline": "Medium-to-Long Term (3-12M)",
            "score": 62.0,
            "confidence": "LOW",
            "note": "Domestic healthcare schemes support volume stability rather than explosive growth.",
        },
        "global_macro": {
            "score": 66.0,
            "confidence": "MEDIUM",
            "note": "Lower sensitivity to global interest rates and industrial slowdowns; sensitive to US pricing & regulation.",
        },
        "indian_macro": {
            "score": 65.0,
            "confidence": "MEDIUM",
            "note": "Defensive domestic chronic/acute demand and healthcare penetration provide steady floor.",
        },
        "industry_cycle": {
            "stage": "Accelerating Growth (Select Segments)",
            "growth_type": "Structural Healthcare + Specialty/CDMO",
            "score": 69.0,
            "confidence": "MEDIUM",
            "note": "Company-specific pipeline, regulatory compliance, and margin mix drive dispersion.",
        },
        "wagner_bias": 68.0,
        "pedicelli_bias": 66.0,
        "catalysts_1_3m": ["USFDA facility clearances & quarterly domestic/US margin prints"],
        "catalysts_3_6m": ["New product launches & CDMO/specialty ramp"],
        "catalysts_6_12m": ["PLI capacity monetization & chronic portfolio compounding"],
        "risks": ["USFDA observations/warning letters", "US generic price erosion", "Currency volatility"],
    },
    "NIFTY BANK": {
        "pli": {
            "active": False,
            "financial_implementation": "Not a Direct PLI Manufacturing Scheme",
            "beneficiaries_receiving": False,
            "capacity_rising": False,
            "market_share_gaining": False,
            "exposure_type": "Indirect Credit Financer to PLI & Capex Sectors",
            "priced_in_note": "NIM trajectory, credit-deposit growth gap, and asset quality drive sentiment",
            "score": 55.0,
            "confidence": "LOW",
            "note": "Banks finance PLI/capex borrowers rather than receiving direct manufacturing PLI grants.",
        },
        "budget": {
            "allocation_trend": "Indirect via Sovereign Borrowing & Capex",
            "yoy_growth_pct": None,
            "be_vs_actual_note": "Fiscal deficit and government borrowing calendar influence bond yields and treasury books",
            "timeline": "Immediate-to-Medium Term (1-6M)",
            "score": 64.0,
            "confidence": "MEDIUM",
            "note": "Government capex and fiscal discipline shape corporate credit demand and yield curves.",
        },
        "global_macro": {
            "score": 60.0,
            "confidence": "MEDIUM",
            "note": "Foreign institutional flows (FII), global yields, and rupee stability influence bank flows.",
        },
        "indian_macro": {
            "score": 68.0,
            "confidence": "HIGH",
            "note": "RBI repo/liquidity stance, credit growth vs deposit growth, and NPA/credit-cost cycle are central.",
        },
        "industry_cycle": {
            "stage": "Mature / Cyclical Credit Normalization",
            "growth_type": "Macro/Credit-Cycle Driven",
            "score": 64.0,
            "confidence": "MEDIUM",
            "note": "Asset quality remains a key pillar; watch NIM compression as rate cycles turn.",
        },
        "wagner_bias": 65.0,
        "pedicelli_bias": 63.0,
        "catalysts_1_3m": ["RBI MPC policy/liquidity actions & deposit mobilization trends"],
        "catalysts_3_6m": ["Credit growth & NIM stabilization"],
        "catalysts_6_12m": ["Corporate/retail credit expansion & credit-cost stability"],
        "risks": ["NIM pressure in easing/tightening transitions", "Deposit competition", "FII outflow pressure"],
    },
}

DEFAULT_PROFILE: dict[str, Any] = {
    "pli": {
        "active": False,
        "financial_implementation": "Not Directly Mapped / Verify Scheme Status",
        "beneficiaries_receiving": False,
        "capacity_rising": False,
        "market_share_gaining": False,
        "exposure_type": "General / Indirect Exposure",
        "priced_in_note": "Verify company-level revenue exposure before assuming policy benefit",
        "score": 50.0,
        "confidence": "LOW",
        "note": "No direct PLI scheme mapped yet; review official DPIIT/ministry releases for specific sub-sectors.",
    },
    "budget": {
        "allocation_trend": "Track Latest Union Budget & Capex",
        "yoy_growth_pct": None,
        "be_vs_actual_note": "Compare Budget Estimate vs Revised/Actual spending and implementation timeline",
        "timeline": "Medium Term (3-6M)",
        "score": 50.0,
        "confidence": "LOW",
        "note": "General budget sensitivity; check ministry-specific allocations and execution pace.",
    },
    "global_macro": {
        "score": 50.0,
        "confidence": "LOW",
        "note": "Evaluated via global rates, USD/DXY, crude/commodities, and external demand.",
    },
    "indian_macro": {
        "score": 50.0,
        "confidence": "LOW",
        "note": "Evaluated via RBI policy, inflation, growth/IIP, liquidity, and domestic demand.",
    },
    "industry_cycle": {
        "stage": "Evaluation Required",
        "growth_type": "Cyclical vs Structural Check Needed",
        "score": 50.0,
        "confidence": "LOW",
        "note": "Assess capacity utilization, pricing power, order books, and margin durability.",
    },
    "wagner_bias": 50.0,
    "pedicelli_bias": 50.0,
    "catalysts_1_3m": ["Monitor earnings, price momentum, and macro/policy releases"],
    "catalysts_3_6m": ["Track multi-quarter trend confirmation and sector breadth"],
    "catalysts_6_12m": ["Evaluate structural demand and earnings durability"],
    "risks": ["Macro/rate headwinds", "Earnings disappointment or valuation risk"],
}


def _adjust_macro_scores_from_live_feed(base_global: float, base_indian: float, macro_json: dict | None) -> tuple[float, float, list[str]]:
    """Applies small, transparent adjustments from live macro_policy.json without overriding base research."""
    if not macro_json:
        return base_global, base_indian, []

    adj_notes = []
    g_score = base_global
    i_score = base_indian

    live_m = macro_json.get("live_market_macro", {})
    us10_chg = live_m.get("us_10y", {}).get("chg_1m_pct")
    dxy_chg = live_m.get("dxy", {}).get("chg_1m_pct")
    brent_chg = live_m.get("brent", {}).get("chg_1m_pct")

    if us10_chg is not None:
        if float(us10_chg) > 4.0:
            g_score -= 4.0
            adj_notes.append(f"US 10Y 1M +{us10_chg}% (tightening headwind)")
        elif float(us10_chg) < -3.0:
            g_score += 4.0
            adj_notes.append(f"US 10Y 1M {us10_chg}% (yield easing tailwind)")

    if dxy_chg is not None and abs(float(dxy_chg)) > 2.0:
        if float(dxy_chg) > 2.0:
            g_score -= 2.5
            i_score -= 2.0
            adj_notes.append(f"DXY 1M +{dxy_chg}% (USD strength pressure)")
        else:
            g_score += 2.5
            i_score += 2.0
            adj_notes.append(f"DXY 1M {dxy_chg}% (USD softening relief)")

    if brent_chg is not None and abs(float(brent_chg)) > 6.0:
        if float(brent_chg) > 6.0:
            i_score -= 3.0
            adj_notes.append(f"Brent 1M +{brent_chg}% (inflation/current-account watch)")
        else:
            i_score += 2.5
            adj_notes.append(f"Brent 1M {brent_chg}% (crude relief)")

    rate_press = str(macro_json.get("india_macro", {}).get("rate_pressure", "")).upper()
    if "EASING" in rate_press:
        i_score += 3.0
        adj_notes.append("Indian rate pressure: Easing tailwind")
    elif "TIGHTENING" in rate_press:
        i_score -= 3.0
        adj_notes.append("Indian rate pressure: Tightening/inflation watch")

    return (
        round(float(np.clip(g_score, 0.0, 100.0)), 1),
        round(float(np.clip(i_score, 0.0, 100.0)), 1),
        adj_notes,
    )


def build_independent_wagner_and_pedicelli(sectors_output: list[dict]) -> dict[str, Any]:
    """Produces standalone Wagner and Pedicelli blocks (kept separate from RRG)."""
    wagner_ranked = sorted(sectors_output, key=lambda x: x["standalone_models"]["wagner"]["score"], reverse=True)
    pedicelli_ranked = sorted(sectors_output, key=lambda x: x["standalone_models"]["pedicelli"]["score"], reverse=True)

    return {
        "wagner": {
            "methodology": "Independent Wagner-style macro/regime alignment screen (adapted to NSE sector policy & macro sensitivity)",
            "required_inputs": ["RORO/macro stance", "Sector policy/macro sensitivity profile", "Engine B pillar scores"],
            "assumptions_and_adaptations": (
                "Adapted for NSE sectors using documented macro/policy sensitivity weights; does not claim verbatim "
                "replication of proprietary/institutional implementations."
            ),
            "confidence_level": "MEDIUM",
            "promising_sectors": [x["sector"] for x in wagner_ranked[:5]],
            "ranking": [
                {"rank": i + 1, "sector": x["sector"], "score": x["standalone_models"]["wagner"]["score"]}
                for i, x in enumerate(wagner_ranked)
            ],
        },
        "pedicelli": {
            "methodology": "Independent Pedicelli-style rotation & cycle-phase screen (adapted to sector cycle stage & macro context)",
            "required_inputs": ["Industry cycle stage", "Horizon catalyst alignment", "Macro/policy environment"],
            "assumptions_and_adaptations": (
                "Adapted as a standalone cycle/rotation perspective; kept completely independent of JdK RRG calculations."
            ),
            "confidence_level": "MEDIUM",
            "promising_sectors": [x["sector"] for x in pedicelli_ranked[:5]],
            "ranking": [
                {"rank": i + 1, "sector": x["sector"], "score": x["standalone_models"]["pedicelli"]["score"]}
                for i, x in enumerate(pedicelli_ranked)
            ],
        },
    }


def _horizon_outlook(score: float, horizon: str, catalysts: list[str], risks: list[str], confirmed: str) -> dict:
    if score >= 65.0:
        direction = "Constructive / Potential Outperformer"
    elif score >= 48.0:
        direction = "Selective / Range-Bound"
    else:
        direction = "Cautious / Headwind-Prone"

    return {
        "horizon": horizon,
        "expected_direction": direction,
        "supporting_catalysts": catalysts,
        "negative_catalysts": risks,
        "market_confirmation_status": confirmed,
        "disclaimer": "Research outlook only; not a buy/sell recommendation or guaranteed forecast.",
    }


def compute_engine_b_potential() -> dict[str, Any]:
    """Runs Engine B independently and writes docs/engine_b_potential.json."""
    macro_json = None
    macro_path = os.path.join(OUTPUT_DIR, "macro_policy.json")
    if os.path.exists(macro_path):
        try:
            with open(macro_path, "r") as f:
                macro_json = json.load(f)
        except Exception:
            macro_json = None

    # Optional read-only reference to Engine A's market confirmation label (never alters Engine B scores)
    engine_a_lookup: dict[str, dict] = {}
    eng_a_path = os.path.join(OUTPUT_DIR, "engine_a_leadership.json")
    if os.path.exists(eng_a_path):
        try:
            with open(eng_a_path, "r") as f:
                eng_a_data = json.load(f)
            for s_row in eng_a_data.get("sectors", []):
                engine_a_lookup[s_row["sector"]] = s_row
        except Exception:
            engine_a_lookup = {}

    macro_freshness = build_freshness_record(
        "Macro & Policy Feed (macro_policy.json + Policy/PLI Profiles)",
        (macro_json or {}).get("updated_at_utc"),
        stale_after_days=5,
        notes=(macro_json or {}).get("news_provider", "Static profile fallback where live feed absent"),
    )

    sectors_list = []
    for sec in ALL_SECTOR_SLUGS.keys():
        prof = SECTOR_POLICY_PROFILES.get(sec, DEFAULT_PROFILE)
        pli_b = prof["pli"]
        bud_b = prof["budget"]
        ind_b = prof["industry_cycle"]

        g_score, i_score, live_adj_notes = _adjust_macro_scores_from_live_feed(
            float(prof["global_macro"]["score"]),
            float(prof["indian_macro"]["score"]),
            macro_json,
        )

        pillar_scores = {
            "pli_policy": float(pli_b["score"]),
            "union_budget": float(bud_b["score"]),
            "global_macro": g_score,
            "indian_macro": i_score,
            "industry_fundamentals": float(ind_b["score"]),
        }

        total_w = sum(ENGINE_B_WEIGHTS.values())
        future_score = round(
            sum(pillar_scores[k] * ENGINE_B_WEIGHTS[k] for k in ENGINE_B_WEIGHTS) / total_w,
            1,
        )

        conf_map = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
        confs = [
            conf_map.get(str(pli_b.get("confidence", "LOW")).upper(), 1),
            conf_map.get(str(bud_b.get("confidence", "LOW")).upper(), 1),
            conf_map.get(str(prof["global_macro"].get("confidence", "LOW")).upper(), 1),
            conf_map.get(str(prof["indian_macro"].get("confidence", "LOW")).upper(), 1),
            conf_map.get(str(ind_b.get("confidence", "LOW")).upper(), 1),
        ]
        avg_conf = float(np.mean(confs))
        confidence_label = "HIGH" if avg_conf >= 2.5 else ("MEDIUM" if avg_conf >= 1.7 else "LOW")

        eng_a_sec = engine_a_lookup.get(sec)
        if eng_a_sec and eng_a_sec.get("leadership_score") is not None:
            a_sc = float(eng_a_sec["leadership_score"])
            if a_sc >= 65.0 and future_score >= 60.0:
                mkt_confirm = "Confirmed by Current Market Leadership"
            elif a_sc < 50.0 and future_score >= 60.0:
                mkt_confirm = "Not Yet Confirmed by Market (Macro/Policy Ahead of Price)"
            elif a_sc >= 60.0 and future_score < 50.0:
                mkt_confirm = "Market Strong / Forward Catalysts Mixed"
            else:
                mkt_confirm = "Weak Market & Moderate/Weak Forward Score"
        else:
            mkt_confirm = "Awaiting Engine A Comparison"

        risks = list(prof.get("risks", DEFAULT_PROFILE["risks"]))
        horizons_out = {
            "1-3M": _horizon_outlook(
                round(0.20 * pillar_scores["pli_policy"] + 0.15 * pillar_scores["union_budget"] + 0.25 * g_score + 0.25 * i_score + 0.15 * pillar_scores["industry_fundamentals"], 1),
                "1-3M",
                prof.get("catalysts_1_3m", []),
                risks,
                mkt_confirm,
            ),
            "3-6M": _horizon_outlook(
                future_score,
                "3-6M",
                prof.get("catalysts_3_6m", []),
                risks,
                mkt_confirm,
            ),
            "6-12M": _horizon_outlook(
                round(0.25 * pillar_scores["pli_policy"] + 0.25 * pillar_scores["union_budget"] + 0.15 * g_score + 0.15 * i_score + 0.20 * pillar_scores["industry_fundamentals"], 1),
                "6-12M",
                prof.get("catalysts_6_12m", []),
                risks,
                mkt_confirm,
            ),
        }

        wagner_sc = round(float(np.clip(0.5 * future_score + 0.5 * float(prof.get("wagner_bias", 50.0)), 0.0, 100.0)), 1)
        pedicelli_sc = round(float(np.clip(0.45 * pillar_scores["industry_fundamentals"] + 0.35 * i_score + 0.20 * float(prof.get("pedicelli_bias", 50.0)), 0.0, 100.0)), 1)

        sectors_list.append({
            "sector": sec,
            "future_potential_score": future_score,
            "confidence_level": confidence_label,
            "market_confirmation_status": mkt_confirm,
            "live_macro_adjustments": live_adj_notes,
            "pillar_scores": pillar_scores,
            "pli_analysis": pli_b,
            "union_budget_analysis": bud_b,
            "global_macro_analysis": {
                "score": g_score,
                "confidence": prof["global_macro"].get("confidence", "LOW"),
                "note": prof["global_macro"].get("note", ""),
            },
            "indian_macro_analysis": {
                "score": i_score,
                "confidence": prof["indian_macro"].get("confidence", "LOW"),
                "note": prof["indian_macro"].get("note", ""),
            },
            "industry_fundamentals_analysis": ind_b,
            "standalone_models": {
                "wagner": {"score": wagner_sc},
                "pedicelli": {"score": pedicelli_sc},
            },
            "horizons": horizons_out,
        })

    sectors_list.sort(key=lambda x: x["future_potential_score"], reverse=True)

    top_5_1_3m = [
        x["sector"]
        for x in sorted(
            sectors_list,
            key=lambda s: (
                0.20 * s["pillar_scores"]["pli_policy"]
                + 0.15 * s["pillar_scores"]["union_budget"]
                + 0.25 * s["pillar_scores"]["global_macro"]
                + 0.25 * s["pillar_scores"]["indian_macro"]
                + 0.15 * s["pillar_scores"]["industry_fundamentals"]
            ),
            reverse=True,
        )[:5]
    ]
    top_5_3_6m = [x["sector"] for x in sectors_list[:5]]
    top_5_6_12m = [
        x["sector"]
        for x in sorted(
            sectors_list,
            key=lambda s: (
                0.25 * s["pillar_scores"]["pli_policy"]
                + 0.25 * s["pillar_scores"]["union_budget"]
                + 0.15 * s["pillar_scores"]["global_macro"]
                + 0.15 * s["pillar_scores"]["indian_macro"]
                + 0.20 * s["pillar_scores"]["industry_fundamentals"]
            ),
            reverse=True,
        )[:5]
    ]

    wp_blocks = build_independent_wagner_and_pedicelli(sectors_list)

    payload = {
        "engine": "ENGINE_B_FUTURE_SECTOR_POTENTIAL",
        "generated_at_utc": utc_now_iso(),
        "weights": ENGINE_B_WEIGHTS,
        "horizons_supported": FUTURE_HORIZONS,
        "freshness": macro_freshness,
        "top_opportunities": {
            "top_5_1_3m": top_5_1_3m,
            "top_5_3_6m": top_5_3_6m,
            "top_5_6_12m": top_5_6_12m,
        },
        "independent_methodologies": wp_blocks,
        "sectors": sectors_list,
    }

    out_path = os.path.join(OUTPUT_DIR, "engine_b_potential.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[Engine B OK] Top 5 (3-6M): {top_5_3_6m} | Wagner Top: {wp_blocks['wagner']['promising_sectors'][:3]}")
    return payload


if __name__ == "__main__":
    compute_engine_b_potential()
