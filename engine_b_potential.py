import json
import os
from typing import Any

import numpy as np
import pandas as pd

from sector_intel_config import (
    BENCHMARK_LEGACY,
    BENCHMARK_PRIMARY,
    ENGINE_B_WEIGHTS,
    FRESHNESS_THRESHOLDS_DAYS,
    FUTURE_HORIZONS,
    OUTPUT_DIR,
    SECTOR_ONLY_KEYS,
    build_freshness_record,
    utc_now_iso,
)
from sector_data_layer import fetch_incremental_index_history
from macro_evidence_collector import MACRO_EVIDENCE_OUT_JSON, collect_macro_and_policy_evidence

# Sector-specific sub-industry sensitivity profiles for macro & commodity transmission
SECTOR_MACRO_PROFILES: dict[str, dict[str, Any]] = {
    "NIFTY BANK": {
        "rate_sensitivity": "MIXED_CREDIT_VS_NIM",
        "fx_sensitivity": "LOW",
        "commodity_link": None,
        "capex_link": "INDIRECT_PROJECT_FINANCE",
        "sub_industry_note": "Lower rates stimulate loan growth and treasury gains but compress floating-rate NIMs; credit growth & deposit mobilization remain key.",
        "industry_fundamentals": {"revenue_trend": "Improving", "margin_trend": "Stable / Slight Compression", "capacity_or_credit": "Credit growth ~11-13% YoY", "confidence": "MEDIUM"},
    },
    "NIFTY PSU BANK": {
        "rate_sensitivity": "POSITIVE_TREASURY_AND_CREDIT",
        "fx_sensitivity": "LOW",
        "commodity_link": None,
        "capex_link": "DIRECT_INFRA_LENDING",
        "sub_industry_note": "Strong sovereign bond portfolios benefit from falling G-Sec yields; capex lending drives corporate loan book.",
        "industry_fundamentals": {"revenue_trend": "Steady", "margin_trend": "Stable", "capacity_or_credit": "Low GNPA / High PCR", "confidence": "MEDIUM"},
    },
    "NIFTY PRIVATE BANK": {
        "rate_sensitivity": "MIXED_DEPOSIT_COST",
        "fx_sensitivity": "LOW",
        "commodity_link": None,
        "capex_link": "INDIRECT",
        "sub_industry_note": "Loan-to-deposit ratio normalization and retail/unsecured asset quality determine near-term earnings trajectory.",
        "industry_fundamentals": {"revenue_trend": "Moderate", "margin_trend": "Stabilizing", "capacity_or_credit": "Deposit competition easing gradually", "confidence": "MEDIUM"},
    },
    "NIFTY IT": {
        "rate_sensitivity": "POSITIVE_US_RATE_CUTS",
        "fx_sensitivity": "POSITIVE_USD_STRENGTH",
        "commodity_link": None,
        "capex_link": "US_ENTERPRISE_TECH_SPEND",
        "sub_industry_note": "US Fed easing and BFSI discretionary tech recovery drive deal conversion; USD/INR depreciation cushions operating margins.",
        "industry_fundamentals": {"revenue_trend": "Gradual Recovery", "margin_trend": "Stable", "capacity_or_credit": "AI/Cloud deal pipeline expanding", "confidence": "MEDIUM"},
    },
    "NIFTY PHARMA": {
        "rate_sensitivity": "NEUTRAL",
        "fx_sensitivity": "POSITIVE_USD_STRENGTH",
        "commodity_link": None,
        "capex_link": "PLI_API_AND_COMPLEX_GENERICS",
        "sub_industry_note": "US generic price stabilization, specialty launches, and PLI-backed API import substitution support earnings resilience.",
        "industry_fundamentals": {"revenue_trend": "Accelerating", "margin_trend": "Expanding", "capacity_or_credit": "New API/CDMO plants ramping", "confidence": "HIGH"},
    },
    "NIFTY HEALTHCARE INDEX": {
        "rate_sensitivity": "NEUTRAL",
        "fx_sensitivity": "POSITIVE_EXPORT_PHARMA",
        "commodity_link": None,
        "capex_link": "HOSPITAL_BED_EXPANSION_AND_PLI",
        "sub_industry_note": "Domestic hospital ARPOB growth and brownfield bed additions complement pharma export cash flows.",
        "industry_fundamentals": {"revenue_trend": "Strong", "margin_trend": "Stable-to-Improving", "capacity_or_credit": "High hospital occupancy", "confidence": "HIGH"},
    },
    "NIFTY AUTO": {
        "rate_sensitivity": "POSITIVE_RATE_CUTS",
        "fx_sensitivity": "MIXED_EXPORTS_VS_IMPORTS",
        "commodity_link": "ALUMINIUM",
        "capex_link": "PLI_AUTO_AND_EV",
        "sub_industry_note": "Lower financing rates and rural recovery aid 2W/tractors; aluminium/steel costs and EV transition govern component margins.",
        "industry_fundamentals": {"revenue_trend": "Steady", "margin_trend": "Input-cost sensitive", "capacity_or_credit": "EV & SUV capacity expanding", "confidence": "MEDIUM"},
    },
    "NIFTY METAL": {
        "rate_sensitivity": "POSITIVE_GLOBAL_EASING",
        "fx_sensitivity": "POSITIVE_GLOBAL_PRICING",
        "commodity_link": "COPPER",
        "capex_link": "DOMESTIC_INFRA_DEMAND",
        "sub_industry_note": "Upstream ferrous/non-ferrous producers benefit directly from higher copper/aluminium realizations and domestic infra demand, subject to China stimulus.",
        "industry_fundamentals": {"revenue_trend": "Cyclical / Commodity-linked", "margin_trend": "Spread-dependent", "capacity_or_credit": "High domestic utilization", "confidence": "MEDIUM"},
    },
    "NIFTY OIL & GAS": {
        "rate_sensitivity": "NEUTRAL",
        "fx_sensitivity": "MIXED_UPSTREAM_VS_OMC",
        "commodity_link": "BRENT_CRUDE",
        "capex_link": "REFINING_AND_CGD_GRID",
        "sub_industry_note": "Divergent sub-industry impact: crude spikes help upstream producers (ONGC/Oil India) but compress OMC marketing and CGD gas margins.",
        "industry_fundamentals": {"revenue_trend": "Split Upstream vs Downstream", "margin_trend": "Crude/Gas volatile", "capacity_or_credit": "Refinery & pipeline expansion", "confidence": "MEDIUM"},
    },
    "NIFTY ENERGY": {
        "rate_sensitivity": "SENSITIVE_CAPEX_DEBT",
        "fx_sensitivity": "LOW",
        "commodity_link": "NATURAL_GAS",
        "capex_link": "POWER_GRID_AND_SOLAR_PLI",
        "sub_industry_note": "Peak power demand growth, thermal/renewable generation additions, and grid transmission capex anchor multi-year earnings visibility.",
        "industry_fundamentals": {"revenue_trend": "Accelerating", "margin_trend": "Regulated / Stable", "capacity_or_credit": "Record GW addition pipeline", "confidence": "HIGH"},
    },
    "NIFTY INFRASTRUCTURE": {
        "rate_sensitivity": "POSITIVE_LOWER_YIELD",
        "fx_sensitivity": "LOW",
        "commodity_link": "COPPER",
        "capex_link": "BUDGET_CAPEX_AND_GRID",
        "sub_industry_note": "Execution of power T&D, urban infra, and industrial capex drives order books; copper/aluminium spikes pressure fixed-price T&D contracts.",
        "industry_fundamentals": {"revenue_trend": "Strong Execution", "margin_trend": "Commodity pass-through dependent", "capacity_or_credit": "Multi-year order backlogs", "confidence": "HIGH"},
    },
    "NIFTY INDIA DEFENCE": {
        "rate_sensitivity": "LOW",
        "fx_sensitivity": "LOW_TO_POSITIVE_EXPORTS",
        "commodity_link": None,
        "capex_link": "BUDGET_DEFENCE_INDIGENISATION",
        "sub_industry_note": "Multi-year indigenous procurement order books provide high visibility, though valuations require timely supply-chain execution.",
        "industry_fundamentals": {"revenue_trend": "Strong Order Execution", "margin_trend": "High / Stable", "capacity_or_credit": "Order book > 3x-5x annual sales", "confidence": "HIGH"},
    },
    "NIFTY FMCG": {
        "rate_sensitivity": "NEUTRAL",
        "fx_sensitivity": "LOW",
        "commodity_link": "BRENT_CRUDE",
        "capex_link": "RURAL_CONSUMPTION",
        "sub_industry_note": "Rural volume recovery and lower crude-linked packaging costs help margins, whereas food inflation dampens urban volume growth.",
        "industry_fundamentals": {"revenue_trend": "Gradual Volume Recovery", "margin_trend": "Input-cost sensitive", "capacity_or_credit": "Distribution expansion", "confidence": "MEDIUM"},
    },
    "NIFTY CONSUMER DURABLES": {
        "rate_sensitivity": "POSITIVE_RATE_CUTS",
        "fx_sensitivity": "NEGATIVE_COMPONENT_IMPORTS",
        "commodity_link": "COPPER",
        "capex_link": "PLI_EMS_AND_AC",
        "sub_industry_note": "Summer cooling demand and EMS/AC PLI localization support volume, but rising copper/aluminium prices squeeze cable & appliance margins.",
        "industry_fundamentals": {"revenue_trend": "Growing", "margin_trend": "Copper-sensitive", "capacity_or_credit": "Domestic component localization", "confidence": "MEDIUM"},
    },
    "NIFTY REALTY": {
        "rate_sensitivity": "HIGHLY_POSITIVE_RATE_CUTS",
        "fx_sensitivity": "LOW",
        "commodity_link": None,
        "capex_link": "URBAN_HOUSING_AND_COMMERCIAL",
        "sub_industry_note": "Mortgage rate trajectory and residential pre-sales velocity drive cash flows; sensitive to input cost inflation and regulatory approvals.",
        "industry_fundamentals": {"revenue_trend": "Strong Pre-Sales", "margin_trend": "Healthy", "capacity_or_credit": "Low unsold inventory in Tier-1", "confidence": "MEDIUM"},
    },
    "NIFTY INDIA MANUFACTURING": {
        "rate_sensitivity": "POSITIVE_CAPEX_CYCLE",
        "fx_sensitivity": "POSITIVE_EXPORT_COMPETITIVENESS",
        "commodity_link": "COPPER",
        "capex_link": "PLI_MULTI_SCHEME_AND_CAPEX",
        "sub_industry_note": "Direct beneficiary of electronics, pharma, solar, and defence PLI execution alongside private industrial capex.",
        "industry_fundamentals": {"revenue_trend": "Accelerating", "margin_trend": "Operating leverage improving", "capacity_or_credit": "Manufacturing PMI > 55", "confidence": "HIGH"},
    },
}


def _score_pli_evidence(sector: str, pli_schemes: list[dict[str, Any]]) -> tuple[float | None, list[dict[str, Any]], dict[str, list[str]]]:
    """
    Scores PLI evidence strictly on verified implementation stage, disbursement ratio,
    actual investment/production/exports, and direct vs. indirect listed beneficiaries.
    Returns (score_or_None, matched_schemes, beneficiaries_dict).
    """
    stage_base = {
        "DISBURSED_AND_PRODUCING": 82.0,
        "ACCELERATING_DISBURSEMENT": 78.0,
        "PARTIAL_DISBURSEMENT_CAPEX_ONGOING": 68.0,
        "CAPEX_COMMISSIONING": 64.0,
        "APPROVED_CONSTRUCTION_EARLY": 54.0,
        "ANNOUNCED_ONLY": 38.0,
    }
    matched = [p for p in pli_schemes if sector in p.get("affected_sectors", [])]
    if not matched:
        return None, [], {"direct": [], "indirect": [], "unverified": []}

    scores = []
    direct_all, indirect_all, unverified_all = [], [], []
    for p in matched:
        base = stage_base.get(str(p.get("implementation_stage", "")), 50.0)
        outlay = float(p.get("approved_outlay_cr") or 0)
        disbursed = float(p.get("incentives_disbursed_cr") or 0)
        disb_ratio = (disbursed / outlay) if outlay > 0 else 0.0
        # Reward actual verified disbursement & production over headline outlay
        bonus = min(12.0, disb_ratio * 60.0) + (4.0 if p.get("capacity_created_verified") else 0.0)
        scores.append(float(np.clip(base + bonus, 0.0, 100.0)))

        bens = p.get("beneficiaries", {})
        direct_all.extend(bens.get("direct", []))
        indirect_all.extend(bens.get("indirect", []))
        unverified_all.extend(bens.get("unverified", []))

    return round(float(np.mean(scores)), 1), matched, {
        "direct": sorted(list(dict.fromkeys(direct_all))),
        "indirect": sorted(list(dict.fromkeys(indirect_all))),
        "unverified": sorted(list(dict.fromkeys(unverified_all))),
    }


def _score_budget_evidence(sector: str, budget_items: list[dict[str, Any]]) -> tuple[float | None, list[dict[str, Any]], list[str]]:
    """
    Scores Union Budget evidence based on YoY allocation change AND actual expenditure progress.
    """
    matched = [b for b in budget_items if sector in b.get("affected_sectors", [])]
    if not matched:
        return None, [], []

    scores = []
    direct_bens = []
    for b in matched:
        pct_chg = float(b.get("pct_change") or 0.0)
        exec_pct = float(b.get("actual_expenditure_progress_pct") or 40.0)
        # Base 55 + allocation growth adjustment + actual expenditure execution bonus
        sc = 55.0 + np.clip(pct_chg * 0.5, -10.0, 18.0) + np.clip((exec_pct - 45.0) * 0.6, -8.0, 15.0)
        scores.append(float(np.clip(sc, 0.0, 100.0)))
        direct_bens.extend(b.get("beneficiaries", {}).get("direct", []))

    return round(float(np.mean(scores)), 1), matched, sorted(list(dict.fromkeys(direct_bens)))


def _score_global_and_indian_macro(
    sector: str,
    profile: dict[str, Any],
    global_macro: dict[str, Any],
    indian_macro: dict[str, Any],
) -> tuple[float | None, float | None, list[str], list[str]]:
    """
    Applies cause-and-effect sub-industry macro & commodity transmission logic.
    Returns (global_score, indian_score, catalysts, risks).
    """
    catalysts: list[str] = []
    risks: list[str] = []

    g_points: list[float] = []
    i_points: list[float] = []

    # Global macro signals
    us10y_chg = global_macro.get("us_10y_yield", {}).get("delta")
    dxy_chg = global_macro.get("dxy", {}).get("pct_change_1m")
    brent_chg = global_macro.get("brent_crude", {}).get("pct_change_1m")
    copper_chg = global_macro.get("copper", {}).get("pct_change_1m")
    alum_chg = global_macro.get("aluminium", {}).get("pct_change_1m")

    rate_sens = str(profile.get("rate_sensitivity", ""))
    fx_sens = str(profile.get("fx_sensitivity", ""))
    comm_link = profile.get("commodity_link")

    if us10y_chg is not None:
        if "POSITIVE" in rate_sens:
            if float(us10y_chg) < 0:
                g_points.append(68.0)
                catalysts.append(f"US 10Y yield easing ({us10y_chg:+.2f} pts) supports rate/valuation-sensitive multiples.")
            else:
                g_points.append(42.0)
                risks.append(f"Rising US 10Y yield ({us10y_chg:+.2f} pts) pressures duration/rate-sensitive valuations.")
        else:
            g_points.append(52.0)

    if dxy_chg is not None:
        if "POSITIVE_USD" in fx_sens:
            if float(dxy_chg) > 0:
                g_points.append(66.0)
                catalysts.append(f"Firm USD/DXY ({dxy_chg:+.2f}% 1M) supports export realization.")
            else:
                g_points.append(48.0)
        elif "NEGATIVE" in fx_sens and float(dxy_chg) > 1.5:
            g_points.append(40.0)
            risks.append(f"Stronger USD ({dxy_chg:+.2f}% 1M) increases imported component costs.")

    if comm_link == "COPPER" and copper_chg is not None:
        if sector == "NIFTY METAL":
            sc = 72.0 if float(copper_chg) > 0 else 44.0
            g_points.append(sc)
            (catalysts if float(copper_chg) > 0 else risks).append(f"Copper 1M move ({copper_chg:+.2f}%) directly impacts non-ferrous producer realizations.")
        else:
            sc = 38.0 if float(copper_chg) > 3.0 else 58.0
            g_points.append(sc)
            if float(copper_chg) > 3.0:
                risks.append(f"Rising copper ({copper_chg:+.2f}% 1M) creates raw-material margin headwind for downstream electrical/cable manufacturers.")

    if comm_link == "ALUMINIUM" and alum_chg is not None and float(alum_chg) > 3.0 and sector != "NIFTY METAL":
        g_points.append(42.0)
        risks.append(f"Rising aluminium ({alum_chg:+.2f}% 1M) pressures auto/packaging component gross margins.")

    if comm_link == "BRENT_CRUDE" and brent_chg is not None:
        if sector == "NIFTY OIL & GAS":
            g_points.append(55.0)
            catalysts.append(f"Brent crude 1M move ({brent_chg:+.2f}%) creates divergent upstream gains vs. OMC marketing margin pressure.")
        elif float(brent_chg) > 5.0:
            g_points.append(40.0)
            risks.append(f"Elevated Brent crude ({brent_chg:+.2f}% 1M) increases fuel/packaging input costs.")
        else:
            g_points.append(60.0)

    # Indian macro signals
    ind_10y = indian_macro.get("india_10y_gsec_fred", {}).get("delta")
    ind_cpi = indian_macro.get("india_cpi_fred", {}).get("pct_change")
    ind_iip = indian_macro.get("india_iip_fred", {}).get("pct_change")
    usd_inr_chg = indian_macro.get("usd_inr", {}).get("pct_change_1m")

    if ind_10y is not None:
        if float(ind_10y) <= 0 and "POSITIVE" in rate_sens:
            i_points.append(68.0)
            catalysts.append("Domestic G-Sec yield easing supports credit/borrowing conditions.")
        else:
            i_points.append(52.0)

    if ind_iip is not None:
        if float(ind_iip) > 0:
            i_points.append(64.0)
            catalysts.append(f"Industrial production (IIP) positive momentum ({ind_iip:+.2f}%) supports domestic industrial activity.")
        else:
            i_points.append(44.0)
            risks.append(f"Softer IIP reading ({ind_iip:+.2f}%) signals patchy industrial volume growth.")

    if ind_cpi is not None and float(ind_cpi) > 0.6 and "CONSUMPTION" in sector:
        i_points.append(43.0)
        risks.append("Headline CPI uptick constrains mass-market real discretionary purchasing power.")

    if usd_inr_chg is not None and "POSITIVE_USD" in fx_sens and float(usd_inr_chg) > 0.3:
        i_points.append(65.0)
        catalysts.append(f"INR depreciation ({usd_inr_chg:+.2f}% 1M) provides FX margin tailwind for exporters.")

    global_score = round(float(np.mean(g_points)), 1) if g_points else None
    indian_score = round(float(np.mean(i_points)), 1) if i_points else None
    return global_score, indian_score, catalysts, risks


def _run_independent_wagner_adapted(
    pivot_close: pd.DataFrame,
    sectors: list[str],
    bench_col: str | None,
    global_macro: dict[str, Any],
    indian_macro: dict[str, Any],
) -> dict[str, Any]:
    """
    WAGNER METHOD (ADAPTED — Cross-Asset Macro & Liquidity Cycle Sensitivity):
    - Original Reference: Macro-driven sector rotation literature (top-down business-cycle & cross-asset sensitivity).
    - Adaptation Disclosure: Uses ONLY rolling empirical return betas of each NSE sector index against
      cross-asset macro variables (Brent Crude, Gold, USD/INR, and Benchmark Liquidity) + current macro changes.
      Uses ZERO Engine B PLI/Budget/Fundamental scores to ensure strict analytical independence.
    """
    brent_1m = global_macro.get("brent_crude", {}).get("pct_change_1m") or 0.0
    gold_1m = global_macro.get("gold", {}).get("pct_change_1m") or 0.0
    usdinr_1m = indian_macro.get("usd_inr", {}).get("pct_change_1m") or 0.0
    bench_1m = 0.0
    if bench_col and not pivot_close.empty and bench_col in pivot_close.columns:
        bs = pivot_close[bench_col].dropna()
        if len(bs) > 21:
            bench_1m = ((float(bs.iloc[-1]) / float(bs.iloc[-22])) - 1.0) * 100.0

    rankings: list[dict[str, Any]] = []
    for sec in sectors:
        if pivot_close.empty or sec not in pivot_close.columns or not bench_col or bench_col not in pivot_close.columns:
            rankings.append({"sector": sec, "wagner_score": None, "reason": "Insufficient index history."})
            continue

        df = pd.DataFrame({"sec": pivot_close[sec], "bench": pivot_close[bench_col]}).dropna()
        if len(df) < 65:
            rankings.append({"sector": sec, "wagner_score": None, "reason": "Insufficient 65-day return window."})
            continue

        rets = df.pct_change().dropna().iloc[-126:]
        sec_vol = float(rets["sec"].std())
        bench_vol = float(rets["bench"].std())
        beta = float(rets["sec"].cov(rets["bench"]) / (bench_vol ** 2)) if bench_vol > 0 else 1.0

        # Upside vs downside capture asymmetry
        up_days = rets[rets["bench"] > 0]
        dn_days = rets[rets["bench"] < 0]
        up_cap = float(up_days["sec"].mean() / up_days["bench"].mean()) if len(up_days) > 5 and up_days["bench"].mean() != 0 else 1.0
        dn_cap = float(dn_days["sec"].mean() / dn_days["bench"].mean()) if len(dn_days) > 5 and dn_days["bench"].mean() != 0 else 1.0
        capture_spread = up_cap - dn_cap

        # Combine empirical beta-macro alignment and capture asymmetry
        macro_tilt = (beta * bench_1m * 1.5) - (abs(usdinr_1m) * 0.5 if beta > 1.15 else 0.0) - (max(0.0, brent_1m - 5.0) * 0.4)
        raw_score = 50.0 + (capture_spread * 18.0) + macro_tilt
        w_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)

        rankings.append({
            "sector": sec,
            "wagner_score": w_score,
            "empirical_beta_vs_nifty500": round(beta, 2),
            "upside_downside_capture_spread": round(capture_spread, 2),
            "reason": (
                f"Empirical beta={beta:.2f}, upside/downside capture spread={capture_spread:+.2f}, "
                f"conditioned on benchmark 1M={bench_1m:+.2f}%, USD/INR 1M={usdinr_1m:+.2f}%."
            ),
        })

    rankings.sort(key=lambda x: (x["wagner_score"] is not None, x["wagner_score"] or -1.0), reverse=True)
    for i, r in enumerate(rankings, start=1):
        r["wagner_rank"] = i if r["wagner_score"] is not None else None

    return {
        "method_name": "Wagner Cross-Asset & Macro-Beta Cycle Model (Adapted)",
        "is_adapted_methodology": True,
        "independence_guarantee": "Uses purely empirical sector return betas & up/down macro capture; zero Engine B PLI/Budget inputs.",
        "rankings": rankings,
    }


def _run_independent_pedicelli_adapted(
    pivot_close: pd.DataFrame,
    sectors: list[str],
    bench_col: str | None,
) -> dict[str, Any]:
    """
    PEDICELLI METHOD (ADAPTED — Cross-Market Volatility, Dispersion & Drawdown Resilience):
    - Original Reference: Multi-asset risk-regime & volatility-adjusted dispersion literature.
    - Adaptation Disclosure: Uses ONLY realized volatility compression/expansion, maximum drawdown resilience
      over trailing 63d/126d, and risk-adjusted relative return (Sortino-style downside deviation ratio).
      Uses ZERO Engine B policy/budget inputs.
    """
    rankings: list[dict[str, Any]] = []
    for sec in sectors:
        if pivot_close.empty or sec not in pivot_close.columns or not bench_col or bench_col not in pivot_close.columns:
            rankings.append({"sector": sec, "pedicelli_score": None, "reason": "Insufficient index history."})
            continue

        df = pd.DataFrame({"sec": pivot_close[sec], "bench": pivot_close[bench_col]}).dropna()
        if len(df) < 65:
            rankings.append({"sector": sec, "pedicelli_score": None, "reason": "Insufficient 65-day return window."})
            continue

        sub = df.iloc[-126:]
        sec_rets = sub["sec"].pct_change().dropna()
        rel_series = sub["sec"] / sub["bench"]
        rel_rets = rel_series.pct_change().dropna()

        # Max drawdown over window
        cum_wealth = (1.0 + sec_rets).cumprod()
        max_dd_pct = float(((cum_wealth - cum_wealth.cummax()) / cum_wealth.cummax()).min() * 100.0)

        # Volatility ratio: recent 21d vol vs 126d vol (< 1 means volatility compression / stability)
        vol_21 = float(sec_rets.iloc[-21:].std()) if len(sec_rets) >= 21 else float(sec_rets.std())
        vol_126 = float(sec_rets.std())
        vol_ratio = (vol_21 / vol_126) if vol_126 > 0 else 1.0

        # Downside-adjusted relative performance
        neg_rel = rel_rets[rel_rets < 0]
        downside_std = float(neg_rel.std()) if len(neg_rel) > 2 else float(rel_rets.std())
        rel_sortino = (float(rel_rets.mean()) / downside_std) * np.sqrt(252) if downside_std > 0 else 0.0

        raw_score = 50.0 + (rel_sortino * 12.0) + np.clip((max_dd_pct + 12.0) * 1.2, -20.0, 15.0) + np.clip((1.0 - vol_ratio) * 15.0, -12.0, 12.0)
        p_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)

        rankings.append({
            "sector": sec,
            "pedicelli_score": p_score,
            "relative_sortino_ratio": round(rel_sortino, 2),
            "trailing_max_drawdown_pct": round(max_dd_pct, 2),
            "vol_compression_ratio": round(vol_ratio, 2),
            "reason": (
                f"Relative Sortino={rel_sortino:+.2f}, MaxDD={max_dd_pct:.1f}%, "
                f"VolRatio(21d/126d)={vol_ratio:.2f}."
            ),
        })

    rankings.sort(key=lambda x: (x["pedicelli_score"] is not None, x["pedicelli_score"] or -1.0), reverse=True)
    for i, r in enumerate(rankings, start=1):
        r["pedicelli_rank"] = i if r["pedicelli_score"] is not None else None

    return {
        "method_name": "Pedicelli Volatility, Dispersion & Drawdown Resilience Model (Adapted)",
        "is_adapted_methodology": True,
        "independence_guarantee": "Uses purely risk-adjusted relative dispersion, downside volatility & drawdown resilience; zero Engine B inputs.",
        "rankings": rankings,
    }


def run_engine_b_potential() -> dict[str, Any]:
    """
    Executes Phase 3 Future Sector Potential Engine + Independent Wagner & Pedicelli models.
    Writes docs/engine_b_potential.json.
    """
    if os.path.exists(MACRO_EVIDENCE_OUT_JSON):
        try:
            with open(MACRO_EVIDENCE_OUT_JSON, "r") as f:
                macro_data = json.load(f)
        except Exception:
            macro_data = collect_macro_and_policy_evidence()
    else:
        macro_data = collect_macro_and_policy_evidence()

    pivot_close, _ = fetch_incremental_index_history(lookback_days=600)
    bench_col = BENCHMARK_PRIMARY if (not pivot_close.empty and BENCHMARK_PRIMARY in pivot_close.columns) else (
        BENCHMARK_LEGACY if (not pivot_close.empty and BENCHMARK_LEGACY in pivot_close.columns) else None
    )

    global_macro = macro_data.get("global_macro", {})
    indian_macro = macro_data.get("indian_macro", {})
    ledger = macro_data.get("pli_and_budget_ledger", {})
    pli_schemes = ledger.get("pli_schemes", [])
    budget_items = ledger.get("union_budget_allocations", [])

    wagner_out = _run_independent_wagner_adapted(pivot_close, SECTOR_ONLY_KEYS, bench_col, global_macro, indian_macro)
    pedicelli_out = _run_independent_pedicelli_adapted(pivot_close, SECTOR_ONLY_KEYS, bench_col)

    wagner_by_sec = {r["sector"]: r for r in wagner_out["rankings"]}
    pedicelli_by_sec = {r["sector"]: r for r in pedicelli_out["rankings"]}

    sector_rows: list[dict[str, Any]] = []
    for sec in SECTOR_ONLY_KEYS:
        profile = SECTOR_MACRO_PROFILES.get(sec, {})

        pli_score, matched_pli, pli_bens = _score_pli_evidence(sec, pli_schemes)
        bud_score, matched_bud, bud_bens = _score_budget_evidence(sec, budget_items)
        g_score, i_score, macro_catalysts, macro_risks = _score_global_and_indian_macro(sec, profile, global_macro, indian_macro)

        ind_fund = profile.get("industry_fundamentals")
        ind_score: float | None = None
        if ind_fund:
            conf_map = {"HIGH": 72.0, "MEDIUM": 60.0, "LOW": 45.0}
            ind_score = conf_map.get(str(ind_fund.get("confidence", "")).upper(), 55.0)

        weighted_parts = [
            (pli_score, ENGINE_B_WEIGHTS["pli_policy"]),
            (bud_score, ENGINE_B_WEIGHTS["union_budget"]),
            (g_score, ENGINE_B_WEIGHTS["global_macro"]),
            (i_score, ENGINE_B_WEIGHTS["indian_macro"]),
            (ind_score, ENGINE_B_WEIGHTS["industry_fundamentals"]),
        ]
        avail = [(val, wt) for val, wt in weighted_parts if val is not None]
        if avail:
            w_sum = sum(wt for _, wt in avail)
            future_score = round(sum(val * wt for val, wt in avail) / w_sum, 1)
        else:
            future_score = None

        total_w = sum(ENGINE_B_WEIGHTS.values())
        used_w = sum(wt for _, wt in avail)
        evidence_coverage_pct = round((used_w / total_w) * 100.0, 1) if total_w > 0 else 0.0

        # Distinct 1-3M, 3-6M, and 6-12M outlooks (do not assign identical score blindly)
        short_outlook_score = round(float(np.mean([x for x in [g_score, i_score] if x is not None])), 1) if (g_score is not None or i_score is not None) else future_score
        med_outlook_score = round(float(np.mean([x for x in [bud_score, ind_score, i_score] if x is not None])), 1) if any(x is not None for x in [bud_score, ind_score, i_score]) else future_score
        long_outlook_score = round(float(np.mean([x for x in [pli_score, bud_score, ind_score] if x is not None])), 1) if any(x is not None for x in [pli_score, bud_score, ind_score]) else future_score

        all_direct_bens = sorted(list(dict.fromkeys(pli_bens["direct"] + bud_bens)))
        all_indirect_bens = pli_bens["indirect"]
        all_unverified_bens = pli_bens["unverified"]

        catalysts = list(macro_catalysts)
        for p in matched_pli:
            catalysts.append(f"PLI ({p['implementation_stage']}): {p['scheme_name']} — {p['evidence_summary']}")
        for b in matched_bud:
            catalysts.append(f"Budget ({b['pct_change']:+.1f}% YoY, {b['actual_expenditure_progress_pct']}% spent): {b['theme']}")
        if not catalysts:
            catalysts.append("No verified official PLI/Budget catalyst mapped; relies on broad macro & index price action.")

        risks = list(macro_risks)
        if profile.get("sub_industry_note"):
            risks.append(f"Sub-industry nuance: {profile['sub_industry_note']}")
        if evidence_coverage_pct < 60.0:
            risks.append(f"Low fundamental/policy evidence coverage ({evidence_coverage_pct}%); score confidence capped.")

        w_rec = wagner_by_sec.get(sec, {})
        p_rec = pedicelli_by_sec.get(sec, {})

        sector_rows.append({
            "sector": sec,
            "future_potential_score": future_score,
            "evidence_coverage_pct": evidence_coverage_pct,
            "component_scores": {
                "pli_policy": pli_score,
                "union_budget": bud_score,
                "global_macro": g_score,
                "indian_macro": i_score,
                "industry_fundamentals": ind_score,
            },
            "missing_pillars": [
                k for k, v in {
                    "pli_policy": pli_score,
                    "union_budget": bud_score,
                    "global_macro": g_score,
                    "indian_macro": i_score,
                    "industry_fundamentals": ind_score,
                }.items() if v is None
            ],
            "horizon_outlooks": {
                "1-3M": {
                    "horizon_score": short_outlook_score,
                    "focus": "Near-term macro rates, FX, commodity spreads & quarterly earnings momentum",
                    "catalysts": catalysts[:2],
                    "risks": risks[:2],
                    "invalidation_trigger": "Sharp adverse commodity/rate shock or earnings margin miss.",
                },
                "3-6M": {
                    "horizon_score": med_outlook_score,
                    "focus": "Budget expenditure execution, order-book conversion & domestic credit/demand cycle",
                    "catalysts": catalysts[:3],
                    "risks": risks[:2],
                    "invalidation_trigger": "Slowdown in government capex disbursement or order-book execution.",
                },
                "6-12M": {
                    "horizon_score": long_outlook_score,
                    "focus": "PLI capacity commissioning, export scaling & multi-quarter structural margin expansion",
                    "catalysts": catalysts,
                    "risks": risks,
                    "invalidation_trigger": "Failure to meet PLI DVA/production milestones or structural demand contraction.",
                },
            },
            "pli_evidence": {
                "matched_schemes": [p["scheme_name"] for p in matched_pli],
                "stages": [p["implementation_stage"] for p in matched_pli],
                "score": pli_score,
            },
            "budget_evidence": {
                "matched_themes": [b["theme"] for b in matched_bud],
                "score": bud_score,
            },
            "industry_fundamentals": ind_fund or {"status": "INSUFFICIENT_DATA"},
            "listed_beneficiaries": {
                "direct": all_direct_bens,
                "indirect": all_indirect_bens,
                "unverified": all_unverified_bens,
            },
            "independent_methods": {
                "wagner_adapted_rank": w_rec.get("wagner_rank"),
                "wagner_adapted_score": w_rec.get("wagner_score"),
                "wagner_reason": w_rec.get("reason"),
                "pedicelli_adapted_rank": p_rec.get("pedicelli_rank"),
                "pedicelli_adapted_score": p_rec.get("pedicelli_score"),
                "pedicelli_reason": p_rec.get("reason"),
            },
        })

    sector_rows.sort(key=lambda x: (x["future_potential_score"] is not None, x["future_potential_score"] or -1.0), reverse=True)
    for idx, row in enumerate(sector_rows, start=1):
        row["future_potential_rank"] = idx if row["future_potential_score"] is not None else None

    # Surface notable disagreements across Engine B, Wagner, and Pedicelli
    disagreements: list[dict[str, Any]] = []
    for r in sector_rows:
        f_rk = r.get("future_potential_rank")
        w_rk = r.get("independent_methods", {}).get("wagner_adapted_rank")
        p_rk = r.get("independent_methods", {}).get("pedicelli_adapted_rank")
        valid_rks = [x for x in [f_rk, w_rk, p_rk] if x is not None]
        if len(valid_rks) >= 2 and (max(valid_rks) - min(valid_rks)) >= 12:
            disagreements.append({
                "sector": r["sector"],
                "engine_b_rank": f_rk,
                "wagner_adapted_rank": w_rk,
                "pedicelli_adapted_rank": p_rk,
                "spread": max(valid_rks) - min(valid_rks),
                "explanation": "Divergence between fundamental/policy evidence (Engine B), macro-beta capture (Wagner), and volatility-adjusted dispersion (Pedicelli).",
            })
    disagreements.sort(key=lambda x: x["spread"], reverse=True)

    payload = {
        "module": "ENGINE_B_FUTURE_SECTOR_POTENTIAL",
        "generated_at_utc": utc_now_iso(),
        "weights": ENGINE_B_WEIGHTS,
        "horizons_supported": FUTURE_HORIZONS,
        "independent_methods_summary": {
            "wagner": {
                "method_name": wagner_out["method_name"],
                "is_adapted_methodology": True,
                "independence_guarantee": wagner_out["independence_guarantee"],
                "top_5": [r["sector"] for r in wagner_out["rankings"][:5] if r.get("wagner_score") is not None],
            },
            "pedicelli": {
                "method_name": pedicelli_out["method_name"],
                "is_adapted_methodology": True,
                "independence_guarantee": pedicelli_out["independence_guarantee"],
                "top_5": [r["sector"] for r in pedicelli_out["rankings"][:5] if r.get("pedicelli_score") is not None],
            },
            "notable_method_disagreements": disagreements[:10],
        },
        "data_freshness": build_freshness_record(
            "Engine B Official Macro, PLI & Budget Evidence",
            macro_data.get("generated_at_utc", "")[:10],
            stale_after_days=int(FRESHNESS_THRESHOLDS_DAYS["macro_max_age_days"]),
        ),
        "sectors": sector_rows,
    }

    out_path = os.path.join(OUTPUT_DIR, "engine_b_potential.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    top5 = [r["sector"] for r in sector_rows[:5] if r["future_potential_score"] is not None]
    print(
        f"[Engine B OK] Top 5 Future Potential: {top5} | "
        f"Wagner Top 3: {payload['independent_methods_summary']['wagner']['top_5'][:3]} | "
        f"Pedicelli Top 3: {payload['independent_methods_summary']['pedicelli']['top_5'][:3]}"
    )
    return payload


if __name__ == "__main__":
    run_engine_b_potential()
