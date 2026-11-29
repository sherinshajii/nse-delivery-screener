import os
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "docs")
CACHE_DIR = os.path.join(BASE_DIR, "data_cache")
INDEX_CACHE_DIR = os.path.join(BASE_DIR, "index_cache")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(INDEX_CACHE_DIR, exist_ok=True)

# Benchmarks & Return Horizons (includes 1W per Phase 1 specification)
BENCHMARK_PRIMARY = "NIFTY 500"
BENCHMARK_LEGACY = "NIFTY 50"

RETURN_HORIZONS_DAYS: dict[str, int] = {
    "1W": 5,
    "1M": 21,
    "3M": 63,
    "6M": 126,
    "12M": 252,
}

FUTURE_HORIZONS: list[str] = ["1-3M", "3-6M", "6-12M"]

# Configurable RRG windows & methodology defaults
RRG_WINDOWS_WEEKS: dict[str, int] = {
    "8W": 8,
    "10W": 10,
    "13W": 13,
    "26W": 26,
}

RRG_CONFIG: dict[str, object] = {
    "default_window": "10W",
    "default_smoothing_weeks": 10,
    "trail_weeks": 8,
    "benchmark": BENCHMARK_PRIMARY,
    "methodology": "JdK RS-Ratio & RS-Momentum on weekly closes normalized around 100",
}

# Eight Final Sector Classifications
FINAL_CLASSIFICATIONS: list[str] = [
    "STRONG LEADERS",
    "EMERGING LEADERS",
    "FUTURE OPPORTUNITIES",
    "MACRO-STRONG / MARKET-WEAK",
    "WEAKENING LEADERS",
    "RECOVERY CANDIDATES",
    "LAGGING SECTORS",
    "INSUFFICIENT DATA",
]

# Data Freshness & Coverage Thresholds
DATA_FRESHNESS_LABELS: list[str] = [
    "LIVE",
    "LATEST_OFFICIAL_EOD",
    "CACHED",
    "STALE",
    "MISSING",
    "ESTIMATED",
]

FRESHNESS_THRESHOLDS_DAYS: dict[str, int] = {
    "index_max_age_days": 5,
    "constituent_max_age_days": 5,
    "macro_max_age_days": 14,
    "policy_budget_max_age_days": 90,
}

CONSTITUENT_COVERAGE_THRESHOLDS: dict[str, float] = {
    "min_valid_coverage_pct": 50.0,
    "high_confidence_coverage_pct": 80.0,
    "min_constituents_for_breadth": 5,
}

CONFIDENCE_THRESHOLDS: dict[str, float] = {
    "high_min_score": 72.0,
    "medium_min_score": 45.0,
    "low_min_score": 20.0,
}

# Scoring Configuration (Engine A, Engine B, Combined & Alternative Test Weights)
ENGINE_A_WEIGHTS: dict[str, float] = {
    "multi_period_performance": 0.25,
    "relative_strength": 0.25,
    "rrg_positioning": 0.20,
    "roro_alignment": 0.10,
    "sector_breadth": 0.20,
}

ENGINE_B_WEIGHTS: dict[str, float] = {
    "pli_policy": 0.20,
    "union_budget": 0.20,
    "global_macro": 0.20,
    "indian_macro": 0.20,
    "industry_fundamentals": 0.20,
}

COMBINED_ENGINE_WEIGHTS: dict[str, float] = {
    "current_leadership": 0.50,
    "future_potential": 0.50,
}

ALTERNATIVE_WEIGHT_SCHEMES: dict[str, dict[str, float]] = {
    "balanced_50_50": {"current_leadership": 0.50, "future_potential": 0.50},
    "leadership_tilt_65_35": {"current_leadership": 0.65, "future_potential": 0.35},
    "forward_tilt_35_65": {"current_leadership": 0.35, "future_potential": 0.65},
}

# Sub-Industry Commodity & Macro Transmission Mappings
COMMODITY_SENSITIVITY_MAP: dict[str, dict[str, object]] = {
    "BRENT_CRUDE": {
        "positive_sub_industries": ["Upstream Oil & Gas Exploration"],
        "negative_sub_industries": ["Aviation / Airlines", "Paints & Coatings", "Tyres", "Specialty Chemicals (Select)"],
        "notes": "Crude spikes support upstream producers while raising input/fuel costs for downstream consumers.",
    },
    "COPPER": {
        "positive_sub_industries": ["Copper Smelters / Producers"],
        "negative_sub_industries": ["Cables & Wires", "Switchgear & Transformers", "Consumer Electricals"],
        "notes": "Rising copper helps primary metal producers but compresses unhedged electrical/cable margins.",
    },
    "ALUMINIUM": {
        "positive_sub_industries": ["Primary Aluminium Producers"],
        "negative_sub_industries": ["Power Transmission Hardware", "Auto Components (Light-Weighting)", "Packaging"],
        "notes": "Assess pass-through clauses and power/smelting cost structure before assigning sector impact.",
    },
    "NATURAL_GAS": {
        "positive_sub_industries": ["Upstream Gas Producers"],
        "negative_sub_industries": ["City Gas Distribution (CGD)", "Fertilizers", "Petrochemicals"],
        "notes": "Higher domestic/imported gas costs pressure CGD/industrial margins unless passed through.",
    },
    "GOLD": {
        "positive_sub_industries": ["Gold Financiers / NBFCs (Collateral Value)", "Jewellery Retail (Inventory Value)"],
        "negative_sub_industries": ["Jewellery Retail (Demand Elasticity on Spikes)"],
        "notes": "Gold price rises lift collateral/inventory value but sharp spikes can dampen near-term retail volume.",
    },
}

MACRO_TRANSMISSION_MAP: dict[str, dict[str, object]] = {
    "RBI_REPO_RATE": {
        "rate_cut_beneficiaries": ["Housing Finance / Banks (Credit Volume)", "Auto (Financing Cost)", "Realty"],
        "rate_cut_pressures": ["Bank Net Interest Margins (NIMs on Floating Loans)"],
        "rate_hike_pressures": ["Leveraged Capex / Rate-Sensitive Cyclicals"],
    },
    "USD_INR": {
        "inr_depreciation_beneficiaries": ["IT Services Exporters", "Pharma / API Exporters"],
        "inr_depreciation_pressures": ["Net Importers (Oil, Electronics Hardware, Unhedged Foreign Debt)"],
    },
    "INFLATION_CPI_WPI": {
        "sticky_inflation_risk": ["Real Purchasing Power / FMCG Volumes", "Delayed Monetary Easing"],
    },
    "FISCAL_CAPEX_AND_PLI": {
        "capex_execution_beneficiaries": ["Capital Goods / Power T&D", "Railways & Defence", "Infrastructure & Cement"],
    },
    "FII_DII_FLOWS": {
        "scope_note": "Market-wide institutional flow data is tracked as macro context; sector-specific institutional flows are flagged when unavailable.",
    },
}

# Broad Market Benchmarks + 38 NSE Sector / Thematic Indices
ALL_SECTOR_SLUGS: dict[str, str] = {
    "NIFTY 500": "nifty-500",
    "NIFTY 50": "nifty-50",
    "NIFTY BANK": "nifty-bank",
    "NIFTY AUTO": "nifty-auto",
    "NIFTY IT": "nifty-it",
    "NIFTY PHARMA": "nifty-pharma",
    "NIFTY FMCG": "nifty-fmcg",
    "NIFTY METAL": "nifty-metal",
    "NIFTY REALTY": "nifty-realty",
    "NIFTY ENERGY": "nifty-energy",
    "NIFTY INFRASTRUCTURE": "nifty-infra",
    "NIFTY PSE": "nifty-pse",
    "NIFTY PSU BANK": "nifty-psu-bank",
    "NIFTY PRIVATE BANK": "nifty-private-bank",
    "NIFTY FINANCIAL SERVICES": "nifty-fin-service",
    "NIFTY MEDIA": "nifty-media",
    "NIFTY HEALTHCARE INDEX": "nifty-healthcare",
    "NIFTY CONSUMER DURABLES": "nifty-consumer-durables",
    "NIFTY OIL & GAS": "nifty-oil-and-gas",
    "NIFTY INDIA DEFENCE": "nifty-india-defence",
    "NIFTY INDIA TOURISM": "nifty-india-tourism",
    "NIFTY CAPITAL MARKETS": "nifty-capital-markets",
    "NIFTY CHEMICALS": "nifty-chemicals",
    "NIFTY INDIA MANUFACTURING": "nifty-india-manufacturing",
    "NIFTY INDIA INFRASTRUCTURE & LOGISTICS": "nifty-infra-logistics",
    "NIFTY SERVICES SECTOR": "nifty-services-sector",
    "NIFTY COMMODITIES": "nifty-commodities",
    "NIFTY INDIA CONSUMPTION": "nifty-india-consumption",
    "NIFTY CPSE": "nifty-cpse",
    "NIFTY MNC": "nifty-mnc",
    "NIFTY MIDSMALL FINANCIAL SERVICES": "nifty-midsmall-fin-service",
    "NIFTY MIDSMALL HEALTHCARE": "nifty-midsmall-healthcare",
    "NIFTY MIDSMALL IT & TELECOM": "nifty-midsmall-it-telecom",
    "NIFTY FINANCIAL SERVICES EX-BANK": "nifty-finserv-ex-bank",
    "NIFTY TRANSPORTATION & LOGISTICS": "nifty-transportation-logistics",
    "NIFTY HOUSING": "nifty-housing",
    "NIFTY MOBILITY": "nifty-mobility",
    "NIFTY INDIA NEW AGE CONSUMPTION": "nifty-new-age-consumption",
    "NIFTY INDIA DIGITAL": "nifty-india-digital",
    "NIFTY INDIA INTERNET": "nifty-india-internet",
}

SECTOR_ONLY_KEYS: list[str] = [k for k in ALL_SECTOR_SLUGS.keys() if k not in ("NIFTY 500", "NIFTY 50")]

# NSE Archive CSV constituent fallback slugs (nsearchives.nseindia.com/content/indices/ind_...list.csv)
NSE_ARCHIVE_CSV_SLUGS: dict[str, str] = {
    "NIFTY 500": "ind_nifty500list",
    "NIFTY 50": "ind_nifty50list",
    "NIFTY BANK": "ind_niftybanklist",
    "NIFTY AUTO": "ind_niftyautolist",
    "NIFTY IT": "ind_niftyitlist",
    "NIFTY PHARMA": "ind_niftypharmalist",
    "NIFTY FMCG": "ind_niftyfmcglist",
    "NIFTY METAL": "ind_niftymetallist",
    "NIFTY REALTY": "ind_niftyrealtylist",
    "NIFTY ENERGY": "ind_niftyenergylist",
    "NIFTY INFRASTRUCTURE": "ind_niftyinfralist",
    "NIFTY PSE": "ind_niftypselist",
    "NIFTY PSU BANK": "ind_niftypsubanklist",
    "NIFTY PRIVATE BANK": "ind_niftyprivbanklist",
    "NIFTY FINANCIAL SERVICES": "ind_niftyfinservicelist",
    "NIFTY MEDIA": "ind_niftymedialist",
    "NIFTY HEALTHCARE INDEX": "ind_niftyhealthcarelist",
    "NIFTY CONSUMER DURABLES": "ind_niftyconsumerdurableslist",
    "NIFTY OIL & GAS": "ind_niftyoilandgaslist",
    "NIFTY INDIA DEFENCE": "ind_niftyindiadefencelist",
    "NIFTY CAPITAL MARKETS": "ind_niftycapitalmarketslist",
    "NIFTY CHEMICALS": "ind_niftychemicalslist",
    "NIFTY INDIA MANUFACTURING": "ind_niftyindiamanufacturinglist",
    "NIFTY SERVICES SECTOR": "ind_niftyservicessectorlist",
    "NIFTY COMMODITIES": "ind_niftycommoditieslist",
    "NIFTY INDIA CONSUMPTION": "ind_niftyconsumptionlist",
    "NIFTY CPSE": "ind_niftycpselist",
    "NIFTY MNC": "ind_niftymnclist",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def classify_freshness(
    iso_or_date_str: str | None,
    max_age_days: int,
    *,
    is_live: bool = False,
    is_estimated: bool = False,
) -> tuple[str, int | None]:
    """Classifies source freshness explicitly without conflating EOD/cached data with live feeds."""
    if is_estimated:
        return "ESTIMATED", None
    if not iso_or_date_str:
        return "MISSING", None
    try:
        cleaned = str(iso_or_date_str).strip()[:19].replace("Z", "")
        if len(cleaned) == 10:
            dt = datetime.strptime(cleaned, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        else:
            dt = datetime.fromisoformat(cleaned)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        age_days = max(0, (datetime.now(timezone.utc) - dt).days)
        if is_live and age_days == 0:
            return "LIVE", age_days
        if age_days <= max_age_days:
            return "LATEST_OFFICIAL_EOD", age_days
        return "STALE", age_days
    except Exception:
        return "CACHED", None


def build_freshness_record(
    source_name: str,
    last_date: str | None,
    stale_after_days: int = 5,
    notes: str = "",
    *,
    is_live: bool = False,
    is_estimated: bool = False,
) -> dict[str, object]:
    status, age = classify_freshness(
        last_date,
        stale_after_days,
        is_live=is_live,
        is_estimated=is_estimated,
    )
    return {
        "source": source_name,
        "last_data_date": last_date,
        "age_days": age,
        "stale_after_days": stale_after_days,
        "freshness_status": status,
        "notes": notes,
    }
