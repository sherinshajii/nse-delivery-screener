import os
from datetime import datetime, timezone

CACHE_DIR = "index_cache"
SNAPSHOT_DIR = os.path.join(CACHE_DIR, "snapshots")
OUTPUT_DIR = "docs"

BENCHMARK_PRIMARY = "NIFTY 500"
BENCHMARK_LEGACY = "NIFTY 50"

# Engine A weights (must sum to 1.0)
ENGINE_A_WEIGHTS = {
    "multi_period_return": 0.25,
    "relative_strength_n500": 0.20,
    "rrg_positioning": 0.20,
    "sector_breadth": 0.20,
    "momentum_volume_confirm": 0.15,
}

# Engine B weights (must sum to 1.0)
ENGINE_B_WEIGHTS = {
    "pli_policy": 0.20,
    "union_budget": 0.20,
    "global_macro": 0.20,
    "indian_macro": 0.20,
    "industry_fundamentals": 0.20,
}

# Combined intelligence weights (Engine A vs Engine B)
COMBINED_ENGINE_WEIGHTS = {
    "current_leadership": 0.50,
    "future_potential": 0.50,
}

# Lookbacks in trading days / weeks
RETURN_HORIZONS_DAYS = {
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "12m": 252,
}

RRG_WINDOW_OPTIONS = [6, 8, 10, 14]
DEFAULT_RRG_WINDOW = 10
DEFAULT_RRG_TAIL_WEEKS = 5

FUTURE_HORIZONS = ["1-3M", "3-6M", "6-12M"]

FINAL_CLASSIFICATIONS = [
    "STRONG LEADERS",
    "EMERGING LEADERS",
    "FUTURE OPPORTUNITIES",
    "MACRO-STRONG / MARKET-WEAK",
    "WEAKENING LEADERS",
    "LAGGING SECTORS",
]

CORE_NSE_SECTORS = {
    "NIFTY AUTO": "niftyautolist",
    "NIFTY BANK": "niftybanklist",
    "NIFTY FINANCIAL SERVICES": "niftyfinancelist",
    "NIFTY FMCG": "niftyfmcglist",
    "NIFTY IT": "niftyitlist",
    "NIFTY MEDIA": "niftymedialist",
    "NIFTY METAL": "niftymetallist",
    "NIFTY PHARMA": "niftypharmalist",
    "NIFTY REALTY": "niftyrealtylist",
    "NIFTY HEALTHCARE INDEX": "niftyhealthcarelist",
    "NIFTY CONSUMER DURABLES": "niftyconsumerdurableslist",
    "NIFTY OIL & GAS": "niftyoilgaslist",
    "NIFTY PSU BANK": "niftypsubanklist",
    "NIFTY PRIVATE BANK": "niftyprivatebanklist",
    "NIFTY INFRASTRUCTURE": "niftyinfralist",
    "NIFTY ENERGY": "niftyenergylist",
    "NIFTY COMMODITIES": "niftycommoditieslist",
    "NIFTY CPSE": "niftycpselist",
    "NIFTY PSE": "niftypselist",
}

EXTENDED_NSE_SECTORS = {
    "NIFTY CAPITAL GOODS": "niftycapitalgoodslist",
    "NIFTY CEMENT": "niftycementlist",
    "NIFTY CHEMICALS": "niftychemicalslist",
    "NIFTY COMMERCIAL & TRANSPORT SERVICES": "niftycommercialtransportserviceslist",
    "NIFTY CONSTRUCTION": "niftyconstructionlist",
    "NIFTY CONSUMER SERVICES": "niftyconsumerserviceslist",
    "NIFTY HOSPITALS": "niftyhospitalslist",
    "NIFTY HOUSING FINANCE": "niftyhousingfinancelist",
    "NIFTY INDIA DEFENCE": "niftyindiadefencelist",
    "NIFTY INDIA DIGITAL": "niftyindiadigitallist",
    "NIFTY INDIA MANUFACTURING": "niftyindiamanufacturinglist",
    "NIFTY INDIA TOURISM": "niftyindiatourismlist",
    "NIFTY INSURANCE": "niftyinsurancelist",
    "NIFTY NBFC": "niftynbfclist",
    "NIFTY POWER": "niftypowerlist",
    "NIFTY RETAIL": "niftyretaillist",
    "NIFTY SERVICES SECTOR": "niftyservicesectorlist",
    "NIFTY TELECOMMUNICATIONS": "niftytelecommunicationslist",
    "NIFTY TRANSPORTATION & LOGISTICS": "niftytransportationlogisticslist",
}

ALL_SECTOR_SLUGS = {**CORE_NSE_SECTORS, **EXTENDED_NSE_SECTORS}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_freshness_record(
    source_name: str,
    latest_data_date: str | None,
    stale_after_days: int = 3,
    status_override: str | None = None,
    notes: str | None = None,
) -> dict:
    """Builds an explicit freshness record without silently fabricating dates or zero values."""
    if not latest_data_date:
        return {
            "source": source_name,
            "last_data_date": None,
            "recorded_at_utc": utc_now_iso(),
            "age_days": None,
            "freshness_status": status_override or "MISSING",
            "is_usable": False,
            "notes": notes or "No valid data date available",
        }

    try:
        parsed = datetime.strptime(str(latest_data_date)[:10], "%Y-%m-%d").date()
        today_utc = datetime.now(timezone.utc).date()
        age_days = max(0, (today_utc - parsed).days)
    except Exception:
        age_days = None

    if status_override:
        status = status_override
    elif age_days is None:
        status = "UNVERIFIED_DATE"
    elif age_days > stale_after_days:
        status = "STALE"
    else:
        status = "FRESH"

    return {
        "source": source_name,
        "last_data_date": str(latest_data_date)[:10],
        "recorded_at_utc": utc_now_iso(),
        "age_days": age_days,
        "freshness_status": status,
        "is_usable": status in ("FRESH", "STALE", "UNVERIFIED_DATE"),
        "notes": notes or "",
    }
