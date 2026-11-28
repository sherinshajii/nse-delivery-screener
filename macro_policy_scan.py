import io
import os
import re
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from urllib.parse import quote_plus
import requests
import pandas as pd
import yfinance as yf

OUTPUT_DIR = "docs"
CACHE_DIR = "data_cache"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

MACRO_JSON_PATH = os.path.join(OUTPUT_DIR, "macro_policy.json")
MACRO_STATE_PATH = os.path.join(CACHE_DIR, "macro_policy_state.json")
FRED_API_KEY = os.environ.get("FRED_API_KEY", "").strip()

DEFAULT_BASE_INTEL = {
    "india_macro": {
        "rbi_stance": "Calibrated tightening / MPC rate & inflation watch",
        "cpi_note": "Tracking CPI / WPI / RBI WSS rates & liquidity dynamically",
        "gdp_note": "Domestic growth & credit cycle tracked via RBI / macro feeds",
        "rate_pressure": "HIGH",
    },
    "global_macro": {
        "fed_stance": "Tracking US Fed Funds, Treasury curve (DGS10/DGS2), DXY & Brent via FRED & yfinance",
        "rate_pressure": "ELEVATED",
        "tariff_note": "US tariff & trade friction impacting export-heavy manufacturing/IT",
    },
    "budget_and_pli": {
        "budget_capex": "Union Budget FY27 ₹12.2L Cr public capex; defence, rail, freight & BESS/electronics push",
        "pli_status": "PLI-Auto, electronics, pharma & specialty steel active; export/tariff watch ongoing",
    },
    "sector_rules": {
        "NIFTY AUTO": {
            "policy_tag": "PLI-Auto & EV/BESS + RBI Rate Watch",
            "bias": "TAILWIND",
            "horizon": "Medium-Term Policy Support / Rate-Watch",
            "reason": "Active PLI disbursements & BESS/EV push support domestic leaders; watch rate-sensitive auto credit.",
        },
        "NIFTY INDIA DEFENCE": {
            "policy_tag": "Budget ₹12.2L Cr Capex & Indigenization",
            "bias": "TAILWIND",
            "horizon": "Multi-Year Capex Cycle",
            "reason": "Sovereign defence & infrastructure capex insulates order books from private rate hikes.",
        },
        "NIFTY INFRA": {
            "policy_tag": "Budget ₹12.2L Cr Public Capex",
            "bias": "TAILWIND",
            "horizon": "Multi-Year Capex Cycle",
            "reason": "Public roads, rail, freight corridors & grid capex underpin execution.",
        },
        "NIFTY CPSE": {
            "policy_tag": "Public Capex & PSU Order Book",
            "bias": "TAILWIND",
            "horizon": "Medium-to-Long Term",
            "reason": "Government capex & power/energy investment support PSU earnings visibility.",
        },
        "NIFTY PHARMA": {
            "policy_tag": "PLI-Pharma & Rate-Insulated Defensive",
            "bias": "DEFENSIVE",
            "horizon": "Defensive / All-Weather",
            "reason": "Low sensitivity to RBI/Fed rate hikes; supported by API/CDMO/bulk drug PLI.",
        },
        "NIFTY FMCG": {
            "policy_tag": "Defensive Consumption vs Input Inflation",
            "bias": "DEFENSIVE",
            "horizon": "Defensive / Margin-Watch",
            "reason": "Defensive demand profile, though food/crude inflation affects gross margins.",
        },
        "NIFTY PSU BANK": {
            "policy_tag": "Domestic Credit & Capex Lending",
            "bias": "TAILWIND",
            "horizon": "Cycle-Dependent",
            "reason": "Benefits from strong domestic credit demand and floating-rate loan yields.",
        },
        "NIFTY REALTY": {
            "policy_tag": "RBI Repo Hike / EMI Sensitivity",
            "bias": "HEADWIND",
            "horizon": "Rate-Sensitive Caution",
            "reason": "Higher/rising interest rates increase home loan EMIs and developer financing costs.",
        },
        "NIFTY IT": {
            "policy_tag": "US Fed Rates & Global Tech Spend",
            "bias": "HEADWIND",
            "horizon": "Global Macro Dependent",
            "reason": "Elevated US rates & cautious US enterprise/BFSI IT budgets weigh on near-term growth.",
        },
    },
}


def fetch_fred_series(series_id, api_key=""):
    """
    Fetches latest & prior observations for a FRED series.
    Uses official FRED JSON API when FRED_API_KEY is set, and falls back
    to public fredgraph.csv when no key is provided.
    """
    try:
        if api_key:
            url = "https://api.stlouisfed.org/fred/series/observations"
            params = {
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "sort_order": "desc",
                "limit": 35,
            }
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            obs = resp.json().get("observations", [])
            valid = []
            for o in obs:
                try:
                    val = float(o.get("value"))
                    valid.append((o.get("date"), val))
                except (TypeError, ValueError):
                    continue
            if not valid:
                return None
            valid.sort(key=lambda x: x[0])
            last_date, last_val = valid[-1]
            prev_val = valid[-20][1] if len(valid) >= 20 else valid[0][1]
            chg_pct = ((last_val - prev_val) / abs(prev_val) * 100.0) if prev_val != 0 else 0.0
            return {
                "series_id": series_id,
                "date": last_date,
                "last": round(last_val, 2),
                "chg_approx_1m_pct": round(chg_pct, 2),
                "source": "FRED API",
            }
        else:
            csv_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
            resp = requests.get(csv_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            date_col = "observation_date" if "observation_date" in df.columns else df.columns[0]
            val_col = series_id if series_id in df.columns else df.columns[1]
            df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
            df = df.dropna(subset=[val_col]).sort_values(date_col)
            if df.empty:
                return None
            last_val = float(df[val_col].iloc[-1])
            last_date = str(df[date_col].iloc[-1])
            prev_val = float(df[val_col].iloc[-20]) if len(df) >= 20 else float(df[val_col].iloc[0])
            chg_pct = ((last_val - prev_val) / abs(prev_val) * 100.0) if prev_val != 0 else 0.0
            return {
                "series_id": series_id,
                "date": last_date,
                "last": round(last_val, 2),
                "chg_approx_1m_pct": round(chg_pct, 2),
                "source": "FRED CSV",
            }
    except Exception:
        return None


def fetch_fred_macro():
    fred_ids = {
        "us_10y_fred": "DGS10",
        "us_2y_fred": "DGS2",
        "fed_funds": "FEDFUNDS",
        "us_cpi": "CPIAUCSL",
        "us_m2": "M2SL",
    }
    out = {}
    for key, sid in fred_ids.items():
        data = fetch_fred_series(sid, api_key=FRED_API_KEY)
        if data:
            out[key] = data
    return out


def fetch_rbi_wss_data():
    """
    Fetches RBI Weekly Statistical Supplement (WSS) index/page to extract
    latest WSS link and key rates/indicators when reachable.
    """
    rbi_info = {
        "source": "RBI Weekly Statistical Supplement (WSS)",
        "wss_index_url": "https://m.rbi.org.in/scripts/BS_viewWss.aspx",
        "latest_wss_url": None,
        "rates_extracted": {},
        "headlines": [],
    }
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        resp = requests.get("https://m.rbi.org.in/scripts/BS_viewWss.aspx", timeout=15, headers=headers)
        resp.raise_for_status()
        html = resp.text
        # Find latest WSSView link
        m = re.search(r"(WSSView\.aspx\?Id=\d+)", html, re.IGNORECASE)
        if m:
            wss_url = f"https://m.rbi.org.in/Scripts/{m.group(1)}"
            rbi_info["latest_wss_url"] = wss_url
            v_resp = requests.get(wss_url, timeout=15, headers=headers)
            if v_resp.status_code == 200:
                clean_txt = re.sub(r"<[^>]+>", " ", v_resp.text)
                clean_txt = re.sub(r"\s+", " ", clean_txt)
                for rate_label in [
                    "Policy Repo Rate",
                    "Standing Deposit Facility",
                    "Marginal Standing Facility",
                    "Cash Reserve Ratio",
                    "Statutory Liquidity Ratio",
                    "10-Year G-Sec Par Yield",
                    "INR-US$ Spot Rate",
                ]:
                    idx = clean_txt.lower().find(rate_label.lower())
                    if idx != -1:
                        snippet = clean_txt[idx : idx + 120].strip()
                        rbi_info["rates_extracted"][rate_label] = snippet
    except Exception:
        pass

    # Also fetch official RBI RSS / press updates via Google News RSS scoped to rbi.org.in
    try:
        rbi_rss = "https://news.google.com/rss/search?q=site:rbi.org.in+(repo+rate+OR+MPC+OR+statistical+supplement+OR+inflation)&hl=en-IN&gl=IN&ceid=IN:en"
        r = requests.get(rbi_rss, timeout=12, headers=headers)
        if r.status_code == 200:
            root = ET.fromstring(r.text)
            for item in root.findall(".//item")[:5]:
                title = (item.findtext("title") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()
                if title:
                    rbi_info["headlines"].append({"title": title, "published": pub_date})
    except Exception:
        pass

    return rbi_info


def fetch_live_market_macro():
    tickers = {
        "us_10y": "^TNX",
        "dxy": "DX-Y.NYB",
        "usdinr": "USDINR=X",
        "brent": "BZ=F",
    }
    snap = {}
    for key, sym in tickers.items():
        try:
            hist = yf.Ticker(sym).history(period="2mo", interval="1d")
            if hist is not None and not hist.empty and "Close" in hist:
                s = hist["Close"].dropna()
                last_val = float(s.iloc[-1])
                chg_1d = ((last_val / float(s.iloc[-2])) - 1.0) * 100.0 if len(s) >= 2 else 0.0
                chg_1m = ((last_val / float(s.iloc[-21])) - 1.0) * 100.0 if len(s) >= 21 else 0.0
                snap[key] = {
                    "ticker": sym,
                    "last": round(last_val, 2),
                    "chg_1d_pct": round(chg_1d, 2),
                    "chg_1m_pct": round(chg_1m, 2),
                }
        except Exception:
            continue
    return snap


def fetch_rss_headlines(query, max_items=6):
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    items = []
    try:
        resp = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        for item in root.findall(".//item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            source = (item.findtext("source") or "").strip()
            if title:
                items.append({
                    "title": title,
                    "source": source,
                    "published": pub_date,
                })
    except Exception:
        pass
    return items


def classify_headlines_to_sectors(headlines):
    alerts = []
    for h in headlines:
        t = h["title"].lower()
        affected = []
        stance = "NEUTRAL"

        if any(k in t for k in ["pli", "production linked", "semiconductor", "battery", "bess", "auto pli"]):
            affected.extend(["NIFTY AUTO", "NIFTY INFRA"])
            stance = "POLICY_WATCH"
        if any(k in t for k in ["budget", "capex", "capital expenditure", "defence", "defense", "rail", "corridor"]):
            affected.extend(["NIFTY INFRA", "NIFTY INDIA DEFENCE", "NIFTY CPSE"])
            stance = "CAPEX_WATCH"
        if any(k in t for k in ["rbi", "repo rate", "mpc", "inflation", "cpi", "wpi"]):
            affected.extend(["NIFTY REALTY", "NIFTY PSU BANK", "NIFTY FMCG"])
            stance = "RATE_INFLATION_WATCH"
        if any(k in t for k in ["fed", "us rate", "tariff", "ustr", "dollar", "dxy", "brent", "crude"]):
            affected.extend(["NIFTY IT", "NIFTY PHARMA", "NIFTY AUTO"])
            stance = "GLOBAL_MACRO_WATCH"

        if affected:
            alerts.append({
                "title": h["title"],
                "source": h["source"],
                "published": h["published"],
                "stance": stance,
                "sectors": sorted(list(set(affected))),
            })
    return alerts


def run_macro_policy_scan():
    market_macro = fetch_live_market_macro()
    fred_macro = fetch_fred_macro()
    rbi_data = fetch_rbi_wss_data()

    queries = [
        "India PLI scheme manufacturing budget November 2026",
        "RBI repo rate inflation MPC India November 2026",
        "US Fed interest rate tariff DXY crude oil November 2026",
    ]
    all_headlines = []
    for h in rbi_data.get("headlines", []):
        all_headlines.append({
            "title": h["title"],
            "source": "RBI",
            "published": h.get("published", ""),
        })
    for q in queries:
        all_headlines.extend(fetch_rss_headlines(q, max_items=5))

    seen = set()
    unique_headlines = []
    for h in all_headlines:
        norm = re.sub(r"\s+", " ", h["title"].lower()).strip()
        if norm not in seen:
            seen.add(norm)
            unique_headlines.append(h)

    sector_alerts = classify_headlines_to_sectors(unique_headlines)

    india_macro = dict(DEFAULT_BASE_INTEL["india_macro"])
    if rbi_data.get("rates_extracted", {}).get("Policy Repo Rate"):
        india_macro["rbi_wss_repo_snippet"] = rbi_data["rates_extracted"]["Policy Repo Rate"]

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "india_macro": india_macro,
        "global_macro": DEFAULT_BASE_INTEL["global_macro"],
        "budget_and_pli": DEFAULT_BASE_INTEL["budget_and_pli"],
        "live_market_macro": market_macro,
        "fred_macro": fred_macro,
        "rbi_data": rbi_data,
        "sector_rules": DEFAULT_BASE_INTEL["sector_rules"],
        "live_headlines": unique_headlines[:12],
        "sector_alerts": sector_alerts[:12],
    }

    with open(MACRO_JSON_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    with open(MACRO_STATE_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print(
        f"Updated {MACRO_JSON_PATH}: {len(market_macro)} yfinance series, "
        f"{len(fred_macro)} FRED series, RBI WSS link={bool(rbi_data.get('latest_wss_url'))}, "
        f"{len(unique_headlines)} headlines."
    )
    return payload


if __name__ == "__main__":
    run_macro_policy_scan()
