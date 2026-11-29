import os
import json
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus
import requests
import yfinance as yf
from datetime import datetime, timezone

OUTPUT_DIR = "docs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
}

SECTOR_KEYWORD_RULES = [
    ("NIFTY AUTO", ["auto", "ev", "electric vehicle", "battery", "pli-auto", "automaker", "two-wheeler", "fame"]),
    ("NIFTY INDIA DEFENCE", ["defence", "defense", "hal", "bel", "indigenization", "military", "missile", "shipyard"]),
    ("NIFTY INFRASTRUCTURE", ["infrastructure", "capex", "highway", "railway", "nhai", "metro", "port", "roads", "pm gati"]),
    ("NIFTY CAPITAL GOODS", ["capital goods", "industrial", "transformer", "switchgear", "engineering", "power grid", "heavy industries"]),
    ("NIFTY IT", ["it sector", "us fed", "fed rate", "tech spending", "outsourcing", "nasdaq", "software", "semiconductor", "electronics pli"]),
    ("NIFTY REALTY", ["realty", "real estate", "housing", "mortgage", "repo rate", "home loan", "pmay"]),
    ("NIFTY BANK", ["rbi", "repo rate", "bank", "credit growth", "deposit", "nbfc", "monetary policy", "mpc", "crr"]),
    ("NIFTY PHARMA", ["pharma", "drug", "usfda", "fda", "api", "healthcare", "hospital", "bulk drugs", "biotech"]),
    ("NIFTY OIL & GAS", ["brent", "crude oil", "opec", "omc", "refinery", "natural gas", "petroleum"]),
    ("NIFTY METAL", ["steel", "aluminum", "aluminium", "metal", "mining", "specialty steel", "copper"]),
    ("NIFTY FMCG", ["fmcg", "monsoon", "rural demand", "consumer goods", "food inflation", "msp"]),
]


def classify_article_sectors_and_stance(text):
    low = (text or "").lower()
    matched = [sec for sec, kws in SECTOR_KEYWORD_RULES if any(k in low for k in kws)]
    if not matched:
        matched = ["BROAD MARKET"]

    if any(w in low for w in ["pli", "capex", "budget", "rate cut", "stimulus", "cabinet approves", "boost", "tailwind", "incentive"]):
        stance = "TAILWIND"
    elif any(w in low for w in ["rate hike", "headwind", "slowdown", "tariff", "inflation surge", "tighten", "ban", "duty hike"]):
        stance = "HEADWIND"
    elif any(w in low for w in ["rbi", "repo", "fed", "yield", "monetary policy", "mpc", "cpi", "wpi"]):
        stance = "RATE_SENSITIVE"
    elif any(w in low for w in ["pharma", "fmcg", "healthcare", "defensive"]):
        stance = "DEFENSIVE"
    else:
        stance = "MACRO_NEWS"

    return matched[:3], stance


def _parse_pub_date(raw_date):
    if not raw_date:
        return ""
    try:
        dt = parsedate_to_datetime(raw_date)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(raw_date)[:16]


def fetch_rss_items(url, source_label, filter_policy_only=False):
    items = []
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_date = _parse_pub_date(item.findtext("pubDate"))
            if not title:
                continue
            sectors, stance = classify_article_sectors_and_stance(title)
            if filter_policy_only and sectors == ["BROAD MARKET"] and stance == "MACRO_NEWS":
                continue
            items.append({
                "published": pub_date,
                "source": source_label,
                "stance": stance,
                "sectors": sectors,
                "title": title,
                "url": link,
            })
    except Exception as exc:
        print(f"RSS fetch error ({source_label}): {exc}")
    return items


def fetch_policy_and_macro_news():
    pib_url = "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=3"
    gnews_queries = [
        '("RBI" OR "repo rate" OR "PLI scheme" OR "Union Budget" OR "capex") India when:7d',
        '("US Fed" OR "crude oil" OR "CPI inflation" OR "rupee") India market when:7d',
    ]

    all_items = []
    all_items.extend(fetch_rss_items(pib_url, "PIB Govt of India", filter_policy_only=True))

    for q in gnews_queries:
        g_url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
        all_items.extend(fetch_rss_items(g_url, "Google News IN", filter_policy_only=False))

    seen = set()
    deduped = []
    for it in sorted(all_items, key=lambda x: x["published"], reverse=True):
        key = it["title"].lower()[:75]
        if key in seen:
            continue
        seen.add(key)
        deduped.append(it)
    return deduped[:12]


def fetch_live_market_macro():
    tickers = {
        "us_10y": "^TNX",
        "dxy": "DX-Y.NYB",
        "usdinr": "INR=X",
        "brent": "BZ=F",
    }
    out = {}
    for key, sym in tickers.items():
        try:
            hist = yf.Ticker(sym).history(period="2mo", interval="1d")
            closes = hist["Close"].dropna()
            if len(closes) >= 2:
                last = float(closes.iloc[-1])
                prev_1m = float(closes.iloc[-22]) if len(closes) >= 22 else float(closes.iloc[0])
                chg_1m = ((last / prev_1m) - 1.0) * 100.0 if prev_1m else 0.0
                out[key] = {
                    "last": round(last, 2),
                    "chg_1m_pct": round(chg_1m, 2),
                }
        except Exception as exc:
            print(f"Ticker {sym} error: {exc}")
    return out


def fetch_fred_series(fred_key):
    if not fred_key:
        return {}
    series_map = {
        "us_10y_fred": "DGS10",
        "fed_funds": "FEDFUNDS",
        "us_cpi": "CPIAUCSL",
    }
    out = {}
    url = "https://api.stlouisfed.org/fred/series/observations"
    for label, sid in series_map.items():
        try:
            r = requests.get(
                url,
                params={"series_id": sid, "api_key": fred_key, "file_type": "json", "sort_order": "desc", "limit": 5},
                timeout=12,
            )
            r.raise_for_status()
            for obs in r.json().get("observations", []):
                if obs.get("value") not in (None, "."):
                    out[label] = {"last": round(float(obs["value"]), 2), "date": obs["date"]}
                    break
        except Exception as exc:
            print(f"FRED {sid} error: {exc}")
    return out


def fetch_mospi_cpi():
    try:
        r = requests.get(
            "https://api.mospi.gov.in/api/cpi/getCPIIndex",
            params={"limit": 5},
            headers=HEADERS,
            timeout=12,
        )
        if r.status_code == 200:
            data = r.json()
            records = data if isinstance(data, list) else data.get("data", [])
            if records:
                return records[0]
    except Exception as exc:
        print(f"MOSPI CPI note: {exc}")
    return {}


def run_macro_policy_scan():
    fred_key = os.getenv("FRED_API_KEY", "").strip()
    live_macro = fetch_live_market_macro()
    fred_macro = fetch_fred_series(fred_key)
    mospi_cpi = fetch_mospi_cpi()
    alerts = fetch_policy_and_macro_news()

    rate_pressure = "WATCH"
    if live_macro.get("us_10y", {}).get("chg_1m_pct", 0) > 4.0 or live_macro.get("brent", {}).get("chg_1m_pct", 0) > 6.0:
        rate_pressure = "TIGHTENING / INFLATION WATCH"
    elif live_macro.get("us_10y", {}).get("chg_1m_pct", 0) < -3.0:
        rate_pressure = "EASING TAILWIND"

    cpi_note = "MOSPI CPI & RBI MPC Liquidity Watch"
    if mospi_cpi:
        cpi_val = mospi_cpi.get("Inflation") or mospi_cpi.get("inflation") or mospi_cpi.get("Index")
        if cpi_val is not None:
            cpi_note = f"MOSPI CPI Latest: {cpi_val}"

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "news_provider": "PIB Official RSS + Google News India RSS",
        "live_market_macro": live_macro,
        "fred_macro": fred_macro,
        "mospi_cpi": mospi_cpi,
        "india_macro": {
            "rbi_stance": "RBI MPC Rate & Liquidity Watch",
            "rate_pressure": rate_pressure,
            "cpi_note": cpi_note,
        },
        "budget_and_pli": {
            "budget_capex": "₹12.2L Cr Public Capex & Infra Execution",
            "pli_status": "PIB/DPIIT PLI Schemes (Auto, Electronics, Pharma, Steel)",
        },
        "sector_alerts": alerts,
        "live_headlines": [
            {"published": a["published"], "title": f"[{a['source']}] {a['title']}"}
            for a in alerts
        ],
    }

    out_path = os.path.join(OUTPUT_DIR, "macro_policy.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved {out_path} | PIB + Google News alerts: {len(alerts)}")


if __name__ == "__main__":
    run_macro_policy_scan()
