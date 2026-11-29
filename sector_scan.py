import os
import io
import json
import time
import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

CACHE_DIR = "index_cache"
OUTPUT_DIR = "docs"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

BENCHMARK = "NIFTY 50"

OFFICIAL_SECTOR_SLUGS = {
    "NIFTY AUTO": "niftyautolist",
    "NIFTY BANK": "niftybanklist",
    "NIFTY CAPITAL GOODS": "niftycapitalgoodslist",
    "NIFTY CEMENT": "niftycementlist",
    "NIFTY CHEMICALS": "niftychemicalslist",
    "NIFTY COMMERCIAL & TRANSPORT SERVICES": "niftycommercialtransportserviceslist",
    "NIFTY CONSTRUCTION": "niftyconstructionlist",
    "NIFTY CONSUMER DURABLES": "niftyconsumerdurableslist",
    "NIFTY CONSUMER SERVICES": "niftyconsumerserviceslist",
    "NIFTY FINANCIAL SERVICES": "niftyfinancelist",
    "NIFTY FMCG": "niftyfmcglist",
    "NIFTY HEALTHCARE INDEX": "niftyhealthcarelist",
    "NIFTY HOSPITALS": "niftyhospitalslist",
    "NIFTY HOUSING FINANCE": "niftyhousingfinancelist",
    "NIFTY IT": "niftyitlist",
    "NIFTY INDIA DEFENCE": "niftyindiadefencelist",
    "NIFTY INDIA DIGITAL": "niftyindiadigitallist",
    "NIFTY INDIA MANUFACTURING": "niftyindiamanufacturinglist",
    "NIFTY INDIA TOURISM": "niftyindiatourismlist",
    "NIFTY INFRASTRUCTURE": "niftyinfralist",
    "NIFTY INSURANCE": "niftyinsurancelist",
    "NIFTY MEDIA": "niftymedialist",
    "NIFTY METAL": "niftymetallist",
    "NIFTY NBFC": "niftynbfclist",
    "NIFTY OIL & GAS": "niftyoilgaslist",
    "NIFTY PHARMA": "niftypharmalist",
    "NIFTY POWER": "niftypowerlist",
    "NIFTY PRIVATE BANK": "niftyprivatebanklist",
    "NIFTY PSU BANK": "niftypsubanklist",
    "NIFTY REALTY": "niftyrealtylist",
    "NIFTY RETAIL": "niftyretaillist",
    "NIFTY SERVICES SECTOR": "niftyservicesectorlist",
    "NIFTY TELECOMMUNICATIONS": "niftytelecommunicationslist",
    "NIFTY TRANSPORTATION & LOGISTICS": "niftytransportationlogisticslist",
    "NIFTY ENERGY": "niftyenergylist",
    "NIFTY COMMODITIES": "niftycommoditieslist",
    "NIFTY PSE": "niftypselist",
    "NIFTY CPSE": "niftycpselist",
}

SECTOR_POLICY_MAP = {
    "NIFTY AUTO": {
        "macro_policy_tag": "PLI-Auto & ACC Battery Tailwind",
        "policy_bias": "TAILWIND",
        "macro_note": "PLI-Auto + EV/BESS Budget duty cuts support margins; watch RBI rate decision",
    },
    "NIFTY INDIA DEFENCE": {
        "macro_policy_tag": "Union Budget ₹12.2L Cr Capex",
        "policy_bias": "TAILWIND",
        "macro_note": "Sovereign defense capex & indigenization orders insulate from private rate hikes",
    },
    "NIFTY INFRASTRUCTURE": {
        "macro_policy_tag": "Union Budget Public Capex",
        "policy_bias": "TAILWIND",
        "macro_note": "₹12.2L Cr public infrastructure outlay supports order books despite global yields",
    },
    "NIFTY CAPITAL GOODS": {
        "macro_policy_tag": "Budget Capex & Manufacturing PLI",
        "policy_bias": "TAILWIND",
        "macro_note": "Public capex & domestic manufacturing incentives support industrial order books",
    },
    "NIFTY INDIA MANUFACTURING": {
        "macro_policy_tag": "PLI & Budget Capex Beneficiary",
        "policy_bias": "TAILWIND",
        "macro_note": "PLI schemes & domestic capex support industrial scaling despite global rate drag",
    },
    "NIFTY CPSE": {
        "macro_policy_tag": "Public Capex & PSU Order Book",
        "policy_bias": "TAILWIND",
        "macro_note": "Government capex & power/grid spending anchor earnings visibility",
    },
    "NIFTY PSE": {
        "macro_policy_tag": "Public Capex & PSU Order Book",
        "policy_bias": "TAILWIND",
        "macro_note": "State-backed capex cycle offsets domestic rate tightening",
    },
    "NIFTY PHARMA": {
        "macro_policy_tag": "PLI-Pharma & Defensive Hedge",
        "policy_bias": "DEFENSIVE",
        "macro_note": "Rate-insulated export/domestic healthcare + API/CDMO PLI support",
    },
    "NIFTY HEALTHCARE INDEX": {
        "macro_policy_tag": "Defensive & Rate-Insulated",
        "policy_bias": "DEFENSIVE",
        "macro_note": "Non-discretionary demand shields against Fed/RBI tightening",
    },
    "NIFTY HOSPITALS": {
        "macro_policy_tag": "Defensive Domestic Healthcare",
        "policy_bias": "DEFENSIVE",
        "macro_note": "Low sensitivity to rate cycles; domestic healthcare demand resilient",
    },
    "NIFTY FMCG": {
        "macro_policy_tag": "Defensive Domestic Consumption",
        "policy_bias": "DEFENSIVE",
        "macro_note": "Low debt sensitivity; watch food/crude input inflation",
    },
    "NIFTY PSU BANK": {
        "macro_policy_tag": "Domestic Credit & Capex Financer",
        "policy_bias": "TAILWIND",
        "macro_note": "Domestic growth & PSU capex lending; floating-rate books absorb repo shifts",
    },
    "NIFTY BANK": {
        "macro_policy_tag": "Domestic Credit Cycle",
        "policy_bias": "NEUTRAL",
        "macro_note": "Asset quality strong, though RBI rate & deposit cost dynamics matter",
    },
    "NIFTY PRIVATE BANK": {
        "macro_policy_tag": "Credit & Deposit Cost Watch",
        "policy_bias": "NEUTRAL",
        "macro_note": "Balanced credit growth; watch rate & deposit repricing dynamics",
    },
    "NIFTY FINANCIAL SERVICES": {
        "macro_policy_tag": "RBI Rate-Sensitive Credit",
        "policy_bias": "RATE_SENSITIVE",
        "macro_note": "NBFC & credit funding costs sensitive to RBI policy stance",
    },
    "NIFTY NBFC": {
        "macro_policy_tag": "RBI Rate-Sensitive Borrowing",
        "policy_bias": "RATE_SENSITIVE",
        "macro_note": "Borrowing spreads sensitive to RBI repo & liquidity conditions",
    },
    "NIFTY REALTY": {
        "macro_policy_tag": "RBI Rate-Sensitive Leverage",
        "policy_bias": "HEADWIND",
        "macro_note": "Higher/rising interest rates raise mortgage EMIs & developer borrowing costs",
    },
    "NIFTY IT": {
        "macro_policy_tag": "US Fed Rate-Exposed Export",
        "policy_bias": "HEADWIND",
        "macro_note": "Elevated US rates squeeze US enterprise discretionary tech spend",
    },
    "NIFTY METAL": {
        "macro_policy_tag": "PLI Specialty Steel vs Global Yields",
        "policy_bias": "NEUTRAL",
        "macro_note": "Domestic infra/PLI steel demand balanced against strong USD & global rates",
    },
    "NIFTY OIL & GAS": {
        "macro_policy_tag": "Crude & Geopolitical Volatility",
        "policy_bias": "NEUTRAL",
        "macro_note": "Crude oil swings impact upstream vs OMC marketing margins",
    },
}

RISK_OFF_KEYWORDS = [
    "FMCG", "PHARMA", "HEALTHCARE", "HOSPITALS", "CONSUMPTION", "DIVIDEND",
    "LOW VOLATILITY", "QUALITY", "G-SEC", "BHARAT BOND", "AAA", "SDL", "LIQUID", "NON-CYCLICAL"
]
RISK_ON_KEYWORDS = [
    "BANK", "AUTO", "METAL", "REALTY", "IT", "ENERGY", "INFRA", "MEDIA", "POWER",
    "COMMODITIES", "PSE", "CPSE", "FIN", "NBFC", "INSURANCE", "MIDCAP", "SMALLCAP",
    "MICROCAP", "ALPHA", "BETA", "MOMENTUM", "VALUE", "GROWTH", "CAPITAL", "CEMENT",
    "DEFENCE", "MANUFACTURING", "EV", "TOURISM", "HOUSING", "MOBILITY", "DIGITAL",
    "CHEMICALS", "CONSTRUCTION", "RETAIL", "TELECOM", "TRANSPORT", "OIL & GAS", "DURABLES"
]


def classify_macro_style(index_name):
    upper = index_name.upper()
    if any(k in upper for k in RISK_OFF_KEYWORDS):
        return "Risk-Off"
    if any(k in upper for k in RISK_ON_KEYWORDS):
        return "Risk-On"
    return "Neutral"


def classify_cycle_stage(quadrant, rs_ratio, rs_momentum, heading_ne):
    q = str(quadrant or "").upper()
    if "IMPROVING" in q and rs_momentum > 100 and heading_ne:
        return "Early Forward Inflection ↗"
    if "LEADING" in q and rs_momentum >= 100:
        return "Confirmed Trend (Accelerating)"
    if "LEADING" in q and rs_momentum < 100:
        return "Extended Past Trend (Slowing)"
    if "WEAKENING" in q:
        return "Fading Past Leader ↘"
    return "Lagging / Downtrend"


def enrich_sector_with_policy_and_cycle(row):
    name = str(row.get("index_name", "")).upper().strip()
    policy = SECTOR_POLICY_MAP.get(name, {
        "macro_policy_tag": "Broad Market / Macro Neutral",
        "policy_bias": "NEUTRAL",
        "macro_note": "Evaluate via RORO risk regime and RRG quadrant",
    })
    row["macro_policy_tag"] = policy["macro_policy_tag"]
    row["policy_bias"] = policy["policy_bias"]
    row["macro_note"] = policy["macro_note"]
    row["cycle_stage"] = classify_cycle_stage(
        row.get("quadrant"),
        float(row.get("rs_ratio", 100.0)),
        float(row.get("rs_momentum", 100.0)),
        bool(row.get("heading_ne", False)),
    )
    return row


def _normalize_index_df(df, dt):
    df.columns = [c.strip() for c in df.columns]
    cols_upper = {c.upper(): c for c in df.columns}
    c_name = cols_upper.get("INDEX NAME") or cols_upper.get("INDEX") or cols_upper.get("SYMBOL")
    c_close = cols_upper.get("CLOSING INDEX VALUE") or cols_upper.get("CLOSE") or cols_upper.get("CLOSE_PRICE")
    if not c_name or not c_close:
        return None
    out = pd.DataFrame({
        "Index Name": df[c_name].astype(str).str.strip().str.upper(),
        "DATE": dt.strftime("%Y-%m-%d"),
        "Closing Index Value": pd.to_numeric(df[c_close].astype(str).str.replace(",", "").str.strip(), errors="coerce"),
    }).dropna(subset=["Index Name", "Closing Index Value"])
    out = out[out["Closing Index Value"] > 0]
    return out if not out.empty else None


def fetch_nse_index_bhavcopy(dt):
    date_str = dt.strftime("%d%m%Y")
    cache_path = os.path.join(CACHE_DIR, f"ind_{date_str}.csv")
    if os.path.exists(cache_path):
        try:
            df = pd.read_csv(cache_path)
            norm = _normalize_index_df(df, dt)
            if norm is not None:
                return norm
        except Exception:
            pass

    url = f"https://nsearchives.nseindia.com/content/indices/ind_close_all_{date_str}.csv"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    for _ in range(2):
        try:
            time.sleep(0.12)
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200 and "Index Name" in r.text[:400]:
                df = pd.read_csv(io.StringIO(r.text))
                clean = _normalize_index_df(df, dt)
                if clean is not None:
                    clean.to_csv(cache_path, index=False)
                    return clean
            elif r.status_code == 404:
                break
        except Exception:
            time.sleep(0.4)
    return None


def build_symbol_to_sectors_map():
    map_path = os.path.join(CACHE_DIR, "symbol_sectors.json")
    if os.path.exists(map_path):
        age_days = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(map_path))).days
        if age_days < 7:
            with open(map_path, "r") as f:
                return json.load(f)

    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nseindia.com/"}
    sym_map = {}

    def fetch_slug(item):
        sec_name, slug = item
        url = f"https://nsearchives.nseindia.com/content/indices/ind_{slug}.csv"
        try:
            time.sleep(0.1)
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code == 200 and "Symbol" in r.text[:250]:
                df = pd.read_csv(io.StringIO(r.text))
                df.columns = df.columns.str.strip()
                return sec_name, df["Symbol"].dropna().str.strip().tolist()
        except Exception:
            pass
        return sec_name, []

    with ThreadPoolExecutor(max_workers=4) as ex:
        for sec_name, syms in ex.map(fetch_slug, OFFICIAL_SECTOR_SLUGS.items()):
            for s in syms:
                sym_map.setdefault(s, []).append(sec_name)

    if sym_map:
        with open(map_path, "w") as f:
            json.dump(sym_map, f)
    return sym_map


def cleanup_old_cache(keep_days=280):
    cutoff = datetime.now() - timedelta(days=keep_days)
    for fname in os.listdir(CACHE_DIR):
        if fname.startswith("ind_") and fname.endswith(".csv"):
            try:
                fdate = datetime.strptime(fname[4:12], "%d%m%Y")
                if fdate < cutoff:
                    os.remove(os.path.join(CACHE_DIR, fname))
            except Exception:
                pass


def _window_z_score(series, lookback, z_window):
    if len(series) < z_window + lookback:
        return None, None
    roc = series.pct_change(lookback)
    roll_mean = roc.rolling(z_window).mean()
    roll_std = roc.rolling(z_window).std()
    std_val = roll_std.iloc[-1]
    if pd.isna(std_val) or std_val == 0:
        return None, None
    z_series = ((roc - roll_mean) / roll_std).clip(-2.5, 2.5)
    return float(roc.iloc[-1] * 100.0), float(z_series.iloc[-1])


def compute_nse_roro(pivot_df, lookback=21):
    z_window = min(90, max(25, len(pivot_df) - 42 - 5))
    roro_pairs = [
        ("Nifty 50 vs Nifty 10 yr G-Sec (Equity/Bond)", "NIFTY 50", "NIFTY 10 YR BENCHMARK G-SEC", 1),
        ("Nifty Bank vs Nifty FMCG (Cyclical/Defensive)", "NIFTY BANK", "NIFTY FMCG", 1),
        ("Nifty Metal vs Nifty Pharma (High-Beta/Defensive)", "NIFTY METAL", "NIFTY PHARMA", 1),
        ("Nifty Smallcap 250 vs Nifty 50 (Risk Appetite)", "NIFTY SMALLCAP 250", "NIFTY 50", 1),
        ("Nifty High Beta 50 vs Low Volatility 30", "NIFTY HIGH BETA 50", "NIFTY100 LOW VOLATILITY 30", 1),
        ("Nifty IT vs India Consumption (Growth/Domestic)", "NIFTY IT", "NIFTY INDIA CONSUMPTION", 1),
        ("India VIX (Inverted Official Volatility)", "INDIA VIX", None, -1),
    ]

    factors = []
    for label, col1, col2, direction in roro_pairs:
        if col1 not in pivot_df.columns or (col2 and col2 not in pivot_df.columns):
            continue
        series = (pivot_df[col1] / pivot_df[col2]) if col2 else pivot_df[col1]
        series = series.dropna()
        if len(series) < z_window + 42:
            continue

        chg_10d, z_10d = _window_z_score(series, 10, z_window)
        chg_21d, z_21d = _window_z_score(series, 21, z_window)
        chg_42d, z_42d = _window_z_score(series, 42, z_window)
        if z_21d is None:
            continue

        z_10d_d = round(float(np.clip((z_10d if z_10d is not None else z_21d) * direction, -2.5, 2.5)), 2)
        z_21d_d = round(float(np.clip(z_21d * direction, -2.5, 2.5)), 2)
        z_42d_d = round(float(np.clip((z_42d if z_42d is not None else z_21d) * direction, -2.5, 2.5)), 2)

        vote = "Risk-On" if z_21d_d > 0.15 else ("Risk-Off" if z_21d_d < -0.15 else "Neutral")
        factors.append({
            "factor": label,
            "chg_10d_pct": round(float(chg_10d or 0.0), 2),
            "chg_21d_pct": round(float(chg_21d or 0.0), 2),
            "chg_42d_pct": round(float(chg_42d or 0.0), 2),
            "z_10d": z_10d_d,
            "z_score": z_21d_d,
            "z_42d": z_42d_d,
            "vote": vote,
        })

    roro_df = pd.DataFrame(factors)
    if roro_df.empty:
        return roro_df, 0.0, "NEUTRAL / TRANSITION (Selective Rotation)", "Neutral", {}

    mean_z = float(roro_df["z_score"].mean())
    denom = abs(mean_z) * len(roro_df)
    roro_df["contribution_pct"] = roro_df["z_score"].apply(
        lambda x: round(float((x / denom) * 100.0), 1) if denom > 1e-6 else 0.0
    )

    blended_series = (0.25 * roro_df["z_10d"] + 0.45 * roro_df["z_score"] + 0.30 * roro_df["z_42d"])
    blended_score = round(float(blended_series.mean()), 2)
    composite = round(mean_z, 2)

    risk_on_cnt = int((roro_df["vote"] == "Risk-On").sum())
    risk_off_cnt = int((roro_df["vote"] == "Risk-Off").sum())
    agreement_pct = round(float((max(risk_on_cnt, risk_off_cnt) / len(roro_df)) * 100.0), 1)
    has_conflict = bool(risk_on_cnt > 0 and risk_off_cnt > 0 and min(risk_on_cnt, risk_off_cnt) >= 2)

    z10_avg = float(roro_df["z_10d"].mean())
    z42_avg = float(roro_df["z_42d"].mean())
    delta_traj = round(z10_avg - z42_avg, 2)
    if delta_traj >= 0.25:
        trajectory = "Strengthening ↑"
    elif delta_traj <= -0.25:
        trajectory = "Weakening ↓"
    else:
        trajectory = "Steady / Range-Bound →"

    if composite >= 0.20:
        regime = "RISK-ON (Favor Cyclicals, Beta & Growth)"
        favored = "Risk-On"
    elif composite <= -0.20:
        regime = "RISK-OFF (Favor Defensives, Quality & Bonds)"
        favored = "Risk-Off"
    else:
        regime = "NEUTRAL / TRANSITION (Selective Rotation)"
        favored = "Neutral"

    hist_dates = pivot_df.index[-(min(45, max(10, len(pivot_df) - z_window - lookback))):]
    history = []
    for dt in hist_dates:
        sub = pivot_df.loc[:dt]
        pts = []
        for _, col1, col2, direction in roro_pairs:
            if col1 not in sub.columns or (col2 and col2 not in sub.columns):
                continue
            s = (sub[col1] / sub[col2]) if col2 else sub[col1]
            s = s.dropna()
            _, z_val = _window_z_score(s, lookback, z_window)
            if z_val is not None:
                pts.append(float(np.clip(z_val * direction, -2.5, 2.5)))
        if pts:
            score_pt = round(float(np.mean(pts)), 2)
            history.append({
                "date": str(dt)[:10],
                "score": score_pt,
                "regime": "RISK-ON" if score_pt >= 0.20 else ("RISK-OFF" if score_pt <= -0.20 else "NEUTRAL"),
            })

    meta = {
        "blended_score_10_21_42": blended_score,
        "trajectory": trajectory,
        "trajectory_delta": delta_traj,
        "agreement_pct": agreement_pct,
        "risk_on_count": risk_on_cnt,
        "risk_off_count": risk_off_cnt,
        "conflict_detected": has_conflict,
        "conflict_note": (
            f"Conflict: {risk_on_cnt} Risk-On vs {risk_off_cnt} Risk-Off factors — reduce sizing & require RRG confirmation"
            if has_conflict else "Cross-asset factors broadly aligned"
        ),
        "history": history,
    }
    return roro_df, composite, regime, favored, meta


def wma(series, window):
    weights = np.arange(1, window + 1)
    return series.rolling(window).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def compute_all_nse_rrg(pivot_df, tail_weeks=5):
    pivot_df.index = pd.to_datetime(pivot_df.index)
    weekly = pivot_df.resample("W-FRI").last().dropna(how="all")

    bench_col = BENCHMARK if BENCHMARK in weekly.columns else next((c for c in weekly.columns if c == "NIFTY 50"), None)
    if not bench_col:
        raise RuntimeError(f"Benchmark NIFTY 50 missing. Sample columns: {list(weekly.columns[:15])}")

    window = max(4, min(10, (len(weekly) - tail_weeks + 3) // 4))
    min_needed = 4 * window - 3 + tail_weeks
    bench = weekly[bench_col].dropna()
    sector_keys = set(OFFICIAL_SECTOR_SLUGS.keys())
    rows = []

    for idx_name in weekly.columns:
        if idx_name in [bench_col, "INDIA VIX"]:
            continue
        df = pd.DataFrame({"sec": weekly[idx_name], "bench": bench}).dropna()
        if len(df) < min_needed:
            continue

        rs = 100 * (df["sec"] / df["bench"])
        rs_wma1 = wma(rs, window)
        rs_wma2 = wma(rs_wma1, window)
        rs_ratio = 100 + ((rs_wma1 - rs_wma2) / rs_wma2) * 100

        mom_wma1 = wma(rs_ratio, window)
        mom_wma2 = wma(mom_wma1, window)
        rs_mom = 100 + ((mom_wma1 - mom_wma2) / mom_wma2) * 100

        tail = pd.DataFrame({"R": rs_ratio, "M": rs_mom}).dropna().tail(tail_weeks)
        if len(tail) < tail_weeks:
            continue

        curr_r, curr_m = float(tail["R"].iloc[-1]), float(tail["M"].iloc[-1])
        ret_1w = round(float((df["sec"].iloc[-1] / df["sec"].iloc[-2] - 1) * 100), 2) if len(df) >= 2 else 0.0
        ret_1m = round(float((df["sec"].iloc[-1] / df["sec"].iloc[-5] - 1) * 100), 2) if len(df) >= 5 else 0.0

        if curr_r >= 100 and curr_m >= 100:
            quad = "Leading"
        elif curr_r < 100 and curr_m >= 100:
            quad = "Improving"
        elif curr_r < 100 and curr_m < 100:
            quad = "Lagging"
        else:
            quad = "Weakening"

        heading_ne = bool((curr_r > tail["R"].iloc[-2]) and (curr_m > tail["M"].iloc[-2]))
        macro_style = classify_macro_style(idx_name)
        is_sector = idx_name in sector_keys

        row_dict = {
            "index_name": idx_name,
            "is_sector": is_sector,
            "macro_style": macro_style,
            "ret_1w_pct": ret_1w,
            "ret_1m_pct": ret_1m,
            "rs_ratio": round(curr_r, 2),
            "rs_momentum": round(curr_m, 2),
            "quadrant": quad,
            "heading_ne": heading_ne,
            "tail_r": [round(float(x), 2) for x in tail["R"].values],
            "tail_m": [round(float(x), 2) for x in tail["M"].values],
        }
        enrich_sector_with_policy_and_cycle(row_dict)
        rows.append(row_dict)

    if not rows:
        raise RuntimeError(f"RRG produced 0 indices (weekly rows: {len(weekly)}, window: {window}).")
    return pd.DataFrame(rows)


def generate_dual_chart(roro_df, roro_score, regime_label, rrg_df, latest_date):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19, 8.5), gridspec_kw={"width_ratios": [1, 1.45]})
    fig.patch.set_facecolor("#0f172a")

    ax1.set_facecolor("#1e293b")
    if not roro_df.empty:
        roro_s = roro_df.sort_values("z_score")
        c_roro = ["#22c55e" if z > 0.15 else ("#ef4444" if z < -0.15 else "#94a3b8") for z in roro_s["z_score"]]
        bars = ax1.barh(roro_s["factor"], roro_s["z_score"], color=c_roro, height=0.58)
        for bar in bars:
            w = bar.get_width()
            ax1.text(w + (0.07 if w >= 0 else -0.07), bar.get_y() + bar.get_height()/2,
                     f"{w:+.2f}", va="center", ha="left" if w >= 0 else "right", color="white", fontsize=8, fontweight="bold")
    ax1.axvline(0, color="#cbd5e1", lw=1)
    ax1.axvline(0.2, color="#22c55e", ls="--", alpha=0.5)
    ax1.axvline(-0.2, color="#ef4444", ls="--", alpha=0.5)
    ax1.set_xlim(-2.7, 2.7)
    ax1.set_title(f"1. Wagner & Pedicelli RORO (Official NSE)\n{regime_label} | Score: {roro_score:+.2f}",
                  color="white", fontsize=11.5, fontweight="bold", pad=12)
    ax1.tick_params(colors="white", labelsize=8.5)

    ax2.set_facecolor("#1e293b")
    plot_df = rrg_df[rrg_df["is_sector"]].copy()
    if plot_df.empty:
        plot_df = rrg_df.head(30)

    r_min, r_max = min(98.0, plot_df["rs_ratio"].min() - 0.5), max(102.0, plot_df["rs_ratio"].max() + 0.5)
    m_min, m_max = min(98.0, plot_df["rs_momentum"].min() - 0.5), max(102.0, plot_df["rs_momentum"].max() + 0.5)

    ax2.add_patch(Rectangle((100, 100), r_max - 100, m_max - 100, color="#14532d", alpha=0.35))
    ax2.add_patch(Rectangle((r_min, 100), 100 - r_min, m_max - 100, color="#1e3a8a", alpha=0.35))
    ax2.add_patch(Rectangle((r_min, m_min), 100 - r_min, 100 - m_min, color="#7f1d1d", alpha=0.35))
    ax2.add_patch(Rectangle((100, m_min), r_max - 100, 100 - m_min, color="#78350f", alpha=0.35))
    ax2.axhline(100, color="#94a3b8", ls="--", lw=1)
    ax2.axvline(100, color="#94a3b8", ls="--", lw=1)

    q_colors = {"Leading": "#4ade80", "Improving": "#60a5fa", "Weakening": "#facc15", "Lagging": "#f87171"}
    for _, row in plot_df.iterrows():
        c = q_colors[row["quadrant"]]
        aligned = "STRONG BUY" in row["verdict"] or "ALIGNED" in row["verdict"]
        ax2.plot(row["tail_r"], row["tail_m"], color=c, lw=2.0 if aligned else 0.9, alpha=1.0 if aligned else 0.35)
        ax2.scatter(row["tail_r"][-1], row["tail_m"][-1], color=c, s=65 if aligned else 30,
                    edgecolors="white" if aligned else "none", zorder=5, alpha=1.0 if aligned else 0.35)
        short_name = row["index_name"].replace("NIFTY ", "").replace(" INDEX", "")
        lbl = f"{short_name} ★" if aligned else short_name
        ax2.text(row["tail_r"][-1] + 0.05, row["tail_m"][-1] + 0.05, lbl,
                 color="white" if aligned else "#94a3b8", fontsize=8 if aligned else 7,
                 fontweight="bold" if aligned else "normal")

    ax2.text(r_max - 0.1, m_max - 0.1, "LEADING", color="#4ade80", ha="right", va="top", fontweight="bold", fontsize=9.5)
    ax2.text(r_min + 0.1, m_max - 0.1, "IMPROVING", color="#60a5fa", ha="left", va="top", fontweight="bold", fontsize=9.5)
    ax2.text(r_min + 0.1, m_min + 0.1, "LAGGING", color="#f87171", ha="left", va="bottom", fontweight="bold", fontsize=9.5)
    ax2.text(r_max - 0.1, m_min + 0.1, "WEAKENING", color="#facc15", ha="right", va="bottom", fontweight="bold", fontsize=9.5)

    ax2.set_xlim(r_min, r_max)
    ax2.set_ylim(m_min, m_max)
    ax2.set_xlabel("JdK RS-Ratio (vs Nifty 50)", color="white", fontsize=9.5)
    ax2.set_ylabel("JdK RS-Momentum", color="white", fontsize=9.5)
    ax2.set_title(f"2. Official NSE Sectors RRG ({latest_date}) | ★ = RORO + RRG Aligned",
                  color="white", fontsize=11.5, fontweight="bold", pad=12)
    ax2.tick_params(colors="white", labelsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "roro_rrg_chart.png"), dpi=160, facecolor=fig.get_facecolor())
    plt.close()


def run_sector_analysis():
    today = datetime.now()
    dates = [today - timedelta(days=i) for i in range(260) if (today - timedelta(days=i)).weekday() < 5]

    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(fetch_nse_index_bhavcopy, dates))

    dfs = [df for df in results if df is not None and not df.empty]
    print(f"Retrieved {len(dfs)} official NSE Index Bhavcopy files.")
    if len(dfs) < 35:
        raise RuntimeError(f"Insufficient NSE Index Bhavcopy files retrieved: {len(dfs)}")

    full_df = pd.concat(dfs).drop_duplicates(["Index Name", "DATE"])
    pivot_df = full_df.pivot(index="DATE", columns="Index Name", values="Closing Index Value").sort_index().ffill()
    latest_date = str(pivot_df.index.max())

    roro_df, roro_score, regime_label, favored_style, roro_meta = compute_nse_roro(pivot_df)
    rrg_df = compute_all_nse_rrg(pivot_df, tail_weeks=5)

    def verdict_fn(row):
        bull_quad = row["quadrant"] in ["Leading", "Improving"]
        macro_ok = (favored_style == "Neutral") or (row["macro_style"] == favored_style) or (row["macro_style"] == "Neutral")
        if bull_quad and macro_ok and row["heading_ne"]:
            return "STRONG BUY (Macro + RRG NE)"
        if bull_quad and macro_ok:
            return "ALIGNED (Macro + RRG)"
        if bull_quad:
            return "RRG ONLY (Counter-Macro)"
        return "AVOID / WAIT"

    rrg_df["verdict"] = rrg_df.apply(verdict_fn, axis=1)

    rank_map = {"STRONG BUY (Macro + RRG NE)": 0, "ALIGNED (Macro + RRG)": 1, "RRG ONLY (Counter-Macro)": 2, "AVOID / WAIT": 3}
    rrg_df["rank"] = rrg_df["verdict"].map(rank_map)
    rrg_df = rrg_df.sort_values(["rank", "rs_momentum"], ascending=[True, False]).drop(columns=["rank"])

    generate_dual_chart(roro_df, roro_score, regime_label, rrg_df, latest_date)
    sym_sector_map = build_symbol_to_sectors_map()

    deliv_json_path = os.path.join(OUTPUT_DIR, "latest_results.json")
    if os.path.exists(deliv_json_path) and sym_sector_map:
        with open(deliv_json_path, "r") as f:
            deliv_data = json.load(f)
        for stock in deliv_data.get("stocks", []):
            stock["SECTORS"] = sym_sector_map.get(stock["SYMBOL"], [])
        with open(deliv_json_path, "w") as f:
            json.dump(deliv_data, f, indent=2)

    with pd.ExcelWriter(os.path.join(OUTPUT_DIR, "nse_sector_roro_rrg.xlsx"), engine="openpyxl") as writer:
        roro_df.to_excel(writer, sheet_name="1_Wagner_Pedicelli_RORO", index=False)
        rrg_df.drop(columns=["tail_r", "tail_m"]).to_excel(writer, sheet_name="2_All_NSE_Indices_RRG", index=False)

    payload = {
        "scan_date": latest_date,
        "total_indices_analyzed": len(rrg_df),
        "roro_finding": {
            "composite_score": roro_score,
            "regime": regime_label,
            "favored_style": favored_style,
            "blended_score_10_21_42": roro_meta.get("blended_score_10_21_42", roro_score),
            "trajectory": roro_meta.get("trajectory", "Steady / Range-Bound →"),
            "trajectory_delta": roro_meta.get("trajectory_delta", 0.0),
            "agreement_pct": roro_meta.get("agreement_pct", 0.0),
            "risk_on_count": roro_meta.get("risk_on_count", 0),
            "risk_off_count": roro_meta.get("risk_off_count", 0),
            "conflict_detected": roro_meta.get("conflict_detected", False),
            "conflict_note": roro_meta.get("conflict_note", ""),
            "history": roro_meta.get("history", []),
            "factors": roro_df.to_dict(orient="records"),
        },
        "rrg_finding": rrg_df.drop(columns=["tail_r", "tail_m"]).to_dict(orient="records"),
    }
    with open(os.path.join(OUTPUT_DIR, "sector_results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    cleanup_old_cache()
    print(f"[{latest_date}] Official NSE Indices Analyzed: {len(rrg_df)} | RORO Score: {roro_score:+.2f}")


if __name__ == "__main__":
    run_sector_analysis()
