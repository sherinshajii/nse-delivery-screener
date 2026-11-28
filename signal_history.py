import os
import json
import pandas as pd

DATA_CACHE = "data_cache"
OUTPUT_DIR = "docs"
LEDGER_FILE = os.path.join(DATA_CACHE, "signal_ledger.json")
HISTORY_JSON = os.path.join(OUTPUT_DIR, "signal_history.json")
HISTORY_XLSX = os.path.join(OUTPUT_DIR, "nse_signal_history.xlsx")

os.makedirs(DATA_CACHE, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_ledger():
    if os.path.exists(LEDGER_FILE):
        try:
            with open(LEDGER_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def update_signal_ledger(scan_date, active_signals):
    """
    active_signals: iterable of dicts:
      {
        "symbol": "SBIN",
        "screener": "Golden Cross",
        "price": 845.50,
        "sectors": ["NIFTY PSU BANK"]
      }
    """
    ledger = load_ledger()
    seen_keys = set()

    for sig in active_signals:
        sym = str(sig.get("symbol", "")).strip().upper()
        scr = str(sig.get("screener", "")).strip()
        px = float(sig.get("price") or 0.0)
        secs = sig.get("sectors") or []
        if not sym or not scr or px <= 0:
            continue

        key = f"{sym}|{scr}"
        seen_keys.add(key)

        if key not in ledger or ledger[key].get("status") == "CLOSED":
            ledger[key] = {
                "symbol": sym,
                "screener": scr,
                "sectors": secs,
                "first_signal_date": scan_date,
                "last_seen_date": scan_date,
                "closed_date": None,
                "days_active": 1,
                "entry_price": round(px, 2),
                "current_price": round(px, 2),
                "peak_price": round(px, 2),
                "trough_price": round(px, 2),
                "return_since_signal_pct": 0.0,
                "max_runup_pct": 0.0,
                "max_drawdown_pct": 0.0,
                "status": "ACTIVE",
            }
        else:
            rec = ledger[key]
            if rec.get("last_seen_date") != scan_date:
                rec["days_active"] = int(rec.get("days_active", 1)) + 1
            rec["last_seen_date"] = scan_date
            rec["closed_date"] = None
            rec["sectors"] = secs or rec.get("sectors", [])
            rec["current_price"] = round(px, 2)
            rec["peak_price"] = round(max(float(rec.get("peak_price", px)), px), 2)
            rec["trough_price"] = round(min(float(rec.get("trough_price", px)), px), 2)

            entry = float(rec.get("entry_price") or px)
            if entry > 0:
                rec["return_since_signal_pct"] = round(((px - entry) / entry) * 100.0, 2)
                rec["max_runup_pct"] = round(((rec["peak_price"] - entry) / entry) * 100.0, 2)
                rec["max_drawdown_pct"] = round(((rec["trough_price"] - entry) / entry) * 100.0, 2)
            rec["status"] = "ACTIVE"

    for key, rec in ledger.items():
        if key not in seen_keys and rec.get("status") == "ACTIVE":
            rec["status"] = "CLOSED"
            rec["closed_date"] = scan_date

    with open(LEDGER_FILE, "w") as f:
        json.dump(ledger, f, indent=2)

    history_list = sorted(
        ledger.values(),
        key=lambda x: (0 if x.get("status") == "ACTIVE" else 1, x.get("first_signal_date", "")),
    )

    xlsx_rows = [
        {**item, "sectors": ", ".join(item.get("sectors") or [])}
        for item in history_list
    ]
    pd.DataFrame(xlsx_rows or [{"Status": "No signal history yet"}]).to_excel(
        HISTORY_XLSX, index=False
    )

    payload = {
        "scan_date": scan_date,
        "total_tracked": len(history_list),
        "active_count": sum(1 for x in history_list if x.get("status") == "ACTIVE"),
        "signals": history_list,
    }
    with open(HISTORY_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Updated signal ledger: {payload['active_count']} active / {payload['total_tracked']} total")
    return payload


def build_active_signals_from_outputs(output_dir=OUTPUT_DIR):
    active = []
    sources = [
        ("latest_results.json", "High Delivery (>4x)", "CLOSE_PRICE"),
        ("momentum_results.json", "Momentum (0-8)", "CLOSE"),
        ("multibagger_results.json", "Multibagger", "CLOSE"),
        ("golden_cross_results.json", "Golden Cross", "CLOSE"),
    ]
    for fname, label, px_key in sources:
        path = os.path.join(output_dir, fname)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r") as f:
                data = json.load(f)
            for s in data.get("stocks", []):
                px = s.get(px_key) or s.get("CLOSE") or s.get("CLOSE_PRICE")
                if s.get("SYMBOL") and px:
                    active.append({
                        "symbol": s["SYMBOL"],
                        "screener": label,
                        "price": float(px),
                        "sectors": s.get("SECTORS") or [],
                    })
        except Exception:
            continue
    return active


if __name__ == "__main__":
    rs_path = os.path.join(OUTPUT_DIR, "rs_ranking.json")
    s_date = "2026-11-28"
    if os.path.exists(rs_path):
        with open(rs_path, "r") as f:
            s_date = json.load(f).get("scan_date", s_date)
    update_signal_ledger(s_date, build_active_signals_from_outputs())
