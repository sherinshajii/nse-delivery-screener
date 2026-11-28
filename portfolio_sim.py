import os
import json
import numpy as np
import pandas as pd
from rs_ranking_scan import load_bhavcopy_history

DATA_CACHE = "data_cache"
OUTPUT_DIR = "docs"


def simulate_portfolio(
    initial_capital=100000.0,
    max_positions=10,
    stop_loss_pct=7.0,
    trailing_stop_pct=10.0,
    round_trip_cost_pct=0.25,
    screener_filter="ALL",
):
    bhav_df = load_bhavcopy_history()
    if bhav_df.empty:
        out = {
            "initial_capital": initial_capital,
            "final_value": initial_capital,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "total_trades": 0,
            "equity_curve": [],
            "trades": [],
        }
        with open(os.path.join(OUTPUT_DIR, "simulation_results.json"), "w") as f:
            json.dump(out, f, indent=2)
        return out

    piv_close = bhav_df.pivot(index="DATE", columns="SYMBOL", values="CLOSE").sort_index()
    piv_close = piv_close.ffill()
    dates = list(piv_close.index)

    # Compute 50 EMA per symbol
    piv_ema50 = piv_close.ewm(span=50, adjust=False).mean()

    # Load entry dates from signal_ledger.json
    ledger_path = os.path.join(DATA_CACHE, "signal_ledger.json")
    entries_by_date = {}
    if os.path.exists(ledger_path):
        with open(ledger_path, "r") as f:
            ledger = json.load(f)
        for rec in ledger.values():
            if screener_filter != "ALL" and rec.get("screener") != screener_filter:
                continue
            d = rec.get("first_signal_date")
            sym = rec.get("symbol")
            if d and sym and sym in piv_close.columns:
                entries_by_date.setdefault(d, []).append((sym, rec.get("screener", "Signal")))

    cash = float(initial_capital)
    positions = {}  # sym -> dict(entry_date, entry_px, peak_px, shares, cost_basis, screener)
    trades = []
    equity_curve = []
    peak_equity = float(initial_capital)
    max_dd = 0.0

    for d in dates:
        row_px = piv_close.loc[d]
        row_ema = piv_ema50.loc[d]

        # 1. Check exits on open positions
        to_close = []
        for sym, pos in positions.items():
            px = float(row_px.get(sym, np.nan))
            if np.isnan(px) or px <= 0:
                continue
            pos["peak_px"] = max(pos["peak_px"], px)
            dd_from_entry = ((px - pos["entry_px"]) / pos["entry_px"]) * 100.0
            dd_from_peak = ((px - pos["peak_px"]) / pos["peak_px"]) * 100.0
            ema50_val = float(row_ema.get(sym, np.nan))
            below_ema50 = (not np.isnan(ema50_val)) and (px < ema50_val)

            reason = None
            if dd_from_entry <= -abs(stop_loss_pct):
                reason = f"Stop-Loss (-{stop_loss_pct}%)"
            elif dd_from_peak <= -abs(trailing_stop_pct):
                reason = f"Trailing Stop (-{trailing_stop_pct}%)"
            elif below_ema50 and d > pos["entry_date"]:
                reason = "Below 50 EMA"

            if reason:
                gross_proceeds = pos["shares"] * px
                fee = gross_proceeds * (round_trip_cost_pct / 100.0)
                net_proceeds = gross_proceeds - fee
                cash += net_proceeds
                pnl_rs = net_proceeds - pos["cost_basis"]
                pnl_pct = (pnl_rs / pos["cost_basis"]) * 100.0 if pos["cost_basis"] > 0 else 0.0
                trades.append({
                    "symbol": sym,
                    "screener": pos["screener"],
                    "entry_date": pos["entry_date"],
                    "exit_date": d,
                    "entry_price": round(pos["entry_px"], 2),
                    "exit_price": round(px, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "pnl_rs": round(pnl_rs, 2),
                    "exit_reason": reason,
                })
                to_close.append(sym)

        for sym in to_close:
            del positions[sym]

        # 2. Enter new signals up to max_positions
        for sym, scr in entries_by_date.get(d, []):
            if len(positions) >= max_positions or sym in positions:
                continue
            px = float(row_px.get(sym, np.nan))
            if np.isnan(px) or px <= 0:
                continue
            alloc = cash / max(1, (max_positions - len(positions)))
            slot_budget = min(alloc, initial_capital / max_positions)
            if cash < slot_budget * 0.5:
                continue
            use_cash = min(cash, slot_budget)
            fee = use_cash * (round_trip_cost_pct / 100.0)
            net_invest = use_cash - fee
            shares = net_invest / px
            cash -= use_cash
            positions[sym] = {
                "entry_date": d,
                "entry_px": px,
                "peak_px": px,
                "shares": shares,
                "cost_basis": use_cash,
                "screener": scr,
            }

        # 3. Mark-to-market equity
        open_val = 0.0
        for sym, pos in positions.items():
            px = float(row_px.get(sym, pos["entry_px"]))
            if np.isnan(px) or px <= 0:
                px = pos["entry_px"]
            open_val += pos["shares"] * px

        equity = cash + open_val
        peak_equity = max(peak_equity, equity)
        dd_pct = ((equity - peak_equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        max_dd = min(max_dd, dd_pct)

        equity_curve.append({
            "date": d,
            "equity": round(equity, 2),
            "drawdown_pct": round(dd_pct, 2),
        })

    final_eq = equity_curve[-1]["equity"] if equity_curve else initial_capital
    tot_ret = ((final_eq - initial_capital) / initial_capital) * 100.0
    wins = sum(1 for t in trades if t["pnl_rs"] > 0)
    win_rate = (wins / len(trades) * 100.0) if trades else 0.0

    result = {
        "scan_date": dates[-1] if dates else "N/A",
        "initial_capital": initial_capital,
        "final_value": round(final_eq, 2),
        "total_return_pct": round(tot_ret, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "win_rate_pct": round(win_rate, 2),
        "total_trades": len(trades),
        "open_positions_count": len(positions),
        "equity_curve": equity_curve[-90:],
        "trades": sorted(trades, key=lambda x: x["exit_date"], reverse=True)[:50],
    }

    with open(os.path.join(OUTPUT_DIR, "simulation_results.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"Simulation complete: Return={result['total_return_pct']}%, MaxDD={result['max_drawdown_pct']}%, Trades={result['total_trades']}")
    return result


if __name__ == "__main__":
    simulate_portfolio()
