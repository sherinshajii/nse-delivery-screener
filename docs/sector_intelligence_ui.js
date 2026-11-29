(function () {
  const CLASS_COLORS = {
    "STRONG LEADERS": "#16a34a",
    "EMERGING LEADERS": "#0284c7",
    "FUTURE OPPORTUNITIES": "#7c3aed",
    "MACRO-STRONG / MARKET-WEAK": "#d97706",
    "WEAKENING LEADERS": "#ea580c",
    "RECOVERY CANDIDATES": "#0d9488",
    "LAGGING SECTORS": "#dc2626",
    "INSUFFICIENT DATA": "#64748b",
  };

  function fmtNum(v, suffix = "") {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${Number(v) > 0 && suffix === "%" ? "+" : ""}${Number(v)}${suffix}`;
  }

  function freshnessBadge(status) {
    const st = String(status || "MISSING").toUpperCase();
    const map = {
      LATEST_OFFICIAL_EOD: "background:#dcfce7;color:#166534;",
      CACHED: "background:#e0f2fe;color:#075985;",
      STALE: "background:#fef3c7;color:#92400e;",
      MISSING: "background:#fee2e2;color:#991b1b;",
      ESTIMATED: "background:#f3e8ff;color:#6b21a8;",
    };
    const style = map[st] || "background:#f1f5f9;color:#334155;";
    return `<span style="padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;${style}">${st}</span>`;
  }

  async function safeJson(url) {
    try {
      const r = await fetch(`${url}?t=${Date.now()}`);
      if (!r.ok) return null;
      return await r.json();
    } catch (_) {
      return null;
    }
  }

  function renderSection1(root, combined, engineA, macro) {
    const roro = engineA?.roro_analysis || {};
    const fii = macro?.fii_dii_flows || {};
    const rbi = macro?.rbi_policy_state || {};
    const groups = combined?.classifications_summary || {};
    const matrix = combined?.matrix_intersections || {};

    const groupCards = Object.entries(groups)
      .map(([cls, list]) => {
        const col = CLASS_COLORS[cls] || "#334155";
        return `
          <div style="border:1px solid #e2e8f0;border-left:4px solid ${col};border-radius:8px;padding:10px;background:#fff;">
            <div style="font-size:11px;font-weight:700;color:${col};">${cls} (${(list || []).length})</div>
            <div style="font-size:12px;color:#1e293b;margin-top:4px;">${(list || []).join(", ") || "None"}</div>
          </div>`;
      })
      .join("");

    root.innerHTML += `
      <div class="si-section" style="margin-bottom:24px;">
        <h3>1. Executive Summary & Combined View</h3>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin-bottom:12px;">
          <div style="border:1px solid #e2e8f0;border-radius:8px;padding:12px;background:#f8fafc;">
            <div style="font-size:11px;color:#64748b;">RORO REGIME</div>
            <div style="font-size:18px;font-weight:700;margin-top:2px;">${roro.regime || "—"}</div>
            <div style="font-size:12px;color:#475569;margin-top:4px;">${(roro.supporting_evidence || []).slice(0, 2).join(" ")}</div>
          </div>
          <div style="border:1px solid #e2e8f0;border-radius:8px;padding:12px;background:#f8fafc;">
            <div style="font-size:11px;color:#64748b;">FII / DII (MARKET-WIDE CONTEXT)</div>
            <div style="font-size:14px;font-weight:700;margin-top:2px;">FII: ${fmtNum(fii.fii_net_cr, " Cr")} | DII: ${fmtNum(fii.dii_net_cr, " Cr")}</div>
            <div style="font-size:11px;color:#64748b;margin-top:4px;">Date: ${fii.as_of_date || "—"} | Sector-level flows: Not available</div>
          </div>
          <div style="border:1px solid #e2e8f0;border-radius:8px;padding:12px;background:#f8fafc;">
            <div style="font-size:11px;color:#64748b;">INDIA / RBI MACRO SNAPSHOT</div>
            <div style="font-size:14px;font-weight:700;margin-top:2px;">10Y G-Sec: ${fmtNum(rbi.india_10y_yield_pct, "%")}</div>
            <div style="font-size:11px;color:#64748b;margin-top:4px;">As of ${rbi.as_of_date || "—"} | ${rbi.policy_stance || ""}</div>
          </div>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px;margin-bottom:12px;">${groupCards}</div>
        <div style="font-size:12px;color:#334155;background:#f1f5f9;padding:10px;border-radius:8px;">
          <strong>Key Intersections:</strong>
          Strong Current + Strong Future: <b>${(matrix.strong_current_strong_future || []).join(", ") || "—"}</b> |
          Weak Current + Strong Future: <b>${(matrix.weak_current_strong_future || []).join(", ") || "—"}</b> |
          Strong Current + Weak Future: <b>${(matrix.strong_current_weak_future || []).join(", ") || "—"}</b>
        </div>
      </div>`;
  }

  function renderSection2(root, engineA) {
    const sectors = engineA?.sectors || [];
    const rows = sectors
      .slice(0, 20)
      .map((s) => {
        const ret = s.returns_pct || {};
        const rs = s.relative_strength || {};
        const rrg = s.rrg?.active || {};
        const br = s.breadth || {};
        const breadthCell =
          br.status === "OK"
            ? `Score ${fmtNum(br.breadth_score)} (${fmtNum(br.pct_above_50_ema, "%")} >50EMA)`
            : `<span style="color:#b45309;font-weight:600;">INSUFFICIENT DATA</span>`;

        return `
          <tr>
            <td><b>${s.sector}</b></td>
            <td>${fmtNum(s.leadership_score)} (#${s.leadership_rank || "—"})</td>
            <td>${fmtNum(ret["1W"], "%")}</td>
            <td>${fmtNum(ret["1M"], "%")}</td>
            <td>${fmtNum(ret["3M"], "%")}</td>
            <td>${fmtNum(ret["6M"], "%")}</td>
            <td>${fmtNum(ret["12M"], "%")}</td>
            <td>${fmtNum(rs.excess_1m_pct, "%")} / ${fmtNum(rs.excess_3m_pct, "%")}</td>
            <td>${rrg.quadrant || "—"} (${fmtNum(rrg.rs_ratio)} / ${fmtNum(rrg.rs_momentum)})</td>
            <td>${breadthCell}</td>
          </tr>`;
      })
      .join("");

    root.innerHTML += `
      <div class="si-section" style="margin-bottom:24px;">
        <h3>2. Current Sector Leadership (Engine A)</h3>
        <div style="overflow-x:auto;">
          <table class="si-table" style="width:100%;border-collapse:collapse;font-size:12px;">
            <thead>
              <tr style="background:#f8fafc;text-align:left;">
                <th>Sector</th><th>Lead Score</th><th>1W</th><th>1M</th><th>3M</th><th>6M</th><th>12M</th>
                <th>Excess vs N500 (1M/3M)</th><th>RRG (10W)</th><th>Breadth</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>`;
  }

  function renderSection3(root, engineB) {
    const sectors = engineB?.sectors || [];
    const cards = sectors
      .filter((s) => s.future_potential_score !== null)
      .slice(0, 12)
      .map((s) => {
        const h1 = s.horizon_outlooks?.["1-3M"] || {};
        const h2 = s.horizon_outlooks?.["3-6M"] || {};
        const h3 = s.horizon_outlooks?.["6-12M"] || {};
        const bens = s.listed_beneficiaries || {};
        return `
          <div style="border:1px solid #e2e8f0;border-radius:8px;padding:12px;background:#fff;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <b>#${s.future_potential_rank} ${s.sector}</b>
              <span style="font-weight:700;color:#4f46e5;">Score: ${fmtNum(s.future_potential_score)} (Cov: ${fmtNum(s.evidence_coverage_pct, "%")})</span>
            </div>
            <div style="font-size:11px;color:#475569;margin-top:6px;">
              1-3M: <b>${fmtNum(h1.horizon_score)}</b> | 3-6M: <b>${fmtNum(h2.horizon_score)}</b> | 6-12M: <b>${fmtNum(h3.horizon_score)}</b>
            </div>
            <div style="font-size:11px;color:#1e293b;margin-top:6px;"><b>Catalysts:</b> ${(h3.catalysts || []).slice(0, 2).join(" • ")}</div>
            <div style="font-size:11px;color:#991b1b;margin-top:4px;"><b>Risks:</b> ${(h3.risks || []).slice(0, 2).join(" • ")}</div>
            <div style="font-size:11px;color:#334155;margin-top:4px;">
              <b>Direct NSE:</b> ${(bens.direct || []).join(", ") || "—"} | <b>Indirect:</b> ${(bens.indirect || []).join(", ") || "—"}
            </div>
          </div>`;
      })
      .join("");

    root.innerHTML += `
      <div class="si-section" style="margin-bottom:24px;">
        <h3>3. Future Sector Potential (Engine B — Evidence-Backed)</h3>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px;">${cards}</div>
      </div>`;
  }

  function renderSection4(root, engineB) {
    const sum = engineB?.independent_methods_summary || {};
    const w = sum.wagner || {};
    const p = sum.pedicelli || {};
    const dis = sum.notable_method_disagreements || [];

    root.innerHTML += `
      <div class="si-section" style="margin-bottom:24px;">
        <h3>4. Wagner & Pedicelli Independent Methods (Adapted)</h3>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;margin-bottom:10px;">
          <div style="border:1px solid #e2e8f0;border-radius:8px;padding:12px;background:#f8fafc;">
            <b>${w.method_name || "Wagner (Adapted)"}</b>
            <div style="font-size:11px;color:#475569;margin-top:4px;">${w.independence_guarantee || ""}</div>
            <div style="font-size:12px;margin-top:6px;"><b>Top 5:</b> ${(w.top_5 || []).join(", ") || "—"}</div>
          </div>
          <div style="border:1px solid #e2e8f0;border-radius:8px;padding:12px;background:#f8fafc;">
            <b>${p.method_name || "Pedicelli (Adapted)"}</b>
            <div style="font-size:11px;color:#475569;margin-top:4px;">${p.independence_guarantee || ""}</div>
            <div style="font-size:12px;margin-top:6px;"><b>Top 5:</b> ${(p.top_5 || []).join(", ") || "—"}</div>
          </div>
        </div>
        <div style="font-size:12px;color:#334155;">
          <b>Notable Method Disagreements:</b>
          ${dis.map((d) => `${d.sector} (Engine B #${d.engine_b_rank}, Wagner #${d.wagner_adapted_rank}, Pedicelli #${d.pedicelli_adapted_rank})`).join("; ") || "None above spread threshold."}
        </div>
      </div>`;
  }

  function renderSection5(root, wf) {
    const h3m = wf?.horizons?.["3M"] || {};
    const rows = Object.entries(h3m)
      .map(([mName, metrics]) => {
        if (metrics?.status === "UNVALIDATED_HISTORICALLY") {
          return `<tr><td><b>${mName}</b></td><td colspan="6" style="color:#92400e;">UNVALIDATED_HISTORICALLY — ${metrics.reason}</td></tr>`;
        }
        return `
          <tr>
            <td><b>${mName}</b></td>
            <td>${metrics.samples_evaluated ?? "—"}</td>
            <td>${fmtNum(metrics.top5_avg_return_pct, "%")}</td>
            <td>${fmtNum(metrics.top5_avg_excess_vs_benchmark_pct, "%")}</td>
            <td>${fmtNum(metrics.top5_outperform_hit_rate_pct, "%")}</td>
            <td>${fmtNum(metrics.top5_max_drawdown_pct, "%")}</td>
            <td>${fmtNum(metrics.ranking_stability_pct, "%")}</td>
          </tr>`;
      })
      .join("");

    root.innerHTML += `
      <div class="si-section" style="margin-bottom:24px;">
        <h3>5. Historical Walk-Forward Validation (Point-in-Time 3M Horizon)</h3>
        <div style="font-size:11px;color:#475569;margin-bottom:8px;">${(wf?.bias_and_limitation_disclosures || []).join(" • ")}</div>
        <div style="overflow-x:auto;">
          <table class="si-table" style="width:100%;border-collapse:collapse;font-size:12px;">
            <thead>
              <tr style="background:#f8fafc;text-align:left;">
                <th>Model</th><th>Samples</th><th>Top-5 Ret</th><th>Excess vs Bench</th><th>Top-5 Hit Rate</th><th>Top-5 Max DD</th><th>Stability</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>`;
  }

  function renderSection6(root, health, macro) {
    const idxCov = health?.index_coverage || {};
    const conCov = health?.constituent_coverage || {};
    const freshIdx = health?.data_freshness?.nse_indices || {};
    const freshCon = health?.data_freshness?.constituents_and_prices || {};
    const evList = (macro?.evidence_records || []).slice(0, 12);

    root.innerHTML += `
      <div class="si-section">
        <h3>6. Data Quality, Freshness & Evidence Inspector</h3>
        <div style="font-size:12px;background:#fffbeb;border:1px solid #fde68a;padding:8px 10px;border-radius:8px;margin-bottom:10px;">
          ${health?.coverage_distinction_notice || ""}
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin-bottom:12px;font-size:12px;">
          <div style="border:1px solid #e2e8f0;border-radius:8px;padding:10px;">
            <div><b>Index Coverage:</b> ${idxCov.sectors_present ?? 0}/${idxCov.sectors_expected ?? 38} (${idxCov.trading_days ?? 0} days, Date: ${idxCov.last_data_date || "—"})</div>
            <div style="margin-top:6px;">Freshness: ${freshnessBadge(freshIdx.freshness_status)}</div>
          </div>
          <div style="border:1px solid #e2e8f0;border-radius:8px;padding:10px;">
            <div><b>Constituent Coverage:</b> ${conCov.sectors_with_constituents ?? 0}/${conCov.sectors_total ?? 38} (${fmtNum(conCov.constituent_list_coverage_pct, "%")}) | OHLCV: ${conCov.stock_ohlcv_symbols_available ?? 0}/${conCov.stock_ohlcv_symbols_requested ?? 0}</div>
            <div style="margin-top:6px;">Freshness: ${freshnessBadge(freshCon.freshness_status)}</div>
          </div>
        </div>
        <div style="font-size:12px;">
          <b>Official & Policy Evidence Records (${evList.length} shown):</b>
          <ul style="margin-top:6px;padding-left:18px;">
            ${evList.map((e) => `<li><b>[${e.category}]</b> ${e.evidence_summary} <i>(${e.source_name}, obs: ${e.observation_date || "—"})</i></li>`).join("")}
          </ul>
        </div>
      </div>`;
  }

  async function initSectorIntelligenceUI() {
    const mount = document.getElementById("sector-intelligence-mount");
    if (!mount) return;
    mount.innerHTML = "<div style='padding:12px;font-size:12px;color:#64748b;'>Loading Sector Intelligence (Sections 1–6)...</div>";

    const [health, engineA, macro, engineB, combined, wf] = await Promise.all([
      safeJson("sector_data_health.json"),
      safeJson("engine_a_leadership.json"),
      safeJson("macro_evidence.json"),
      safeJson("engine_b_potential.json"),
      safeJson("combined_sector_intelligence.json"),
      safeJson("sector_walkforward_validation.json"),
    ]);

    mount.innerHTML = "";
    renderSection1(mount, combined, engineA, macro);
    renderSection2(mount, engineA);
    renderSection3(mount, engineB);
    renderSection4(mount, engineB);
    renderSection5(mount, wf);
    renderSection6(mount, health, macro);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initSectorIntelligenceUI);
  } else {
    initSectorIntelligenceUI();
  }
})();
