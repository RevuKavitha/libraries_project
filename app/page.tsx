"use client";

import dynamic from "next/dynamic";
import { useEffect, useMemo, useState } from "react";
import { BarChart3, BrainCircuit, Sparkles } from "lucide-react";

import type { DashboardPayload } from "@/lib/types";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

type PageTab = "Overview" | "Predictions" | "Insights";

const ALL_REGIONS = ["North", "South", "East", "West", "Central"];
const ALL_CONTRACTS = ["Monthly", "Quarterly", "Annual"];

function formatPct(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatMoney(value: number) {
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }).format(value);
}

function toCsv(rows: Array<Record<string, string | number>>) {
  if (!rows.length) return "";
  const headers = Object.keys(rows[0]);
  const lines = [headers.join(",")];
  for (const row of rows) {
    lines.push(headers.map((h) => JSON.stringify(row[h] ?? "")).join(","));
  }
  return lines.join("\n");
}

export default function HomePage() {
  const [tab, setTab] = useState<PageTab>("Overview");
  const [regions, setRegions] = useState<string[]>(ALL_REGIONS);
  const [contractTypes, setContractTypes] = useState<string[]>(ALL_CONTRACTS);
  const [tenureMin, setTenureMin] = useState(1);
  const [tenureMax, setTenureMax] = useState(72);
  const [sampleSize, setSampleSize] = useState(2200);

  const [data, setData] = useState<DashboardPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const controller = new AbortController();

    const fetchData = async () => {
      setLoading(true);
      setError(null);
      try {
        const params = new URLSearchParams();
        regions.forEach((v) => params.append("regions", v));
        contractTypes.forEach((v) => params.append("contractTypes", v));
        params.set("minTenure", String(tenureMin));
        params.set("maxTenure", String(tenureMax));
        params.set("sampleSize", String(sampleSize));

        const response = await fetch(`/api/intelligence?${params.toString()}`, {
          signal: controller.signal
        });

        if (!response.ok) {
          throw new Error(`Request failed with status ${response.status}`);
        }

        const payload = (await response.json()) as DashboardPayload;
        if (alive) {
          setData(payload);
        }
      } catch (err) {
        if (alive) {
          setError(err instanceof Error ? err.message : "Unknown error");
        }
      } finally {
        if (alive) {
          setLoading(false);
        }
      }
    };

    fetchData();
    return () => {
      alive = false;
      controller.abort();
    };
  }, [regions, contractTypes, tenureMin, tenureMax, sampleSize]);

  const predictionCsv = useMemo(() => {
    if (!data) return "";
    return toCsv(data.predictions.rows);
  }, [data]);

  const downloadPredictionReport = () => {
    const blob = new Blob([predictionCsv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "prediction_report.csv";
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <main className="page">
      <aside className="sidebar">
        <h1>Revenue AI</h1>

        <div className="nav">
          {(["Overview", "Predictions", "Insights"] as PageTab[]).map((item) => (
            <button key={item} className={tab === item ? "active" : ""} onClick={() => setTab(item)}>
              {item}
            </button>
          ))}
        </div>

        <div className="filter">
          <label>
            Region
            <select
              multiple
              value={regions}
              onChange={(e) => setRegions(Array.from(e.target.selectedOptions).map((o) => o.value))}
            >
              {ALL_REGIONS.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </label>

          <label>
            Contract
            <select
              multiple
              value={contractTypes}
              onChange={(e) => setContractTypes(Array.from(e.target.selectedOptions).map((o) => o.value))}
            >
              {ALL_CONTRACTS.map((ct) => (
                <option key={ct} value={ct}>
                  {ct}
                </option>
              ))}
            </select>
          </label>

          <label>
            Min Tenure
            <input
              type="range"
              min={1}
              max={72}
              value={tenureMin}
              onChange={(e) => setTenureMin(Number(e.target.value))}
            />
            <span>{tenureMin}</span>
          </label>

          <label>
            Max Tenure
            <input
              type="range"
              min={1}
              max={72}
              value={tenureMax}
              onChange={(e) => setTenureMax(Number(e.target.value))}
            />
            <span>{tenureMax}</span>
          </label>

          <label>
            Samples
            <input
              type="range"
              min={500}
              max={5000}
              step={100}
              value={sampleSize}
              onChange={(e) => setSampleSize(Number(e.target.value))}
            />
            <span>{sampleSize}</span>
          </label>
        </div>
      </aside>

      <section className="content">
        <div className="hero">
          <div>
            <h2>Revenue Intelligence</h2>
          </div>
          <button className="download-btn" onClick={downloadPredictionReport} disabled={!data}>
            Export CSV
          </button>
        </div>

        {loading && <div className="card">Loading...</div>}
        {error && <div className="card">Error: {error}</div>}

        {!loading && data && (
          <>
            <div className="kpis">
              <div className="card">
                <h4>Revenue</h4>
                <div className="value">${formatMoney(data.metrics.totalRevenue)}</div>
              </div>
              <div className="card">
                <h4>Churn</h4>
                <div className="value">{formatPct(data.metrics.churnRate)}</div>
              </div>
              <div className="card">
                <h4>Accuracy</h4>
                <div className="value">{formatPct(data.metrics.bestAccuracy)}</div>
              </div>
              <div className="card">
                <h4>Pred Revenue</h4>
                <div className="value">${formatMoney(data.metrics.avgPredictedRevenue)}</div>
              </div>
            </div>

            {tab === "Overview" && (
              <>
                <div className="card">
                  <h4>
                    <BarChart3 size={16} style={{ verticalAlign: "middle", marginRight: 8 }} />
                    Revenue Trend
                  </h4>
                  <Plot
                    data={[
                      {
                        x: data.charts.revenueTrend.map((d) => d.month),
                        y: data.charts.revenueTrend.map((d) => d.total),
                        type: "scatter",
                        mode: "lines+markers",
                        line: { color: "#0f766e", width: 3 }
                      }
                    ]}
                    layout={{ height: 360, paper_bgcolor: "white", plot_bgcolor: "white", margin: { t: 20, b: 40 } }}
                    useResizeHandler
                    style={{ width: "100%" }}
                  />
                </div>

                <div className="grid2">
                  <div className="card">
                    <h4>Segmentation</h4>
                    <Plot
                      data={[
                        {
                          x: data.charts.segmentation.map((d) => d.avgEngagement),
                          y: data.charts.segmentation.map((d) => d.avgSpend),
                          text: data.charts.segmentation.map((d) => d.region),
                          mode: "markers",
                          type: "scatter",
                          marker: {
                            size: data.charts.segmentation.map((d) => Math.max(10, d.customers / 12)),
                            color: ["#0ea5e9", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6"]
                          }
                        }
                      ]}
                      layout={{ height: 340, margin: { t: 20, b: 40 } }}
                      useResizeHandler
                      style={{ width: "100%" }}
                    />
                  </div>

                  <div className="card">
                    <h4>Churn Split</h4>
                    <Plot
                      data={[
                        {
                          labels: data.charts.churnDistribution.map((d) => d.status),
                          values: data.charts.churnDistribution.map((d) => d.count),
                          type: "pie",
                          hole: 0.6,
                          marker: { colors: ["#14b8a6", "#f97316"] }
                        }
                      ]}
                      layout={{ height: 340, margin: { t: 20, b: 20 } }}
                      useResizeHandler
                      style={{ width: "100%" }}
                    />
                  </div>
                </div>
              </>
            )}

            {tab === "Predictions" && (
              <>
                <div className="grid2">
                  <div className="card">
                    <h4>Churn Models</h4>
                    <div className="table-wrap">
                      <table className="table">
                        <thead>
                          <tr>
                            <th>Model</th>
                            <th>Accuracy</th>
                            <th>Precision</th>
                            <th>Recall</th>
                            <th>F1</th>
                          </tr>
                        </thead>
                        <tbody>
                          {data.models.classification.map((m) => (
                            <tr key={m.model}>
                              <td>{m.model}</td>
                              <td>{formatPct(m.accuracy)}</td>
                              <td>{formatPct(m.precision)}</td>
                              <td>{formatPct(m.recall)}</td>
                              <td>{formatPct(m.f1)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  <div className="card">
                    <h4>Revenue Models</h4>
                    <div className="table-wrap">
                      <table className="table">
                        <thead>
                          <tr>
                            <th>Model</th>
                            <th>RMSE</th>
                            <th>MAE</th>
                            <th>R2</th>
                          </tr>
                        </thead>
                        <tbody>
                          {data.models.regression.map((m) => (
                            <tr key={m.model}>
                              <td>{m.model}</td>
                              <td>{m.rmse}</td>
                              <td>{m.mae}</td>
                              <td>{m.r2}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>

                <div className="card" style={{ marginTop: 14 }}>
                  <h4>
                    <BrainCircuit size={16} style={{ verticalAlign: "middle", marginRight: 8 }} />
                    Predictions
                  </h4>
                  <div className="table-wrap">
                    <table className="table">
                      <thead>
                        <tr>
                          <th>Customer</th>
                          <th>Region</th>
                          <th>Contract</th>
                          <th>Pred Churn</th>
                          <th>Pred Revenue 3M</th>
                          <th>Actual Churn</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.predictions.rows.slice(0, 30).map((p) => (
                          <tr key={p.customer_id}>
                            <td>{p.customer_id}</td>
                            <td>{p.region}</td>
                            <td>{p.contract_type}</td>
                            <td>{formatPct(p.predicted_churn_probability)}</td>
                            <td>${formatMoney(p.predicted_revenue_next_3m)}</td>
                            <td>{p.actual_churn ? "Churned" : "Retained"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}

            {tab === "Insights" && (
              <>
                <div className="card">
                  <h4>
                    <Sparkles size={16} style={{ verticalAlign: "middle", marginRight: 8 }} />
                    Insights
                  </h4>
                  <div style={{ marginTop: 10 }}>
                    {data.insights.map((insight) => (
                      <span key={insight} className="badge">
                        {insight}
                      </span>
                    ))}
                  </div>
                </div>

                <div className="grid2" style={{ marginTop: 14 }}>
                  <div className="card">
                    <h4>Drivers</h4>
                    <Plot
                      data={[
                        {
                          type: "bar",
                          x: data.models.featureImportance
                            .slice(0, 10)
                            .map((d) => d.importance)
                            .reverse(),
                          y: data.models.featureImportance
                            .slice(0, 10)
                            .map((d) => d.feature)
                            .reverse(),
                          orientation: "h",
                          marker: { color: "#0ea5e9" }
                        }
                      ]}
                      layout={{ height: 360, margin: { l: 170, t: 20, b: 30 } }}
                      useResizeHandler
                      style={{ width: "100%" }}
                    />
                  </div>

                  <div className="card">
                    <h4>Correlation</h4>
                    <Plot
                      data={[
                        {
                          type: "heatmap",
                          x: Array.from(new Set(data.charts.correlation.map((d) => d.x))),
                          y: Array.from(new Set(data.charts.correlation.map((d) => d.y))),
                          z: (() => {
                            const keys = Array.from(new Set(data.charts.correlation.map((d) => d.x)));
                            return keys.map((rowKey) =>
                              keys.map((colKey) => {
                                const point = data.charts.correlation.find((d) => d.x === colKey && d.y === rowKey);
                                return point?.value ?? 0;
                              })
                            );
                          })(),
                          colorscale: "RdBu",
                          zmid: 0
                        }
                      ]}
                      layout={{ height: 360, margin: { l: 70, t: 20, b: 60 } }}
                      useResizeHandler
                      style={{ width: "100%" }}
                    />
                  </div>
                </div>

                <div className="card" style={{ marginTop: 14 }}>
                  <h4>High Risk</h4>
                  <div className="table-wrap">
                    <table className="table">
                      <thead>
                        <tr>
                          <th>Customer</th>
                          <th>Region</th>
                          <th>Contract</th>
                          <th>Monthly Spend</th>
                          <th>Churn Probability</th>
                          <th>Pred Revenue 3M</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.predictions.highRisk.map((p) => (
                          <tr key={p.customer_id}>
                            <td>{p.customer_id}</td>
                            <td>{p.region}</td>
                            <td>{p.contract_type}</td>
                            <td>${formatMoney(p.monthly_spend)}</td>
                            <td>{formatPct(p.predicted_churn_probability)}</td>
                            <td>${formatMoney(p.predicted_revenue_next_3m)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}
          </>
        )}
      </section>
    </main>
  );
}
