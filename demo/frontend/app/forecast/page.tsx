"use client";
import { useEffect, useState, useCallback } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { api, type ForecastData, type HourlyForecast } from "@/lib/api";

const STATIONS_LIST = [
  { id: "shiyanshan", name: "实验站" }, { id: "wangzhuang", name: "王庄" },
  { id: "yumiaoyuan", name: "育苗园" }, { id: "huaiqiao", name: "槐桥" },
  { id: "nanliyue", name: "南里岳" }, { id: "anzhai", name: "安寨" },
  { id: "baizhai", name: "白寨" }, { id: "dahedao", name: "大河道" },
  { id: "houcun", name: "侯村" }, { id: "yizhuang", name: "依庄" },
];

const VARS = [
  { id: "Ta", label: "气温 (C)" }, { id: "RH", label: "湿度 (%)" },
  { id: "WS", label: "风速 (m/s)" }, { id: "P", label: "气压 (hPa)" },
  { id: "TC_5", label: "土温 (C)" }, { id: "VWC_5", label: "土壤含水量 (%)" },
];

const HOURS_OPTIONS = [
  { value: 24, label: "24小时" },
  { value: 48, label: "48小时" },
  { value: 96, label: "96小时 (4天)" },
  { value: 168, label: "168小时 (7天)" },
];

export default function ForecastPage() {
  const [stationId, setStationId] = useState("shiyanshan");
  const [variable, setVariable] = useState("Ta");
  const [hours, setHours] = useState(24);
  const [forecast, setForecast] = useState<ForecastData | null>(null);
  const [hourly, setHourly] = useState<HourlyForecast | null>(null);

  const load = useCallback(() => {
    api.getForecast(stationId, hours, variable).then(setForecast);
    api.getHourlyForecast(stationId).then(setHourly);
  }, [stationId, variable, hours]);

  useEffect(() => { load(); }, [load]);

  const sel: React.CSSProperties = { border: "1px solid #e2e8f0", borderRadius: 8, padding: "6px 12px", fontSize: 13, background: "#fff" };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <div>
        <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0 }}>预报中心</h1>
        <p style={{ fontSize: 13, color: "#94a3b8", margin: "4px 0 0" }}>基于AgriTTA融合模型的逐时气象预报</p>
      </div>

      {/* Controls */}
      <div className="card" style={{ padding: 14, display: "flex", gap: 16, alignItems: "end", flexWrap: "wrap" }}>
        <div>
          <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 4 }}>站点</label>
          <select value={stationId} onChange={(e) => setStationId(e.target.value)} style={sel}>
            {STATIONS_LIST.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
          </select>
        </div>
        <div>
          <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 4 }}>预报变量</label>
          <select value={variable} onChange={(e) => setVariable(e.target.value)} style={sel}>
            {VARS.map((v) => <option key={v.id} value={v.id}>{v.label}</option>)}
          </select>
        </div>
        <div>
          <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 4 }}>预报时效</label>
          <select value={hours} onChange={(e) => setHours(Number(e.target.value))} style={sel}>
            {HOURS_OPTIONS.map((h) => <option key={h.value} value={h.value}>{h.label}</option>)}
          </select>
        </div>
      </div>

      {forecast && (
        <>
          {/* Summary cards */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 14 }}>
            <div className="stat-card">
              <div className="stat-label">站点</div>
              <div style={{ fontSize: 18, fontWeight: 700, marginTop: 4 }}>{forecast.station_name}</div>
              <div className="stat-sub">{forecast.crop} / {forecast.forecast_hours}h预报</div>
            </div>
            <div className="stat-card" style={{ borderLeft: "3px solid #2563eb" }}>
              <div className="stat-label">预报均值</div>
              <div className="stat-value" style={{ color: "#2563eb" }}>{forecast.summary.mean}<span style={{ fontSize: 14 }}>{forecast.unit}</span></div>
            </div>
            <div className="stat-card" style={{ borderLeft: "3px solid #16a34a" }}>
              <div className="stat-label">预报最低</div>
              <div className="stat-value" style={{ color: "#16a34a" }}>{forecast.summary.min}<span style={{ fontSize: 14 }}>{forecast.unit}</span></div>
            </div>
            <div className="stat-card" style={{ borderLeft: "3px solid #dc2626" }}>
              <div className="stat-label">预报最高</div>
              <div className="stat-value" style={{ color: "#dc2626" }}>{forecast.summary.max}<span style={{ fontSize: 14 }}>{forecast.unit}</span></div>
            </div>
          </div>

          {/* Forecast chart - only forecast line, no ground truth */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">{forecast.variable_name} {forecast.forecast_hours}小时预报</div>
              <div style={{ fontSize: 11, color: "#94a3b8" }}>预报引擎: AgriTTA + SDNet Fusion</div>
            </div>
            <ResponsiveContainer width="100%" height={360}>
              <LineChart data={forecast.forecast} margin={{ top: 10, right: 20, bottom: 30, left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="hour" fontSize={11}
                  label={{ value: "预报时效 (h)", position: "insideBottom", offset: -15, fontSize: 11 }} />
                <YAxis fontSize={11}
                  label={{ value: forecast.unit, angle: -90, position: "insideLeft", offset: -5, fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ fontSize: 12, borderRadius: 8, border: "1px solid #e2e8f0" }}
                  formatter={(v: number) => [v + " " + forecast.unit, "预报值"]}
                  labelFormatter={(l) => `+${l}h`}
                />
                <Line type="monotone" dataKey="forecast" stroke="#2563eb" strokeWidth={2} dot={false} name="预报值" />
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Advice */}
          <div className="card">
            <div className="card-title" style={{ marginBottom: 12 }}>农事建议</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {forecast.advice.map((a, i) => (
                <div key={i} style={{
                  padding: "12px 16px", borderRadius: 10, fontSize: 13,
                  background: a.level === "danger" ? "#fef2f2" : a.level === "warning" ? "#fffbeb" : "#f0fdf4",
                  borderLeft: `4px solid ${a.level === "danger" ? "#dc2626" : a.level === "warning" ? "#d97706" : "#16a34a"}`,
                }}>
                  <div style={{ fontWeight: 700, marginBottom: 4 }}>{a.title}</div>
                  <div style={{ color: "#475569" }}>{a.content}</div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}

      {/* Hourly table */}
      {hourly && (
        <div className="card">
          <div className="card-title" style={{ marginBottom: 12 }}>逐时多变量预报</div>
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", fontSize: 12 }}>
              <thead>
                <tr style={{ borderBottom: "2px solid #e2e8f0" }}>
                  <th style={{ padding: "6px 10px", position: "sticky", left: 0, background: "#fff" }}>时效</th>
                  {hourly.variables.map((v) => (
                    <th key={v.id} style={{ padding: "6px 10px", textAlign: "right" }}>
                      {v.name}<br /><span style={{ fontWeight: 400, color: "#94a3b8" }}>({v.unit})</span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {hourly.hourly.map((row) => (
                  <tr key={row.hour} style={{ borderBottom: "1px solid #f1f5f9" }}>
                    <td style={{ padding: "6px 10px", fontWeight: 600, position: "sticky", left: 0, background: "#fff" }}>+{row.hour}h</td>
                    {hourly.variables.map((v) => (
                      <td key={v.id} style={{ padding: "6px 10px", textAlign: "right", fontFamily: "monospace" }}>
                        {row[v.id] !== undefined ? row[v.id] : "---"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
