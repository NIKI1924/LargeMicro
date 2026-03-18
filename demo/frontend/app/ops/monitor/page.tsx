"use client";
import { useEffect, useState } from "react";
import { api, type MonitorOverview, type QualityData } from "@/lib/api";

const VARS_8 = ["Ta", "RH", "WS", "P", "Rain", "Pvapor", "TC_5", "VWC_5"];
const VAR_NAMES: Record<string, string> = {
  Ta: "气温", RH: "湿度", WS: "风速", P: "气压",
  Rain: "降水", Pvapor: "水汽压", TC_5: "土温", VWC_5: "含水量",
};

export default function MonitorCenter() {
  const [overview, setOverview] = useState<MonitorOverview | null>(null);
  const [selectedStation, setSelectedStation] = useState("");
  const [quality, setQuality] = useState<QualityData | null>(null);

  useEffect(() => { api.getMonitorOverview().then(setOverview); }, []);
  useEffect(() => {
    if (selectedStation) api.getStationQuality(selectedStation).then(setQuality);
  }, [selectedStation]);

  if (!overview) return <div className="card" style={{ textAlign: "center", padding: 40, color: "#94a3b8" }}>加载中...</div>;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0 }}>监测中心</h1>

      <div className="card">
        <div className="card-title" style={{ marginBottom: 14 }}>数据质量监控</div>
        <table style={{ width: "100%", fontSize: 13 }}>
          <thead>
            <tr style={{ borderBottom: "2px solid #e2e8f0" }}>
              <th style={{ padding: "8px 12px" }}>站点</th>
              <th style={{ padding: "8px 12px", textAlign: "right" }}>记录数</th>
              <th style={{ padding: "8px 12px", textAlign: "right" }}>缺失率</th>
              <th style={{ padding: "8px 12px" }}>质量评分</th>
              <th style={{ padding: "8px 12px" }}>状态</th>
              <th style={{ padding: "8px 12px" }}>操作</th>
            </tr>
          </thead>
          <tbody>
            {overview.stations.map((s) => {
              const score = Math.max(0, 100 - s.missing_rate * 1000).toFixed(0);
              return (
                <tr key={s.station_id} style={{ borderBottom: "1px solid #f1f5f9" }}>
                  <td style={{ padding: "8px 12px", fontWeight: 600 }}>{s.station_name}</td>
                  <td style={{ padding: "8px 12px", textAlign: "right", fontFamily: "monospace" }}>{s.total_records.toLocaleString()}</td>
                  <td style={{ padding: "8px 12px", textAlign: "right", fontFamily: "monospace" }}>{(s.missing_rate * 100).toFixed(2)}%</td>
                  <td style={{ padding: "8px 12px" }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <div style={{ width: 60, height: 6, background: "#f1f5f9", borderRadius: 3 }}>
                        <div style={{ width: `${score}%`, height: "100%", background: Number(score) > 90 ? "#16a34a" : Number(score) > 70 ? "#d97706" : "#dc2626", borderRadius: 3 }} />
                      </div>
                      <span style={{ fontSize: 12, fontWeight: 600 }}>{score}</span>
                    </div>
                  </td>
                  <td style={{ padding: "8px 12px" }}>
                    <span className={`badge badge-${s.level}`}>{s.level === "green" ? "正常" : s.level === "yellow" ? "警告" : "异常"}</span>
                  </td>
                  <td style={{ padding: "8px 12px" }}>
                    <button onClick={() => setSelectedStation(s.station_id)}
                      style={{ fontSize: 12, color: "#2563eb", background: "none", border: "none", cursor: "pointer" }}>详情</button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {quality && (
        <div className="card">
          <div className="card-header">
            <div className="card-title">{quality.station_name} — 变量质量详情</div>
            <button onClick={() => { setQuality(null); setSelectedStation(""); }}
              style={{ fontSize: 12, color: "#94a3b8", background: "none", border: "none", cursor: "pointer" }}>关闭</button>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 16 }}>
            <div style={{ padding: 12, background: "#f8fafc", borderRadius: 8 }}>
              <div style={{ fontSize: 11, color: "#64748b" }}>总记录</div>
              <div style={{ fontWeight: 700 }}>{quality.total_records.toLocaleString()}</div>
            </div>
            <div style={{ padding: 12, background: "#f8fafc", borderRadius: 8 }}>
              <div style={{ fontSize: 11, color: "#64748b" }}>缺失率</div>
              <div style={{ fontWeight: 700 }}>{(quality.overall_missing_rate * 100).toFixed(2)}%</div>
            </div>
            <div style={{ padding: 12, background: "#f8fafc", borderRadius: 8 }}>
              <div style={{ fontSize: 11, color: "#64748b" }}>最大连续缺失</div>
              <div style={{ fontWeight: 700 }}>{quality.max_consecutive_missing}</div>
            </div>
          </div>
          <table style={{ width: "100%", fontSize: 12 }}>
            <thead>
              <tr style={{ borderBottom: "2px solid #e2e8f0" }}>
                <th style={{ padding: "6px 10px" }}>变量</th>
                <th style={{ padding: "6px 10px", textAlign: "right" }}>缺失数</th>
                <th style={{ padding: "6px 10px", textAlign: "right" }}>缺失率</th>
                <th style={{ padding: "6px 10px", textAlign: "right" }}>范围</th>
                <th style={{ padding: "6px 10px", textAlign: "right" }}>均值±标准差</th>
              </tr>
            </thead>
            <tbody>
              {VARS_8.map((v) => {
                const q = quality.variables[v];
                if (!q) return null;
                return (
                  <tr key={v} style={{ borderBottom: "1px solid #f1f5f9" }}>
                    <td style={{ padding: "6px 10px", fontWeight: 600 }}>{VAR_NAMES[v]}</td>
                    <td style={{ padding: "6px 10px", textAlign: "right", fontFamily: "monospace" }}>{q.missing_count}</td>
                    <td style={{ padding: "6px 10px", textAlign: "right", fontFamily: "monospace" }}>
                      <span style={{ color: q.missing_rate > 0.1 ? "#dc2626" : "inherit" }}>{(q.missing_rate * 100).toFixed(2)}%</span>
                    </td>
                    <td style={{ padding: "6px 10px", textAlign: "right", fontFamily: "monospace" }}>{q.min?.toFixed(1)} ~ {q.max?.toFixed(1)}</td>
                    <td style={{ padding: "6px 10px", textAlign: "right", fontFamily: "monospace" }}>{q.mean?.toFixed(2)} ± {q.std?.toFixed(2)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
