"use client";
import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import { api, type MonitorOverview, type Alert } from "@/lib/api";

const MapView = dynamic(() => import("@/components/MapView"), { ssr: false });

export default function OpsOverview() {
  const [overview, setOverview] = useState<MonitorOverview | null>(null);
  const [alerts, setAlerts] = useState<Alert[]>([]);

  useEffect(() => {
    Promise.all([api.getMonitorOverview(), api.getAlerts()])
      .then(([o, a]) => { setOverview(o); setAlerts(a); });
  }, []);

  if (!overview) return <div className="card" style={{ textAlign: "center", padding: 60, color: "#94a3b8" }}>加载中...</div>;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0 }}>系统概览</h1>

      {/* Service status */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 14 }}>
        {[
          { label: "API服务", status: "运行中", color: "#16a34a" },
          { label: "预报引擎", status: "已加载", color: "#16a34a" },
          { label: "数据库", status: "正常", color: "#16a34a" },
          { label: "站点在线", status: `${overview.green}/${overview.total_stations}`, color: overview.red > 0 ? "#d97706" : "#16a34a" },
        ].map((s) => (
          <div key={s.label} className="stat-card" style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <div style={{ width: 10, height: 10, borderRadius: "50%", background: s.color, boxShadow: `0 0 8px ${s.color}44` }} />
            <div>
              <div style={{ fontSize: 12, color: "#64748b" }}>{s.label}</div>
              <div style={{ fontWeight: 700, fontSize: 15 }}>{s.status}</div>
            </div>
          </div>
        ))}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "3fr 2fr", gap: 16 }}>
        {/* Map */}
        <div className="card" style={{ padding: 0, overflow: "hidden" }}>
          <div style={{ padding: "14px 20px 0" }}>
            <div className="card-title">站点健康地图</div>
          </div>
          <div style={{ padding: "8px 12px 12px" }}>
            <MapView stations={overview.stations} height={380} />
          </div>
        </div>

        {/* Alerts + stats */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          {/* Station health summary */}
          <div className="card">
            <div className="card-title" style={{ marginBottom: 12 }}>站点健康</div>
            <div style={{ display: "flex", gap: 16 }}>
              <div style={{ textAlign: "center", flex: 1 }}>
                <div style={{ width: 50, height: 50, borderRadius: "50%", background: "#dcfce7", display: "flex", alignItems: "center", justifyContent: "center", margin: "0 auto 6px", fontSize: 20, fontWeight: 700, color: "#16a34a" }}>{overview.green}</div>
                <div style={{ fontSize: 11, color: "#64748b" }}>正常</div>
              </div>
              <div style={{ textAlign: "center", flex: 1 }}>
                <div style={{ width: 50, height: 50, borderRadius: "50%", background: "#fef3c7", display: "flex", alignItems: "center", justifyContent: "center", margin: "0 auto 6px", fontSize: 20, fontWeight: 700, color: "#d97706" }}>{overview.yellow}</div>
                <div style={{ fontSize: 11, color: "#64748b" }}>警告</div>
              </div>
              <div style={{ textAlign: "center", flex: 1 }}>
                <div style={{ width: 50, height: 50, borderRadius: "50%", background: "#fee2e2", display: "flex", alignItems: "center", justifyContent: "center", margin: "0 auto 6px", fontSize: 20, fontWeight: 700, color: "#dc2626" }}>{overview.red}</div>
                <div style={{ fontSize: 11, color: "#64748b" }}>异常</div>
              </div>
            </div>
          </div>

          {/* Alerts */}
          <div className="card" style={{ flex: 1 }}>
            <div className="card-title" style={{ marginBottom: 12 }}>当前预警 ({alerts.length})</div>
            {alerts.length === 0 ? (
              <div style={{ textAlign: "center", color: "#94a3b8", padding: 20 }}>无预警信息</div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {alerts.map((a) => (
                  <div key={a.station_id} style={{
                    padding: "10px 14px", borderRadius: 8,
                    background: a.level === "red" ? "#fef2f2" : "#fffbeb",
                    borderLeft: `4px solid ${a.level === "red" ? "#dc2626" : "#d97706"}`,
                  }}>
                    <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 4 }}>{a.station_name}</div>
                    <ul style={{ margin: 0, paddingLeft: 16, fontSize: 11, color: "#64748b" }}>
                      {a.issues.map((issue, i) => <li key={i}>{issue}</li>)}
                    </ul>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Station list */}
      <div className="card">
        <div className="card-title" style={{ marginBottom: 14 }}>站点状态列表</div>
        <table style={{ width: "100%", fontSize: 13 }}>
          <thead>
            <tr style={{ borderBottom: "2px solid #e2e8f0" }}>
              <th style={{ padding: "8px 12px" }}>站点</th>
              <th style={{ padding: "8px 12px" }}>作物</th>
              <th style={{ padding: "8px 12px", textAlign: "right" }}>记录数</th>
              <th style={{ padding: "8px 12px", textAlign: "right" }}>缺失率</th>
              <th style={{ padding: "8px 12px" }}>健康状态</th>
            </tr>
          </thead>
          <tbody>
            {overview.stations.map((s) => (
              <tr key={s.station_id} style={{ borderBottom: "1px solid #f1f5f9" }}>
                <td style={{ padding: "8px 12px", fontWeight: 600 }}>{s.station_name}</td>
                <td style={{ padding: "8px 12px", color: "#64748b" }}>{s.crop}</td>
                <td style={{ padding: "8px 12px", textAlign: "right", fontFamily: "monospace" }}>{s.total_records.toLocaleString()}</td>
                <td style={{ padding: "8px 12px", textAlign: "right", fontFamily: "monospace" }}>{(s.missing_rate * 100).toFixed(2)}%</td>
                <td style={{ padding: "8px 12px" }}>
                  <span className={`badge badge-${s.level}`}>
                    {s.level === "green" ? "正常" : s.level === "yellow" ? "警告" : "异常"}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
