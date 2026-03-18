"use client";
import { useEffect, useState } from "react";
import { api, type StationCurrent } from "@/lib/api";

const STATION_LIST = [
  { id: "shiyanshan", name: "实验站" },
  { id: "wangzhuang", name: "王庄" },
  { id: "yumiaoyuan", name: "育苗园" },
  { id: "huaiqiao", name: "槐桥" },
  { id: "nanliyue", name: "南里岳" },
  { id: "anzhai", name: "安寨" },
  { id: "baizhai", name: "白寨" },
  { id: "dahedao", name: "大河道" },
  { id: "houcun", name: "侯村" },
  { id: "yizhuang", name: "依庄" },
];

const KNOWN_ISSUES: Record<string, string[]> = {
  baizhai: [
    "SDNet降尺度预测误差显著偏高(RMSE 2.56°C vs 均值1.5°C)",
    "跨站点验证表现最差，可能存在传感器偏差",
    "建议现场检查设备状态和站点环境",
  ],
};

export default function StationsPage() {
  const [selected, setSelected] = useState("shiyanshan");
  const [detail, setDetail] = useState<StationCurrent | null>(null);

  useEffect(() => {
    api.getCurrentStation(selected).then(setDetail);
  }, [selected]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0 }}>站点管理</h1>

      <div style={{ display: "grid", gridTemplateColumns: "250px 1fr", gap: 16 }}>
        {/* Station list */}
        <div className="card" style={{ padding: 8 }}>
          {STATION_LIST.map((st) => {
            const hasIssue = st.id in KNOWN_ISSUES;
            return (
              <div key={st.id} onClick={() => setSelected(st.id)}
                style={{
                  padding: "10px 14px", borderRadius: 8, cursor: "pointer", marginBottom: 2,
                  background: selected === st.id ? "#eff6ff" : "transparent",
                  borderLeft: selected === st.id ? "3px solid #2563eb" : "3px solid transparent",
                  display: "flex", justifyContent: "space-between", alignItems: "center",
                }}>
                <span style={{ fontSize: 13, fontWeight: selected === st.id ? 700 : 500 }}>{st.name}</span>
                {hasIssue && <span className="badge badge-yellow" style={{ fontSize: 10 }}>!</span>}
              </div>
            );
          })}
        </div>

        {/* Detail */}
        {detail && (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div className="card">
              <h2 style={{ fontSize: 17, fontWeight: 700, marginBottom: 4 }}>{detail.station_name}</h2>
              <div style={{ fontSize: 13, color: "#64748b", marginBottom: 16 }}>
                {detail.lat.toFixed(4)}°N, {detail.lon.toFixed(4)}°E · {detail.crop}
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12 }}>
                {Object.entries(detail.readings).slice(0, 6).map(([key, r]) => (
                  <div key={key} style={{ padding: 12, background: "#f8fafc", borderRadius: 8 }}>
                    <div style={{ fontSize: 11, color: "#94a3b8" }}>{r.name}</div>
                    <div style={{ fontSize: 18, fontWeight: 700 }}>
                      {r.value !== null ? r.value : "—"}
                      <span style={{ fontSize: 11, fontWeight: 400, color: "#64748b" }}> {r.unit}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Known issues */}
            {KNOWN_ISSUES[selected] && (
              <div className="card" style={{ background: "#fffbeb", borderColor: "#fde68a" }}>
                <div style={{ fontWeight: 700, fontSize: 14, color: "#92400e", marginBottom: 8 }}>已知问题</div>
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, color: "#78350f", lineHeight: 1.8 }}>
                  {KNOWN_ISSUES[selected].map((issue, i) => <li key={i}>{issue}</li>)}
                </ul>
              </div>
            )}

            <div className="card">
              <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 8 }}>站点信息</div>
              <table style={{ fontSize: 13, width: "100%" }}>
                <tbody>
                  {[
                    ["站点编号", selected],
                    ["站点名称", detail.station_name],
                    ["经度", detail.lon.toFixed(4) + "°E"],
                    ["纬度", detail.lat.toFixed(4) + "°N"],
                    ["作物类型", detail.crop],
                    ["最新观测", detail.observation_time],
                    ["采集频率", "30分钟"],
                    ["数据通道", "GPRS无线传输"],
                  ].map(([k, v]) => (
                    <tr key={k} style={{ borderBottom: "1px solid #f1f5f9" }}>
                      <td style={{ padding: "6px 10px", color: "#64748b", width: 120 }}>{k}</td>
                      <td style={{ padding: "6px 10px", fontWeight: 500 }}>{v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
