"use client";
import { useEffect, useState, useCallback } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend, ScatterChart, Scatter, ZAxis } from "recharts";
import { api, type HistoryData } from "@/lib/api";

const STATIONS = [
  { id: "shiyanshan", name: "实验站" }, { id: "wangzhuang", name: "王庄" },
  { id: "yumiaoyuan", name: "育苗园" }, { id: "huaiqiao", name: "槐桥" },
  { id: "nanliyue", name: "南里岳" }, { id: "anzhai", name: "安寨" },
  { id: "baizhai", name: "白寨" }, { id: "dahedao", name: "大河道" },
  { id: "houcun", name: "侯村" }, { id: "yizhuang", name: "依庄" },
];

const VARS = [
  { id: "Ta", label: "气温", unit: "C", color: "#dc2626" },
  { id: "RH", label: "湿度", unit: "%", color: "#2563eb" },
  { id: "WS", label: "风速", unit: "m/s", color: "#16a34a" },
  { id: "P", label: "气压", unit: "hPa", color: "#7c3aed" },
  { id: "Rain", label: "降水", unit: "mm", color: "#0891b2" },
  { id: "TC_5", label: "土温", unit: "C", color: "#ea580c" },
  { id: "VWC_5", label: "土壤含水量", unit: "%", color: "#4f46e5" },
];

export default function HistoryPage() {
  const [stationId, setStationId] = useState("shiyanshan");
  const [variable, setVariable] = useState("Ta");
  const [days, setDays] = useState(7);
  const [data, setData] = useState<HistoryData | null>(null);

  // Multi-variable analysis
  const [multiVar1, setMultiVar1] = useState("Ta");
  const [multiVar2, setMultiVar2] = useState("RH");
  const [multiData1, setMultiData1] = useState<HistoryData | null>(null);
  const [multiData2, setMultiData2] = useState<HistoryData | null>(null);

  const resample = days > 30 ? "D" : "H";

  const load = useCallback(() => {
    api.getHistory(stationId, variable, days, resample).then(setData);
  }, [stationId, variable, days, resample]);

  useEffect(() => { load(); }, [load]);

  // Load multi-variable data
  useEffect(() => {
    api.getHistory(stationId, multiVar1, days, resample).then(setMultiData1);
    api.getHistory(stationId, multiVar2, days, resample).then(setMultiData2);
  }, [stationId, multiVar1, multiVar2, days, resample]);

  const sel: React.CSSProperties = { border: "1px solid #e2e8f0", borderRadius: 8, padding: "6px 12px", fontSize: 13, background: "#fff" };

  const chartData = data ? data.timestamps.map((t, i) => ({
    time: days > 30 ? t.slice(5, 10) : t.slice(11, 16),
    value: data.values[i],
  })) : [];

  // Multi-var overlay chart
  const multiChartData = multiData1 && multiData2 ? multiData1.timestamps.map((t, i) => ({
    time: days > 30 ? t.slice(5, 10) : t.slice(11, 16),
    v1: multiData1.values[i],
    v2: multiData2.values[i],
  })) : [];

  // Scatter data for correlation
  const scatterData: Array<{ x: number; y: number }> = multiData1 && multiData2
    ? (multiData1.values
        .map((v1, i) => ({ x: v1 as number, y: multiData2!.values[i] as number }))
        .filter(d => d.x !== null && d.y !== null && !isNaN(d.x) && !isNaN(d.y))
        .filter((_, i) => i % 3 === 0))
    : [];

  const v1Info = VARS.find(v => v.id === multiVar1) || VARS[0];
  const v2Info = VARS.find(v => v.id === multiVar2) || VARS[1];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <div>
        <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0 }}>历史数据</h1>
        <p style={{ fontSize: 13, color: "#94a3b8", margin: "4px 0 0" }}>查询各站点历史观测记录与多维分析</p>
      </div>

      <div className="card" style={{ padding: 14, display: "flex", gap: 16, alignItems: "end", flexWrap: "wrap" }}>
        <div>
          <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 4 }}>站点</label>
          <select value={stationId} onChange={(e) => setStationId(e.target.value)} style={sel}>
            {STATIONS.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
          </select>
        </div>
        <div>
          <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 4 }}>变量</label>
          <select value={variable} onChange={(e) => setVariable(e.target.value)} style={sel}>
            {VARS.map((v) => <option key={v.id} value={v.id}>{v.label}</option>)}
          </select>
        </div>
        <div>
          <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 4 }}>时间范围</label>
          <select value={days} onChange={(e) => setDays(Number(e.target.value))} style={sel}>
            <option value={3}>近3天</option>
            <option value={7}>近7天</option>
            <option value={30}>近30天</option>
            <option value={90}>近3个月</option>
            <option value={213}>全部数据</option>
          </select>
        </div>
      </div>

      {data && (
        <>
          {/* Stats */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 14 }}>
            <div className="stat-card">
              <div className="stat-label">均值</div>
              <div className="stat-value">{data.stats.mean}<span style={{ fontSize: 12 }}> {data.unit}</span></div>
            </div>
            <div className="stat-card" style={{ borderLeft: "3px solid #2563eb" }}>
              <div className="stat-label">最小值</div>
              <div className="stat-value" style={{ color: "#2563eb" }}>{data.stats.min}<span style={{ fontSize: 12 }}> {data.unit}</span></div>
            </div>
            <div className="stat-card" style={{ borderLeft: "3px solid #dc2626" }}>
              <div className="stat-label">最大值</div>
              <div className="stat-value" style={{ color: "#dc2626" }}>{data.stats.max}<span style={{ fontSize: 12 }}> {data.unit}</span></div>
            </div>
            <div className="stat-card">
              <div className="stat-label">标准差</div>
              <div className="stat-value">{data.stats.std}<span style={{ fontSize: 12 }}> {data.unit}</span></div>
            </div>
          </div>

          {/* Single variable chart */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">{data.station_name} - {data.variable_name}</div>
              <div style={{ fontSize: 11, color: "#94a3b8" }}>{data.timestamps.length} 条记录</div>
            </div>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={chartData} margin={{ top: 10, right: 20, bottom: 20, left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="time" fontSize={10} interval={Math.max(1, Math.floor(chartData.length / 10))} />
                <YAxis fontSize={11} label={{ value: data.unit, angle: -90, position: "insideLeft", fontSize: 11 }} />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} formatter={(v: number) => [v + " " + data.unit, data.variable_name]} />
                <Line type="monotone" dataKey="value" stroke="#2563eb" strokeWidth={1.5} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </>
      )}

      {/* Multi-variable analysis panel */}
      <div className="card">
        <div className="card-header">
          <div className="card-title">多变量分析</div>
        </div>
        <div style={{ display: "flex", gap: 16, marginBottom: 16, flexWrap: "wrap" }}>
          <div>
            <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 4 }}>变量 1</label>
            <select value={multiVar1} onChange={(e) => setMultiVar1(e.target.value)} style={sel}>
              {VARS.map((v) => <option key={v.id} value={v.id}>{v.label} ({v.unit})</option>)}
            </select>
          </div>
          <div>
            <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 4 }}>变量 2</label>
            <select value={multiVar2} onChange={(e) => setMultiVar2(e.target.value)} style={sel}>
              {VARS.map((v) => <option key={v.id} value={v.id}>{v.label} ({v.unit})</option>)}
            </select>
          </div>
        </div>

        {multiChartData.length > 0 && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
            {/* Dual-axis time series */}
            <div>
              <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>时序对比</div>
              <ResponsiveContainer width="100%" height={260}>
                <LineChart data={multiChartData} margin={{ top: 10, right: 30, bottom: 20, left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="time" fontSize={9} interval={Math.max(1, Math.floor(multiChartData.length / 8))} />
                  <YAxis yAxisId="left" fontSize={10} stroke={v1Info.color}
                    label={{ value: v1Info.label, angle: -90, position: "insideLeft", fontSize: 10, fill: v1Info.color }} />
                  <YAxis yAxisId="right" orientation="right" fontSize={10} stroke={v2Info.color}
                    label={{ value: v2Info.label, angle: 90, position: "insideRight", fontSize: 10, fill: v2Info.color }} />
                  <Tooltip contentStyle={{ fontSize: 11, borderRadius: 8 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line yAxisId="left" type="monotone" dataKey="v1" stroke={v1Info.color} strokeWidth={1.5} dot={false} name={v1Info.label} />
                  <Line yAxisId="right" type="monotone" dataKey="v2" stroke={v2Info.color} strokeWidth={1.5} dot={false} name={v2Info.label} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            {/* Scatter / correlation plot */}
            <div>
              <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>
                相关性分析 (n={scatterData.length})
              </div>
              <ResponsiveContainer width="100%" height={260}>
                <ScatterChart margin={{ top: 10, right: 20, bottom: 20, left: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis type="number" dataKey="x" fontSize={10} name={v1Info.label}
                    label={{ value: `${v1Info.label} (${v1Info.unit})`, position: "insideBottom", offset: -10, fontSize: 10 }} />
                  <YAxis type="number" dataKey="y" fontSize={10} name={v2Info.label}
                    label={{ value: `${v2Info.label} (${v2Info.unit})`, angle: -90, position: "insideLeft", fontSize: 10 }} />
                  <ZAxis range={[8, 8]} />
                  <Tooltip contentStyle={{ fontSize: 11, borderRadius: 8 }}
                    formatter={(v: number, name: string) => [v.toFixed(2), name === "x" ? v1Info.label : v2Info.label]} />
                  <Scatter data={scatterData} fill="#6366f1" opacity={0.4} />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
