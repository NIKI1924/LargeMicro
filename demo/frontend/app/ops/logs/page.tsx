"use client";

// Simulated system logs
const LOGS = [
  { time: "2023-08-01 23:30:00", level: "INFO", service: "数据采集", msg: "全站数据采集完成，10/10站点成功" },
  { time: "2023-08-01 23:30:01", level: "INFO", service: "质量控制", msg: "数据质量检查通过" },
  { time: "2023-08-01 23:30:02", level: "WARN", service: "质量控制", msg: "白寨站预测误差偏高(RMSE>2.5°C)，标记为警告" },
  { time: "2023-08-01 23:00:00", level: "INFO", service: "预报引擎", msg: "AgriTTA预报更新: 10站×24h, 耗时1.2s" },
  { time: "2023-08-01 23:00:01", level: "INFO", service: "预报引擎", msg: "SDNet降尺度更新: 10站, 耗时0.8s" },
  { time: "2023-08-01 23:00:02", level: "INFO", service: "预报引擎", msg: "自适应融合完成, crossover=72h" },
  { time: "2023-08-01 22:30:00", level: "INFO", service: "数据采集", msg: "全站数据采集完成，10/10站点成功" },
  { time: "2023-08-01 22:00:00", level: "INFO", service: "预报引擎", msg: "AgriTTA预报更新: 10站×24h, 耗时1.1s" },
  { time: "2023-08-01 21:30:00", level: "INFO", service: "数据采集", msg: "全站数据采集完成，10/10站点成功" },
  { time: "2023-08-01 21:00:00", level: "INFO", service: "预报引擎", msg: "AgriTTA预报更新: 10站×24h, 耗时1.3s" },
  { time: "2023-08-01 20:30:00", level: "INFO", service: "数据采集", msg: "全站数据采集完成，9/10站点成功" },
  { time: "2023-08-01 20:30:01", level: "WARN", service: "数据采集", msg: "白寨站数据延迟>5min，已记录" },
  { time: "2023-08-01 20:00:00", level: "INFO", service: "预报引擎", msg: "SDNet降尺度更新: 10站, 耗时0.9s" },
  { time: "2023-08-01 19:30:00", level: "INFO", service: "数据采集", msg: "全站数据采集完成，10/10站点成功" },
  { time: "2023-08-01 18:00:00", level: "INFO", service: "系统", msg: "每日系统巡检完成，所有服务正常" },
];

const levelColors: Record<string, { bg: string; text: string }> = {
  INFO: { bg: "#f0fdf4", text: "#16a34a" },
  WARN: { bg: "#fffbeb", text: "#d97706" },
  ERROR: { bg: "#fef2f2", text: "#dc2626" },
};

export default function LogsPage() {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0 }}>系统日志</h1>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 14 }}>
        <div className="stat-card">
          <div className="stat-label">今日预报次数</div>
          <div className="stat-value">48</div>
          <div className="stat-sub">每小时更新</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">数据采集次数</div>
          <div className="stat-value">480</div>
          <div className="stat-sub">10站 × 48次/天</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">警告事件</div>
          <div className="stat-value" style={{ color: "#d97706" }}>2</div>
          <div className="stat-sub">白寨站相关</div>
        </div>
      </div>

      <div className="card">
        <div className="card-title" style={{ marginBottom: 14 }}>运行日志</div>
        <div style={{ display: "flex", flexDirection: "column", gap: 1 }}>
          {LOGS.map((log, i) => {
            const lc = levelColors[log.level] || levelColors.INFO;
            return (
              <div key={i} style={{ display: "flex", gap: 12, padding: "8px 12px", fontSize: 12, background: i % 2 === 0 ? "#fafafa" : "#fff", borderRadius: 4 }}>
                <span style={{ color: "#94a3b8", fontFamily: "monospace", whiteSpace: "nowrap" }}>{log.time}</span>
                <span style={{ padding: "1px 8px", borderRadius: 4, background: lc.bg, color: lc.text, fontWeight: 600, fontSize: 11, whiteSpace: "nowrap" }}>{log.level}</span>
                <span style={{ color: "#2563eb", fontWeight: 500, whiteSpace: "nowrap" }}>[{log.service}]</span>
                <span style={{ color: "#475569" }}>{log.msg}</span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
