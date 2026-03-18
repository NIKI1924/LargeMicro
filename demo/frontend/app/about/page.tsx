"use client";

export default function AboutPage() {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0 }}>关于系统</h1>

      <div className="card">
        <h2 style={{ fontSize: 16, fontWeight: 700, marginBottom: 12 }}>系统简介</h2>
        <p style={{ fontSize: 14, color: "#475569", lineHeight: 1.8 }}>
          田间小气候监测预测系统是面向曲周县农业气象服务的综合平台，覆盖10个自动气象站，
          实现气象数据实时采集、质量监控、短临预报及农事指导等功能。
        </p>
        <p style={{ fontSize: 14, color: "#475569", lineHeight: 1.8, marginTop: 8 }}>
          系统采用"监测-预报-服务"一体化架构，融合空间降尺度技术与时序预测技术，
          为精准农业提供站点级气象预报服务。
        </p>
      </div>

      <div className="card">
        <h2 style={{ fontSize: 16, fontWeight: 700, marginBottom: 12 }}>核心能力</h2>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
          {[
            { title: "空间降尺度", desc: "将0.25度网格气象预报降尺度至站点级，空间分辨率提升约25倍" },
            { title: "时序预测", desc: "基于在线学习的自适应时序预测，支持多变量多时效" },
            { title: "智能融合", desc: "自适应权重融合机制，短期和中期预报各取所长" },
            { title: "农事指导", desc: "基于预报结果自动生成霜冻、高温、干旱等农事建议" },
          ].map((item) => (
            <div key={item.title} style={{ padding: 16, background: "#f8fafc", borderRadius: 10 }}>
              <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 4 }}>{item.title}</div>
              <div style={{ fontSize: 13, color: "#64748b" }}>{item.desc}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <h2 style={{ fontSize: 16, fontWeight: 700, marginBottom: 12 }}>监测网络</h2>
        <p style={{ fontSize: 14, color: "#475569", lineHeight: 1.8 }}>
          系统覆盖曲周县10个自动气象站，监测气温、湿度、风速、风向、气压、降水、土壤温湿度等
          30余个气象要素，采集频率为每30分钟一次。站点覆盖玉米-小麦轮作区、蔬菜种植区、
          果园等多种农业场景。
        </p>
      </div>

      <div className="card">
        <h2 style={{ fontSize: 16, fontWeight: 700, marginBottom: 12 }}>技术架构</h2>
        <div style={{ display: "flex", gap: 12, justifyContent: "center", flexWrap: "wrap", padding: "10px 0" }}>
          {["数据采集层", "质量控制层", "预报引擎层", "服务应用层"].map((layer, i) => (
            <div key={layer} style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <div style={{ padding: "10px 20px", background: `hsl(${220 + i * 30}, 70%, ${92 - i * 5}%)`, borderRadius: 8, fontWeight: 600, fontSize: 13 }}>
                {layer}
              </div>
              {i < 3 && <span style={{ color: "#94a3b8" }}>→</span>}
            </div>
          ))}
        </div>
        <ul style={{ fontSize: 13, color: "#475569", lineHeight: 2, marginTop: 12 }}>
          <li><strong>数据采集</strong>：10站自动气象站 + ERA5再分析资料</li>
          <li><strong>质量控制</strong>：自动异常检测、缺失率监控、站点健康评分</li>
          <li><strong>预报引擎</strong>：SDNet降尺度 + iTransformer时序预测 + 自适应融合</li>
          <li><strong>服务应用</strong>：气象预报产品 + 农事指导 + 预警服务</li>
        </ul>
      </div>

      <div style={{ fontSize: 12, color: "#94a3b8", textAlign: "center", padding: "10px 0" }}>
        中国农业大学 · 田间小气候监测预测系统 · 2025
      </div>
    </div>
  );
}
