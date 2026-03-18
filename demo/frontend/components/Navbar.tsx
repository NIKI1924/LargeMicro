"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";

type View = "user" | "ops";

const userNav = [
  { href: "/", label: "首页" },
  { href: "/forecast", label: "预报中心" },
  { href: "/history", label: "历史数据" },
  { href: "/about", label: "关于系统" },
];

const opsNav = [
  { href: "/ops", label: "系统概览" },
  { href: "/ops/monitor", label: "监测中心" },
  { href: "/ops/stations", label: "站点管理" },
  { href: "/ops/logs", label: "系统日志" },
];

export default function Navbar() {
  const pathname = usePathname();
  const isOps = pathname.startsWith("/ops");
  const [view, setView] = useState<View>(isOps ? "ops" : "user");

  const nav = view === "user" ? userNav : opsNav;

  return (
    <div className="sidebar">
      <div className="sidebar-brand">
        <h1>田间小气候<br />监测预测系统</h1>
        <p>曲周县农业气象网络</p>
      </div>

      {/* View toggle */}
      <div style={{ padding: "12px 12px 0" }}>
        <div style={{ display: "flex", background: "rgba(255,255,255,0.06)", borderRadius: 8, padding: 3 }}>
          <button
            onClick={() => setView("user")}
            style={{
              flex: 1, padding: "6px 0", borderRadius: 6, border: "none",
              fontSize: 12, fontWeight: 600, cursor: "pointer",
              background: view === "user" ? "#2563eb" : "transparent",
              color: view === "user" ? "#fff" : "#94a3b8",
            }}
          >用户视角</button>
          <button
            onClick={() => setView("ops")}
            style={{
              flex: 1, padding: "6px 0", borderRadius: 6, border: "none",
              fontSize: 12, fontWeight: 600, cursor: "pointer",
              background: view === "ops" ? "#2563eb" : "transparent",
              color: view === "ops" ? "#fff" : "#94a3b8",
            }}
          >运维视角</button>
        </div>
      </div>

      <nav className="sidebar-nav">
        <div className="sidebar-section">{view === "user" ? "气象服务" : "系统管理"}</div>
        {nav.map((item) => {
          const isActive = item.href === "/" || item.href === "/ops"
            ? pathname === item.href
            : pathname.startsWith(item.href);
          return (
            <Link key={item.href} href={item.href} className={`sidebar-link ${isActive ? "active" : ""}`}>
              {item.label}
            </Link>
          );
        })}
      </nav>

      <div style={{ padding: "12px 16px", borderTop: "1px solid rgba(255,255,255,0.08)", fontSize: 10, color: "#64748b" }}>
        v3.0 · 10站点 · 实时监测
      </div>
    </div>
  );
}
