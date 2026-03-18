"use client";
import type { StationStatus } from "@/lib/api";

const levelColors = {
  green: "#16a34a",
  yellow: "#d97706",
  red: "#dc2626",
};

const levelBg = {
  green: "#dcfce7",
  yellow: "#fef3c7",
  red: "#fee2e2",
};

interface Props {
  stations: StationStatus[];
  onSelect?: (id: string) => void;
}

export default function StationMap({ stations, onSelect }: Props) {
  if (!stations.length) return null;

  // Compute bounds
  const lats = stations.map((s) => s.lat);
  const lons = stations.map((s) => s.lon);
  const minLat = Math.min(...lats) - 0.02;
  const maxLat = Math.max(...lats) + 0.02;
  const minLon = Math.min(...lons) - 0.02;
  const maxLon = Math.max(...lons) + 0.02;

  const W = 600, H = 400;
  const toX = (lon: number) => ((lon - minLon) / (maxLon - minLon)) * (W - 80) + 40;
  const toY = (lat: number) => ((maxLat - lat) / (maxLat - minLat)) * (H - 80) + 40;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ maxHeight: 400 }}>
      <rect x={0} y={0} width={W} height={H} rx={12} fill="#f0fdf4" stroke="#e2e8f0" />
      {/* Grid lines */}
      {[0.25, 0.5, 0.75].map((f) => (
        <g key={f} opacity={0.15}>
          <line x1={40} y1={40 + f * (H - 80)} x2={W - 40} y2={40 + f * (H - 80)} stroke="#94a3b8" />
          <line x1={40 + f * (W - 80)} y1={40} x2={40 + f * (W - 80)} y2={H - 40} stroke="#94a3b8" />
        </g>
      ))}
      {/* Station markers */}
      {stations.map((s) => {
        const x = toX(s.lon);
        const y = toY(s.lat);
        const color = levelColors[s.level];
        const bg = levelBg[s.level];
        return (
          <g
            key={s.station_id}
            onClick={() => onSelect?.(s.station_id)}
            style={{ cursor: "pointer" }}
          >
            <circle cx={x} cy={y} r={18} fill={bg} stroke={color} strokeWidth={2} opacity={0.9} />
            <circle cx={x} cy={y} r={6} fill={color} />
            <text x={x} y={y - 24} textAnchor="middle" fontSize={11} fontWeight={600} fill="#334155">
              {s.station_name}
            </text>
            {s.best_rmse && (
              <text x={x} y={y + 32} textAnchor="middle" fontSize={9} fill="#64748b">
                RMSE {s.best_rmse.toFixed(2)}°C
              </text>
            )}
          </g>
        );
      })}
      {/* Legend */}
      <g transform={`translate(${W - 140}, ${H - 80})`}>
        {(["green", "yellow", "red"] as const).map((level, i) => (
          <g key={level} transform={`translate(0, ${i * 20})`}>
            <circle cx={6} cy={6} r={5} fill={levelColors[level]} />
            <text x={16} y={10} fontSize={10} fill="#475569">
              {level === "green" ? "正常" : level === "yellow" ? "注意" : "预警"}
            </text>
          </g>
        ))}
      </g>
    </svg>
  );
}
