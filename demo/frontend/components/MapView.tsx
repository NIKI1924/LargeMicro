"use client";
import { useEffect, useState } from "react";
import type { StationStatus } from "@/lib/api";

const levelColors: Record<string, string> = {
  green: "#16a34a",
  yellow: "#d97706",
  red: "#dc2626",
};

interface Props {
  stations: StationStatus[];
  height?: number;
}

export default function MapView({ stations, height = 420 }: Props) {
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  if (!mounted || typeof window === "undefined") {
    return (
      <div style={{ height, background: "#f1f5f9", borderRadius: 10, display: "flex", alignItems: "center", justifyContent: "center", color: "#94a3b8" }}>
        Loading map...
      </div>
    );
  }

  return <MapInner stations={stations} height={height} />;
}

function MapInner({ stations, height }: Props & { height: number }) {
  const [L, setL] = useState<typeof import("leaflet") | null>(null);
  const [mapRef, setMapRef] = useState<HTMLDivElement | null>(null);
  const [mapInst, setMapInst] = useState<import("leaflet").Map | null>(null);

  useEffect(() => {
    import("leaflet").then(setL);
  }, []);

  useEffect(() => {
    if (!L || !mapRef || mapInst) return;

    const map = L.map(mapRef, {
      center: [36.75, 115.0],
      zoom: 11,
      zoomControl: true,
      attributionControl: true,
    });

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap",
      maxZoom: 18,
    }).addTo(map);

    // Add station markers
    stations.forEach((s) => {
      const color = levelColors[s.level] || "#16a34a";

      const icon = L.divIcon({
        className: "",
        html: `<div style="
          width: 32px; height: 32px; border-radius: 50%;
          background: ${color}22; border: 3px solid ${color};
          display: flex; align-items: center; justify-content: center;
          box-shadow: 0 2px 8px ${color}44;
        "><div style="width: 10px; height: 10px; border-radius: 50%; background: ${color};"></div></div>`,
        iconSize: [32, 32],
        iconAnchor: [16, 16],
      });

      const marker = L.marker([s.lat, s.lon], { icon }).addTo(map);

      const popupContent = `
        <div style="font-family: inherit; min-width: 180px;">
          <div style="font-weight: 700; font-size: 14px; margin-bottom: 6px;">${s.station_name}</div>
          <div style="font-size: 12px; color: #64748b; margin-bottom: 4px;">
            ${s.crop || "—"} · ${s.lat.toFixed(4)}°N, ${s.lon.toFixed(4)}°E
          </div>
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px;">
            <div style="background: #f8fafc; padding: 6px 8px; border-radius: 6px;">
              <div style="font-size: 10px; color: #94a3b8;">缺失率</div>
              <div style="font-weight: 600; font-size: 13px;">${(s.missing_rate * 100).toFixed(2)}%</div>
            </div>
            <div style="background: #f8fafc; padding: 6px 8px; border-radius: 6px;">
              <div style="font-size: 10px; color: #94a3b8;">最优RMSE</div>
              <div style="font-weight: 600; font-size: 13px;">${s.best_rmse ? s.best_rmse.toFixed(2) + "°C" : "—"}</div>
            </div>
            <div style="background: #f0fdf4; padding: 6px 8px; border-radius: 6px; grid-column: span 2;">
              <div style="font-size: 10px; color: #94a3b8;">AgriTTA改进</div>
              <div style="font-weight: 600; font-size: 13px; color: #16a34a;">
                ${s.improvement_pct !== null ? (s.improvement_pct > 0 ? "+" : "") + s.improvement_pct.toFixed(1) + "%" : "—"}
              </div>
            </div>
          </div>
        </div>
      `;

      marker.bindPopup(popupContent, { maxWidth: 250 });

      // Add station name label
      const label = L.divIcon({
        className: "",
        html: `<div style="
          font-size: 11px; font-weight: 600; color: #334155;
          text-shadow: 0 0 4px #fff, 0 0 4px #fff, 0 0 4px #fff;
          white-space: nowrap; pointer-events: none;
        ">${s.station_name}</div>`,
        iconSize: [80, 16],
        iconAnchor: [40, -10],
      });
      L.marker([s.lat, s.lon], { icon: label, interactive: false }).addTo(map);
    });

    // Fit bounds
    if (stations.length > 0) {
      const bounds = L.latLngBounds(stations.map((s) => [s.lat, s.lon]));
      map.fitBounds(bounds, { padding: [40, 40] });
    }

    setMapInst(map);

    return () => { map.remove(); };
  }, [L, mapRef, stations]);

  return <div ref={setMapRef} style={{ height, borderRadius: 10 }} />;
}
