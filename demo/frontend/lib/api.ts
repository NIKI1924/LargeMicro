const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8080";

async function fetchAPI<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

/* ---- Types ---- */
export interface StationWeather {
  station_id: string; station_name: string;
  lat: number; lon: number; crop: string;
  ta: number | null; rh: number | null;
  ws: number | null; p: number | null;
}

export interface CurrentWeatherAll {
  observation_time: string;
  stations: StationWeather[];
}

export interface Reading {
  value: number | null; name: string; unit: string; icon: string;
}

export interface StationCurrent {
  station_id: string; station_name: string;
  lat: number; lon: number; crop: string;
  observation_time: string;
  readings: Record<string, Reading>;
  trend_24h: Array<{ time: string; ta: number | null }>;
}

export interface ForecastPoint {
  hour: number; forecast: number; observed: number;
}

export interface FarmAdvice {
  level: string; title: string; content: string;
}

export interface ForecastData {
  station_id: string; station_name: string; crop: string;
  variable: string; variable_name: string; unit: string;
  forecast_hours: number;
  forecast: ForecastPoint[];
  summary: { mean: number; min: number; max: number };
  advice: FarmAdvice[];
}

export interface HourlyForecast {
  station_id: string; station_name: string;
  variables: Array<{ id: string; name: string; unit: string }>;
  hourly: Array<Record<string, number>>;
}

export interface HistoryData {
  station_id: string; station_name: string;
  variable: string; variable_name: string; unit: string;
  timestamps: string[]; values: (number | null)[];
  stats: { mean: number; min: number; max: number; std: number };
}

export interface StationStatus {
  station_id: string; station_name: string;
  lat: number; lon: number; crop: string;
  level: "green" | "yellow" | "red";
  missing_rate: number; total_records: number;
  best_rmse: number | null; improvement_pct: number | null;
}

export interface MonitorOverview {
  total_stations: number; red: number; yellow: number; green: number;
  stations: StationStatus[];
}

export interface Alert {
  station_id: string; station_name: string;
  level: "red" | "yellow"; issues: string[];
}

export interface QualityData {
  station_id: string; station_name: string;
  total_records: number; overall_missing_rate: number;
  max_consecutive_missing: number;
  variables: Record<string, {
    missing_count: number; missing_rate: number;
    min: number | null; max: number | null;
    mean: number | null; std: number | null;
  }>;
}

/* ---- API ---- */
export const api = {
  // Weather (user view)
  getCurrentAll: () => fetchAPI<CurrentWeatherAll>("/api/weather/current"),
  getCurrentStation: (id: string) => fetchAPI<StationCurrent>(`/api/weather/current/${id}`),
  getHistory: (id: string, variable: string, days: number = 7, resample: string = "H") =>
    fetchAPI<HistoryData>(`/api/weather/history/${id}?variable=${variable}&days=${days}&resample=${resample}`),

  // Forecast (user view)
  getForecast: (id: string, hours: number = 24, variable: string = "Ta") =>
    fetchAPI<ForecastData>(`/api/forecast/${id}?hours=${hours}&variable=${variable}`),
  getHourlyForecast: (id: string) =>
    fetchAPI<HourlyForecast>(`/api/forecast/${id}/hourly`),

  // Monitor (ops view)
  getMonitorOverview: () => fetchAPI<MonitorOverview>("/api/monitor/overview"),
  getAlerts: () => fetchAPI<Alert[]>("/api/monitor/alerts"),
  getStationQuality: (id: string) => fetchAPI<QualityData>(`/api/data/quality/${id}`),

  // Config
  getStations: () => fetchAPI<Array<{ id: string; name_cn: string; lat: number; lon: number; crop: string }>>("/api/data/stations"),
};
