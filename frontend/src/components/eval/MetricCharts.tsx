import { useState } from "react";

export interface ChartSeries {
  key: string;
  label: string;
  color: string;
}

export interface ChartCategoryGroup {
  category: string;
  values: Record<string, number | null | undefined>;
}

interface GroupedBarChartProps {
  title: string;
  subtitle?: string;
  groups: ChartCategoryGroup[];
  series: ChartSeries[];
  maxValue?: number;
  valueFormat?: "percent" | "decimal";
}

export function GroupedBarChart({
  title,
  subtitle,
  groups,
  series,
  maxValue = 1.0,
  valueFormat = "percent",
}: GroupedBarChartProps) {
  const [hovered, setHovered] = useState<{
    category: string;
    seriesLabel: string;
    value: number;
  } | null>(null);

  const width = 680;
  const height = 240;
  const margin = { top: 20, right: 20, bottom: 42, left: 46 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;

  const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map((t) => t * maxValue);
  const groupWidth = plotW / Math.max(1, groups.length);
  const barAreaW = groupWidth * 0.74;
  const barW = Math.max(8, (barAreaW / Math.max(1, series.length)) - 3);

  function fmt(val: number): string {
    if (valueFormat === "percent") return `${(val * 100).toFixed(1)}%`;
    return val.toFixed(3);
  }

  return (
    <div className="rounded-lg border border-[#232B3A] bg-[#121721] p-4">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
          {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[11px]">
          {series.map((s) => (
            <span key={s.key} className="inline-flex items-center gap-1.5 text-slate-300">
              <span
                className="inline-block h-2.5 w-2.5 rounded-sm"
                style={{ backgroundColor: s.color }}
              />
              {s.label}
            </span>
          ))}
        </div>
      </div>

      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-60 min-w-[540px] w-full select-none"
          role="img"
          aria-label={title}
        >
          {/* Y-axis gridlines & labels */}
          {yTicks.map((tick) => {
            const y = margin.top + plotH - (tick / maxValue) * plotH;
            return (
              <g key={tick}>
                <line
                  x1={margin.left}
                  y1={y}
                  x2={width - margin.right}
                  y2={y}
                  stroke="#1E293B"
                  strokeDasharray="3 3"
                />
                <text
                  x={margin.left - 8}
                  y={y + 3}
                  textAnchor="end"
                  fill="#64748B"
                  fontSize="10"
                  fontFamily="monospace"
                >
                  {valueFormat === "percent" ? `${Math.round(tick * 100)}%` : tick.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* Baseline */}
          <line
            x1={margin.left}
            y1={margin.top + plotH}
            x2={width - margin.right}
            y2={margin.top + plotH}
            stroke="#334155"
          />

          {/* Grouped bars */}
          {groups.map((g, gIdx) => {
            const gx = margin.left + gIdx * groupWidth + (groupWidth - barAreaW) / 2;
            return (
              <g key={g.category}>
                {series.map((s, sIdx) => {
                  const raw = g.values[s.key];
                  if (typeof raw !== "number") return null;
                  const clamped = Math.max(0, Math.min(maxValue, raw));
                  const bh = (clamped / maxValue) * plotH;
                  const bx = gx + sIdx * (barW + 3);
                  const by = margin.top + plotH - bh;
                  return (
                    <g
                      key={s.key}
                      onMouseEnter={() =>
                        setHovered({
                          category: g.category,
                          seriesLabel: s.label,
                          value: raw,
                        })
                      }
                      onMouseLeave={() => setHovered(null)}
                    >
                      <rect
                        x={bx}
                        y={by}
                        width={barW}
                        height={Math.max(2, bh)}
                        rx={2}
                        fill={s.color}
                        fillOpacity={0.9}
                        className="transition-opacity hover:fill-opacity-100"
                      />
                    </g>
                  );
                })}
                <text
                  x={margin.left + gIdx * groupWidth + groupWidth / 2}
                  y={margin.top + plotH + 18}
                  textAnchor="middle"
                  fill="#CBD5E1"
                  fontSize="11"
                  fontFamily="monospace"
                >
                  {g.category}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="mt-1 min-h-[18px] text-right font-mono text-[11px] text-slate-400">
        {hovered
          ? `${hovered.category} · ${hovered.seriesLabel}: ${fmt(hovered.value)}`
          : "Hover any bar to inspect exact value"}
      </div>
    </div>
  );
}

interface HorizontalDistributionProps {
  title: string;
  entries: Array<{ label: string; value: number; color?: string }>;
}

export function HorizontalDistribution({ title, entries }: HorizontalDistributionProps) {
  const maxVal = Math.max(1, ...entries.map((e) => e.value));
  return (
    <div className="rounded-lg border border-[#232B3A] bg-[#121721] p-4 space-y-2.5">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">{title}</h3>
      {entries.length === 0 ? (
        <p className="text-xs text-slate-500">No entries recorded.</p>
      ) : (
        <div className="space-y-2">
          {entries.map((entry) => {
            const pct = Math.max(2, (entry.value / maxVal) * 100);
            return (
              <div key={entry.label} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="truncate font-mono text-slate-300">{entry.label}</span>
                  <span className="font-mono font-semibold text-slate-100 tabular-nums">
                    {entry.value}
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-[#0B0E14]">
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${entry.value === 0 ? 0 : pct}%`,
                      backgroundColor: entry.color || "#3B82F6",
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
