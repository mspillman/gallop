import { useEffect, useMemo, useRef, useState } from 'react';
import type { ProfileSeries, SwarmSeries } from '../types';

function useElementWidth<T extends HTMLElement>(fallback = 640) {
  const ref = useRef<T | null>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const update = () => {
      const next = node.clientWidth;
      if (next > 0) setWidth(next);
    };
    update();
    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', update);
      return () => window.removeEventListener('resize', update);
    }
    const observer = new ResizeObserver(update);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return { ref, width };
}

function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  if (min === max) {
    if (min === 0) return [0, 1];
    const pad = Math.abs(min) * 0.1;
    min -= pad;
    max += pad;
  }
  const range = max - min;
  const rawStep = range / Math.max(1, count - 1);
  const magnitude = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const normalized = rawStep / magnitude;
  let step: number;
  if (normalized <= 1) step = 1;
  else if (normalized <= 2) step = 2;
  else if (normalized <= 5) step = 5;
  else step = 10;
  step *= magnitude;
  const start = Math.ceil(min / step) * step;
  const ticks: number[] = [];
  for (let value = start; value <= max + step * 0.001; value += step) {
    ticks.push(Number(value.toPrecision(12)));
    if (ticks.length > 20) break;
  }
  return ticks;
}

function fmtTick(value: number): string {
  const abs = Math.abs(value);
  if (abs === 0) return '0';
  if (abs >= 1_000_000 || abs < 0.001) return value.toExponential(1);
  if (abs >= 1000) return `${(value / 1000).toFixed(abs >= 10000 ? 0 : 1)}k`;
  if (abs >= 10) return value.toFixed(0);
  if (abs >= 1) return value.toFixed(1);
  return value.toFixed(2);
}

export interface LineSeries {
  name: string;
  color: string;
  points: { x: number; y: number }[];
  dashed?: boolean;
  area?: boolean;
}

export function LineChart({
  series,
  markers = [],
  height = 280,
  xLabel = 'Iteration',
  yLabel = 'Best χ²',
  logY = false,
  selectedX,
  onSelectX,
  ariaLabel,
  showLegend = true,
}: {
  series: LineSeries[];
  markers?: { x: number; label?: string; color?: string; dashed?: boolean }[];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  logY?: boolean;
  selectedX?: number | null;
  onSelectX?: (x: number) => void;
  ariaLabel: string;
  showLegend?: boolean;
}) {
  const { ref, width } = useElementWidth<HTMLDivElement>(620);
  const [hover, setHover] = useState<{ px: number; py: number; text: string } | null>(null);
  const margin = { top: 18, right: 18, bottom: 40, left: 56 };
  const innerW = Math.max(120, width - margin.left - margin.right);
  const innerH = height - margin.top - margin.bottom;
  const allPoints = series.flatMap((item) => item.points).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  const hasData = allPoints.length > 0;
  let xMin = hasData ? Math.min(...allPoints.map((p) => p.x)) : 0;
  let xMax = hasData ? Math.max(...allPoints.map((p) => p.x)) : 1;
  if (xMin === xMax) {
    xMin -= 0.5;
    xMax += 0.5;
  }
  const yValues = allPoints
    .map((p) => p.y)
    .filter((v) => (logY ? v > 0 : true));
  let yMin = yValues.length ? Math.min(...yValues) : 0;
  let yMax = yValues.length ? Math.max(...yValues) : 1;
  if (logY) {
    const logMin = Math.log10(Math.max(yMin, 0.0001));
    const logMax = Math.log10(Math.max(yMax, logMin + 0.01));
    const pad = Math.max(0.05, (logMax - logMin) * 0.08);
    yMin = Math.pow(10, logMin - pad);
    yMax = Math.pow(10, logMax + pad);
  } else if (yMin === yMax) {
    yMin = yMin - Math.abs(yMin) * 0.05 - 1;
    yMax = yMax + Math.abs(yMax) * 0.05 + 1;
  } else {
    const pad = (yMax - yMin) * 0.08;
    yMin -= pad;
    yMax += pad;
  }
  const xScale = (x: number) => margin.left + ((x - xMin) / (xMax - xMin)) * innerW;
  const yScale = (y: number) => {
    if (logY) {
      const t = (Math.log10(Math.max(y, 0.0001)) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin));
      return margin.top + innerH - t * innerH;
    }
    return margin.top + innerH - ((y - yMin) / (yMax - yMin)) * innerH;
  };
  const xTicks = useMemo(() => {
    const raw = niceTicks(xMin, xMax, Math.max(3, Math.min(7, Math.floor(innerW / 90))));
    return raw.filter((v) => Number.isFinite(v));
  }, [xMin, xMax, innerW]);
  const yTicks = niceTicks(yMin, yMax, 5);
  const primary = series[0];

  const handleMove = (event: React.MouseEvent<SVGSVGElement>) => {
    if (!primary || !primary.points.length) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const xValue = xMin + ((px - margin.left) / innerW) * (xMax - xMin);
    let nearest = primary.points[0];
    for (const point of primary.points) {
      if (Math.abs(point.x - xValue) < Math.abs(nearest.x - xValue)) nearest = point;
    }
    const py = yScale(nearest.y);
    const lines = series
      .map((item) => {
        const match = item.points.find((p) => p.x === nearest.x);
        return match ? `${item.name}: ${match.y.toLocaleString(undefined, { maximumFractionDigits: 2 })}` : null;
      })
      .filter(Boolean);
    setHover({
      px: xScale(nearest.x),
      py,
      text: `x ${nearest.x}${lines.length ? ` · ${lines.join(' · ')}` : ''}`,
    });
  };

  return (
    <div className="chart-wrap" ref={ref}>
      {showLegend && series.length > 0 && (
        <div className="chart-legend" aria-hidden="true">
          {series.map((item) => (
            <span key={item.name} className="legend-item">
              <span
                className="legend-swatch"
                style={{
                  background: item.dashed ? 'transparent' : item.color,
                  borderTop: item.dashed ? `2px dashed ${item.color}` : undefined,
                  height: item.dashed ? 0 : undefined,
                }}
              />
              {item.name}
            </span>
          ))}
          {markers.some((m) => m.label) && (
            <span className="legend-item">
              <span className="legend-swatch legend-swatch-marker" /> Event
            </span>
          )}
        </div>
      )}
      {!hasData ? (
        <div className="chart-empty" style={{ height }}>
          Waiting for data to plot.
        </div>
      ) : (
        <svg
          className="chart-svg"
          width={width}
          height={height}
          role="img"
          aria-label={ariaLabel}
          onMouseMove={handleMove}
          onMouseLeave={() => setHover(null)}
          onClick={(event) => {
            if (!onSelectX || !primary || !primary.points.length) return;
            const rect = event.currentTarget.getBoundingClientRect();
            const px = event.clientX - rect.left;
            const xValue = xMin + ((px - margin.left) / innerW) * (xMax - xMin);
            let nearest = primary.points[0];
            for (const point of primary.points) {
              if (Math.abs(point.x - xValue) < Math.abs(nearest.x - xValue)) nearest = point;
            }
            onSelectX(nearest.x);
          }}
        >
          {yTicks.map((tick) => (
            <g key={`y-${tick}`}>
              <line
                x1={margin.left}
                x2={margin.left + innerW}
                y1={yScale(tick)}
                y2={yScale(tick)}
                className="chart-grid"
              />
              <text x={margin.left - 8} y={yScale(tick) + 4} textAnchor="end" className="chart-tick">
                {fmtTick(tick)}
              </text>
            </g>
          ))}
          {xTicks.map((tick) => (
            <g key={`x-${tick}`}>
              <line
                x1={xScale(tick)}
                x2={xScale(tick)}
                y1={margin.top}
                y2={margin.top + innerH}
                className="chart-grid"
              />
              <text x={xScale(tick)} y={margin.top + innerH + 18} textAnchor="middle" className="chart-tick">
                {fmtTick(tick)}
              </text>
            </g>
          ))}
          <line x1={margin.left} x2={margin.left + innerW} y1={margin.top + innerH} y2={margin.top + innerH} className="chart-axis" />
          <line x1={margin.left} x2={margin.left} y1={margin.top} y2={margin.top + innerH} className="chart-axis" />
          <text
            x={margin.left + innerW / 2}
            y={height - 6}
            textAnchor="middle"
            className="chart-axis-label"
          >
            {xLabel}
          </text>
          <text
            transform={`translate(14 ${margin.top + innerH / 2}) rotate(-90)`}
            textAnchor="middle"
            className="chart-axis-label"
          >
            {yLabel}
          </text>
          {markers.map((marker, index) => (
            <g key={`marker-${marker.x}-${index}`}>
              <line
                x1={xScale(marker.x)}
                x2={xScale(marker.x)}
                y1={margin.top}
                y2={margin.top + innerH}
                className="chart-marker"
                style={{ stroke: marker.color }}
                strokeDasharray={marker.dashed ? '4 4' : undefined}
              />
              {marker.label && (
                <text x={xScale(marker.x) + 4} y={margin.top + 10} className="chart-marker-label">
                  {marker.label}
                </text>
              )}
            </g>
          ))}
          {selectedX != null && selectedX >= xMin && selectedX <= xMax && (
            <line
              x1={xScale(selectedX)}
              x2={xScale(selectedX)}
              y1={margin.top}
              y2={margin.top + innerH}
              className="chart-selected"
            />
          )}
          {series.map((item) => {
            const filtered = item.points.filter((p) => Number.isFinite(p.x) && (!logY || p.y > 0));
            if (!filtered.length) return null;
            const path = filtered
              .map((point, index) => `${index === 0 ? 'M' : 'L'}${xScale(point.x).toFixed(2)},${yScale(point.y).toFixed(2)}`)
              .join(' ');
            const areaPath = item.area
              ? `${path} L${xScale(filtered[filtered.length - 1].x).toFixed(2)},${(margin.top + innerH).toFixed(2)} L${xScale(filtered[0].x).toFixed(2)},${(margin.top + innerH).toFixed(2)} Z`
              : null;
            return (
              <g key={item.name}>
                {areaPath && <path d={areaPath} fill={item.color} opacity={0.08} />}
                <path
                  d={path}
                  fill="none"
                  stroke={item.color}
                  strokeWidth={2.2}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  strokeDasharray={item.dashed ? '6 4' : undefined}
                />
                {filtered.length <= 40 &&
                  filtered.map((point) => (
                    <circle
                      key={`${item.name}-${point.x}`}
                      cx={xScale(point.x)}
                      cy={yScale(point.y)}
                      r={2.6}
                      fill={item.color}
                    />
                  ))}
              </g>
            );
          })}
          {hover && (
            <g pointerEvents="none">
              <line
                x1={hover.px}
                x2={hover.px}
                y1={margin.top}
                y2={margin.top + innerH}
                className="chart-crosshair"
              />
              <circle cx={hover.px} cy={hover.py} r={4} fill="var(--surface)" stroke="var(--primary)" strokeWidth={2} />
            </g>
          )}
        </svg>
      )}
      {hover && hasData && (
        <div
          className="chart-tooltip"
          style={{
            left: Math.min(Math.max(hover.px + 12, 8), width - 180),
            top: Math.max(8, hover.py - 34),
          }}
        >
          {hover.text}
        </div>
      )}
    </div>
  );
}

export function Sparkline({
  values,
  color = 'var(--primary)',
  height = 34,
  ariaLabel = 'Trend sparkline',
}: {
  values: number[];
  color?: string;
  height?: number;
  ariaLabel?: string;
}) {
  if (!values.length) return <div style={{ height }} aria-hidden="true" />;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  const points = values
    .map((value, index) => {
      const x = values.length === 1 ? 50 : (index / (values.length - 1)) * 100;
      const y = 30 - ((value - min) / range) * 26 + 2;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(' ');
  return (
    <svg
      className="sparkline"
      viewBox="0 0 100 34"
      preserveAspectRatio="none"
      height={height}
      width="100%"
      role="img"
      aria-label={ariaLabel}
    >
      <polyline points={points} fill="none" stroke={color} strokeWidth={2} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

export function SwarmPlot({
  data,
  logScale = false,
  height = 300,
  ariaLabel,
}: {
  data: SwarmSeries;
  logScale?: boolean;
  height?: number;
  ariaLabel?: string;
}) {
  const { ref, width } = useElementWidth<HTMLDivElement>(620);
  const margin = { top: 16, right: 18, bottom: 42, left: 54 };
  const innerW = Math.max(120, width - margin.left - margin.right);
  const innerH = Math.max(100, height - margin.top - margin.bottom);
  const values = data.points.map((p) => (logScale ? Math.max(p.chisqd, 1e-6) : p.chisqd));
  const min = Math.min(...values);
  const max = Math.max(...values);
  const low = logScale ? Math.log10(min) : min - (max - min || 1) * 0.05;
  const high = logScale ? Math.log10(max + (max - min || 1) * 0.05) : max + (max - min || 1) * 0.05;
  const xScale = (value: number) => {
    const v = logScale ? Math.log10(Math.max(value, 1e-6)) : value;
    const denom = high - low || 1;
    return margin.left + ((v - low) / denom) * innerW;
  };
  const nSwarms = Math.max(1, data.n_swarms);
  const band = innerH / nSwarms;
  const xTicks = logScale
    ? niceTicks(min, max, 5).map((tick) => Math.pow(10, tick))
    : niceTicks(min, max, 5);
  const best = data.points.find((p) => p.particle === data.best_particle);
  return (
    <div className="chart-wrap" ref={ref}>
      <div className="chart-legend" aria-hidden="true">
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: 'var(--chart-observed)' }} /> Particle χ²
        </span>
        <span className="legend-item">
          <span className="legend-swatch legend-swatch-best" /> Best particle
        </span>
        <span className="legend-meta">
          {data.total_particles.toLocaleString()} particles · {nSwarms} swarms
          {data.sampled ? ' · sampled view' : ''}
          {logScale ? ' · log scale' : ''}
        </span>
      </div>
      <svg
        className="chart-svg"
        width={width}
        height={height}
        role="img"
        aria-label={ariaLabel ?? `Swarm χ² distribution across ${nSwarms} swarms`}
      >
        {xTicks.map((tick) => (
          <g key={`x-${tick}`}>
            <line x1={xScale(tick)} x2={xScale(tick)} y1={margin.top} y2={margin.top + innerH} className="chart-grid" />
            <text x={xScale(tick)} y={margin.top + innerH + 18} textAnchor="middle" className="chart-tick">
              {fmtTick(tick)}
            </text>
          </g>
        ))}
        {Array.from({ length: nSwarms }, (_, index) => {
          const y = margin.top + band * index + band / 2;
          return (
            <g key={`row-${index}`}>
              <line x1={margin.left} x2={margin.left + innerW} y1={y} y2={y} className="chart-row-line" />
              <text x={margin.left - 8} y={y + 4} textAnchor="end" className="chart-tick">
                S{index + 1}
              </text>
            </g>
          );
        })}
        <line x1={margin.left} x2={margin.left + innerW} y1={margin.top + innerH} y2={margin.top + innerH} className="chart-axis" />
        <line x1={margin.left} x2={margin.left} y1={margin.top} y2={margin.top + innerH} className="chart-axis" />
        <text x={margin.left + innerW / 2} y={height - 6} textAnchor="middle" className="chart-axis-label">
          Particle χ²{logScale ? ' (log scale)' : ''}
        </text>
        {data.points.map((point) => {
          const swarmIndex = Math.max(0, Math.min(nSwarms - 1, point.swarm - 1));
          const centerY = margin.top + band * swarmIndex + band / 2;
          const jitter = Math.sin(point.particle * 12.9898) * Math.min(band * 0.32, 10);
          const isBest = point.particle === data.best_particle;
          return (
            <circle
              key={`${point.swarm}-${point.particle}`}
              cx={xScale(point.chisqd)}
              cy={centerY + jitter}
              r={isBest ? 4.2 : 2.4}
              fill={isBest ? 'var(--chart-marker)' : 'var(--chart-observed)'}
              opacity={isBest ? 1 : 0.62}
              stroke={isBest ? 'var(--surface)' : undefined}
              strokeWidth={isBest ? 1.5 : 0}
            >
              <title>{`Swarm ${point.swarm} · particle ${point.particle + 1} · χ² ${point.chisqd.toLocaleString(undefined, { maximumFractionDigits: 2 })}${isBest ? ' (global best)' : ''}`}</title>
            </circle>
          );
        })}
        {best && (
          <text x={xScale(best.chisqd)} y={margin.top + band * Math.max(0, best.swarm - 1) - 2} textAnchor="middle" className="chart-marker-label">
            best {fmtTick(best.chisqd)}
          </text>
        )}
      </svg>
    </div>
  );
}

export function ProfileChart({
  data,
  height = 380,
  ariaLabel,
}: {
  data: ProfileSeries;
  height?: number;
  ariaLabel?: string;
}) {
  const { ref, width } = useElementWidth<HTMLDivElement>(620);
  const margin = { top: 18, right: 18, bottom: 38, left: 58 };
  const innerW = Math.max(120, width - margin.left - margin.right);
  const gap = 18;
  const topH = Math.max(110, (height - margin.top - margin.bottom - gap) * 0.7);
  const bottomY = margin.top + topH + gap;
  const bottomH = Math.max(60, height - margin.top - margin.bottom - gap - topH);
  const n = Math.min(data.x.length, data.observed.length, data.calculated.length, data.residual.length);
  const xs = data.x.slice(0, n);
  const xMin = xs.length ? xs[0] : 0;
  const xMax = xs.length ? xs[xs.length - 1] : 1;
  const xScale = (value: number) => margin.left + ((value - xMin) / (xMax - xMin || 1)) * innerW;
  const topValues = [...data.observed.slice(0, n), ...data.calculated.slice(0, n)];
  let yMin = topValues.length ? Math.min(...topValues) : 0;
  let yMax = topValues.length ? Math.max(...topValues) : 1;
  const pad = (yMax - yMin || 1) * 0.08;
  yMin -= pad;
  yMax += pad;
  const yTop = (value: number) => margin.top + topH - ((value - yMin) / (yMax - yMin || 1)) * topH;
  const residuals = data.residual.slice(0, n);
  const maxResid = residuals.length ? Math.max(...residuals.map((v) => Math.abs(v)), 1) : 1;
  const yResid = (value: number) => bottomY + bottomH / 2 - (value / maxResid) * (bottomH / 2) * 0.92;
  const pathFor = (values: number[], scaleY: (value: number) => number) =>
    values
      .map((value, index) => `${index === 0 ? 'M' : 'L'}${xScale(xs[index]).toFixed(2)},${scaleY(value).toFixed(2)}`)
      .join(' ');
  const xTicks = niceTicks(xMin, xMax, Math.max(3, Math.min(7, Math.floor(innerW / 90))));
  const topTicks = niceTicks(yMin, yMax, 4);
  const residTicks = [-maxResid, 0, maxResid];
  return (
    <div className="chart-wrap" ref={ref}>
      <div className="chart-legend" aria-hidden="true">
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: 'var(--chart-observed)' }} /> Observed
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: 'var(--chart-calculated)' }} /> Calculated
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: 'var(--chart-residual)' }} /> Residual ΔI/σ
        </span>
        {data.downsampled && <span className="legend-meta">downsampled ×{data.stride}</span>}
      </div>
      <svg
        className="chart-svg"
        width={width}
        height={height}
        role="img"
        aria-label={ariaLabel ?? 'Observed and calculated diffraction profile with residual'}
      >
        {topTicks.map((tick) => (
          <g key={`yt-${tick}`}>
            <line x1={margin.left} x2={margin.left + innerW} y1={yTop(tick)} y2={yTop(tick)} className="chart-grid" />
            <text x={margin.left - 8} y={yTop(tick) + 4} textAnchor="end" className="chart-tick">
              {fmtTick(tick)}
            </text>
          </g>
        ))}
        {xTicks.map((tick) => (
          <g key={`x-${tick}`}>
            <line x1={xScale(tick)} x2={xScale(tick)} y1={margin.top} y2={margin.top + topH} className="chart-grid" />
            <line x1={xScale(tick)} x2={xScale(tick)} y1={bottomY} y2={bottomY + bottomH} className="chart-grid" />
            <text x={xScale(tick)} y={bottomY + bottomH + 17} textAnchor="middle" className="chart-tick">
              {fmtTick(tick)}
            </text>
          </g>
        ))}
        <line x1={margin.left} x2={margin.left + innerW} y1={margin.top + topH} y2={margin.top + topH} className="chart-axis" />
        <line x1={margin.left} x2={margin.left} y1={margin.top} y2={margin.top + topH} className="chart-axis" />
        <text transform={`translate(14 ${margin.top + topH / 2}) rotate(-90)`} textAnchor="middle" className="chart-axis-label">
          Intensity
        </text>
        <path d={pathFor(data.observed.slice(0, n), yTop)} fill="none" stroke="var(--chart-observed)" strokeWidth={1.8} />
        <path d={pathFor(data.calculated.slice(0, n), yTop)} fill="none" stroke="var(--chart-calculated)" strokeWidth={1.6} strokeDasharray="5 3" />
        {residTicks.map((tick) => (
          <g key={`r-${tick}`}>
            <line
              x1={margin.left}
              x2={margin.left + innerW}
              y1={yResid(tick)}
              y2={yResid(tick)}
              className={tick === 0 ? 'chart-axis' : 'chart-grid'}
            />
            <text x={margin.left - 8} y={yResid(tick) + 4} textAnchor="end" className="chart-tick">
              {fmtTick(tick)}
            </text>
          </g>
        ))}
        <line x1={margin.left} x2={margin.left} y1={bottomY} y2={bottomY + bottomH} className="chart-axis" />
        <path
          d={pathFor(data.residual.slice(0, n), yResid)}
          fill="none"
          stroke="var(--chart-residual)"
          strokeWidth={1.3}
        />
        <text x={margin.left + innerW / 2} y={height - 5} textAnchor="middle" className="chart-axis-label">
          {data.x_label || '2θ (°)'}
        </text>
        <text transform={`translate(14 ${bottomY + bottomH / 2}) rotate(-90)`} textAnchor="middle" className="chart-axis-label">
          ΔI/σ
        </text>
      </svg>
    </div>
  );
}
