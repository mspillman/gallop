import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import * as echarts from 'echarts/core';
import { LineChart as EChartsLineChart, ScatterChart } from 'echarts/charts';
import {
  AxisPointerComponent,
  DataZoomInsideComponent,
  GridComponent,
  MarkLineComponent,
  TooltipComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { EChartsCoreOption, EChartsType } from 'echarts/core';
import type { LearningRateResult, ProfileSeries, SwarmSeries } from '../types';
import './charts-monitor.css';

echarts.use([
  EChartsLineChart,
  ScatterChart,
  AxisPointerComponent,
  DataZoomInsideComponent,
  GridComponent,
  MarkLineComponent,
  TooltipComponent,
  CanvasRenderer,
]);

export interface LineSeries {
  name: string;
  color: string;
  points: { x: number; y: number }[];
  dashed?: boolean;
  area?: boolean;
}

export interface LogAxisTick {
  position: number;
  value: number;
  label: string;
}

export interface LogAxis {
  low: number;
  high: number;
  ticks: LogAxisTick[];
}

export interface SwarmSummaryRow {
  swarm: number;
  count: number;
  min: number;
  p25: number;
  median: number;
  p75: number;
  p90: number;
  max: number;
  best: number;
}

export interface ProfileDatum {
  x: number;
  observed: number;
  calculated: number;
  residual: number;
}

export interface LrSweepPoint {
  learningRate: number;
  loss: number;
  normalised: number;
  selected: boolean;
}

export interface NormalisedLrSweep {
  points: LrSweepPoint[];
  minLoss: number | null;
  selectedLr: number | null;
  selected: LrSweepPoint | null;
}

export interface ChartPalette {
  observed: string;
  calculated: string;
  residual: string;
  marker: string;
  grid: string;
  axis: string;
  text: string;
  textMuted: string;
  surface: string;
  border: string;
  primary: string;
}

const FALLBACK_PALETTE: ChartPalette = {
  observed: '#0072b2',
  calculated: '#d55e00',
  residual: '#64748b',
  marker: '#b96e00',
  grid: '#dde5ef',
  axis: '#a9b7c9',
  text: '#0f172a',
  textMuted: '#5b677a',
  surface: '#ffffff',
  border: '#d6dee9',
  primary: '#1d4ed8',
};

export function readChartPalette(): ChartPalette {
  if (typeof window === 'undefined' || typeof document === 'undefined' || !document.documentElement) {
    return FALLBACK_PALETTE;
  }
  const style = window.getComputedStyle(document.documentElement);
  const read = (name: string, fallback: string) => style.getPropertyValue(name).trim() || fallback;
  return {
    observed: read('--chart-observed', FALLBACK_PALETTE.observed),
    calculated: read('--chart-calculated', FALLBACK_PALETTE.calculated),
    residual: read('--chart-residual', FALLBACK_PALETTE.residual),
    marker: read('--chart-marker', FALLBACK_PALETTE.marker),
    grid: read('--chart-grid', FALLBACK_PALETTE.grid),
    axis: read('--chart-axis', FALLBACK_PALETTE.axis),
    text: read('--text', FALLBACK_PALETTE.text),
    textMuted: read('--text-muted', FALLBACK_PALETTE.textMuted),
    surface: read('--surface', FALLBACK_PALETTE.surface),
    border: read('--border', FALLBACK_PALETTE.border),
    primary: read('--primary', FALLBACK_PALETTE.primary),
  };
}

function useChartPalette(): ChartPalette {
  const [palette, setPalette] = useState<ChartPalette>(() => readChartPalette());
  useEffect(() => {
    if (typeof MutationObserver === 'undefined' || typeof document === 'undefined') return;
    const observer = new MutationObserver(() => setPalette(readChartPalette()));
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => observer.disconnect();
  }, []);
  return palette;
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
  const start = Math.ceil(min / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let value = start; value <= max + step * 1e-9; value += step) {
    ticks.push(Number(value.toPrecision(12)));
    if (ticks.length > 20) break;
  }
  return ticks;
}

function fmtTick(value: number): string {
  if (!Number.isFinite(value)) return '';
  const abs = Math.abs(value);
  if (abs === 0) return '0';
  if (abs >= 1_000_000 || abs < 0.001) return value.toExponential(1);
  if (abs >= 1000) return `${(value / 1000).toFixed(abs >= 10000 ? 0 : 1)}k`;
  if (abs >= 10) return value.toFixed(0);
  if (abs >= 1) return value.toFixed(1);
  return value.toFixed(2);
}

function fmtMetric(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 0.001 || abs >= 1_000_000)) return value.toExponential(2);
  return value.toLocaleString(undefined, { maximumFractionDigits: digits });
}

function fmtLr(value: number): string {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs !== 0 && abs < 0.0001) return value.toExponential(1);
  if (abs >= 1) return String(Number(value.toPrecision(4)));
  return value.toPrecision(3).replace(/0+$/, '').replace(/\.$/, '');
}

/**
 * Build a log10 domain and tick positions for a log-scaled value axis.
 * Padding is applied in log space so ticks stay evenly spaced on screen,
 * and tick labels are formatted from the original (non-log) values.
 */
export function buildLogAxis(min: number, max: number, count = 5): LogAxis {
  const positive = [min, max].filter((value) => Number.isFinite(value) && value > 0);
  if (positive.length === 0) return { low: 0, high: 1, ticks: [] };
  const lowValue = Math.max(minOf(positive), 1e-12);
  const highValue = Math.max(maxOf(positive), lowValue * 1.000001);
  const lo = Math.log10(lowValue);
  const hi = Math.log10(highValue);
  const span = hi - lo;
  const pad = Math.max(0.05, span * 0.08);
  const low = lo - pad;
  const high = hi + pad;
  const ticks = niceTicks(low, high, count).map((position) => {
    const value = Number(Math.pow(10, position).toPrecision(6));
    return { position, value, label: fmtTick(value) };
  });
  return { low, high, ticks };
}

/** Deterministic per-swarm statistics from the displayed (possibly sampled) swarm points. */
function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return NaN;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

export function summariseSwarms(data: SwarmSeries): SwarmSummaryRow[] {
  const nSwarms = Math.max(1, data.n_swarms);
  if (Array.isArray(data.per_swarm) && data.per_swarm.length > 0) {
    return data.per_swarm.map((row) => ({
      swarm: row.swarm,
      count: row.count,
      min: row.min,
      p25: row.p25 ?? row.min,
      median: row.median,
      p75: row.p75 ?? row.median,
      p90: row.p90 ?? row.max,
      max: row.max,
      best: row.best_chisqd ?? row.min,
    }));
  }
  const grouped: number[][] = Array.from({ length: nSwarms }, () => []);
  for (const point of data.points) {
    if (!Number.isFinite(point.chisqd)) continue;
    const index = Math.max(0, Math.min(nSwarms - 1, Math.round(point.swarm) - 1));
    grouped[index].push(point.chisqd);
  }
  return grouped.map((values, index) => {
    if (values.length === 0) {
      return {
        swarm: index + 1,
        count: 0,
        min: NaN,
        p25: NaN,
        median: NaN,
        p75: NaN,
        p90: NaN,
        max: NaN,
        best: NaN,
      };
    }
    const sorted = [...values].sort((a, b) => a - b);
    return {
      swarm: index + 1,
      count: sorted.length,
      min: sorted[0],
      p25: quantile(sorted, 0.25),
      median: quantile(sorted, 0.5),
      p75: quantile(sorted, 0.75),
      p90: quantile(sorted, 0.9),
      max: sorted[sorted.length - 1],
      best: sorted[0],
    };
  });
}

/** Align observed/calculated/residual profile arrays to the shortest length, dropping non-finite rows. */
export function alignProfileSeries(data: ProfileSeries): ProfileDatum[] {
  const n = Math.min(data.x.length, data.observed.length, data.calculated.length, data.residual.length);
  const points: ProfileDatum[] = [];
  for (let index = 0; index < n; index++) {
    const x = data.x[index];
    const observed = data.observed[index];
    const calculated = data.calculated[index];
    const residual = data.residual[index];
    if (![x, observed, calculated, residual].every(Number.isFinite)) continue;
    points.push({ x, observed, calculated, residual });
  }
  return points;
}

/**
 * Transform learning-rate sweep samples into raw and loss/min-loss curves,
 * marking the trial nearest to the selected learning rate.
 */
export function normaliseLrSweep(
  data: LearningRateResult,
  selectedLr?: number | null,
): NormalisedLrSweep {
  const pairs = data.trial_values
    .map((learningRate, index) => ({ learningRate, loss: data.losses[index] }))
    .filter((pair) => Number.isFinite(pair.learningRate) && pair.learningRate > 0 && Number.isFinite(pair.loss))
    .sort((a, b) => a.learningRate - b.learningRate);
  if (pairs.length === 0) {
    return { points: [], minLoss: null, selectedLr: null, selected: null };
  }
  const minLoss = minOf(pairs.map((pair) => pair.loss));
  const scale = Math.abs(minLoss) > Number.EPSILON ? minLoss : 1;
  const target = selectedLr ?? data.learning_rate ?? null;
  let selectedIndex = -1;
  if (target != null && Number.isFinite(target)) {
    let bestDistance = Infinity;
    pairs.forEach((pair, index) => {
      const distance = Math.abs(pair.learningRate - target);
      if (distance < bestDistance) {
        bestDistance = distance;
        selectedIndex = index;
      }
    });
  }
  const points: LrSweepPoint[] = pairs.map((pair, index) => ({
    learningRate: pair.learningRate,
    loss: pair.loss,
    normalised: pair.loss / scale,
    selected: index === selectedIndex,
  }));
  return {
    points,
    minLoss,
    selectedLr: target != null && Number.isFinite(target) ? target : null,
    selected: selectedIndex >= 0 ? points[selectedIndex] : null,
  };
}

function escapeHtml(value: unknown): string {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/** Resolve CSS custom properties passed as series colours into canvas-safe colours. */
function resolveCssColor(color: string): string {
  if (!color || !color.startsWith('var(')) return color;
  if (typeof window === 'undefined' || typeof document === 'undefined') return color;
  const match = color.match(/^var\((--[^,\)]+)\)/);
  if (!match) return color;
  const resolved = window.getComputedStyle(document.documentElement).getPropertyValue(match[1]).trim();
  return resolved || color;
}

function tooltipBase(palette: ChartPalette) {
  return {
    backgroundColor: palette.surface,
    borderColor: palette.border,
    borderWidth: 1,
    padding: [6, 8],
    confine: true,
    textStyle: { color: palette.text, fontSize: 11, fontFamily: 'IBM Plex Mono, SFMono-Regular, Consolas, monospace' },
    extraCssText: 'box-shadow: 0 8px 22px rgba(15, 23, 42, 0.18); border-radius: 6px;',
  };
}

function tooltipRow(color: string, label: string, value: string): string {
  return `<div class="chart-echart-row"><span class="chart-echart-dot" style="background:${color}"></span><span>${escapeHtml(label)}</span><span class="chart-echart-value">${escapeHtml(value)}</span></div>`;
}

function tooltipHtml(title: string, rows: string[]): string {
  return `<div class="chart-echart-tip"><div class="chart-echart-title">${escapeHtml(title)}</div>${rows.join('')}</div>`;
}

function axisLabelStyle(palette: ChartPalette) {
  return {
    color: palette.textMuted,
    fontSize: 10.5,
    fontFamily: 'IBM Plex Mono, SFMono-Regular, Consolas, monospace',
  };
}

function axisLineStyle(palette: ChartPalette) {
  return {
    axisLine: { lineStyle: { color: palette.axis } },
    axisTick: { lineStyle: { color: palette.axis } },
  };
}

function minOf(values: Iterable<number>): number {
  let result = Infinity;
  for (const value of values) if (value < result) result = value;
  return result;
}

function maxOf(values: Iterable<number>): number {
  let result = -Infinity;
  for (const value of values) if (value > result) result = value;
  return result;
}

function nearestProfilePoint<T extends { x: number }>(points: T[], xValue: number): T {
  let low = 0;
  let high = points.length - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (points[mid].x < xValue) low = mid + 1;
    else high = mid;
  }
  let best = points[low];
  if (low > 0 && Math.abs(points[low - 1].x - xValue) <= Math.abs(best.x - xValue)) {
    best = points[low - 1];
  }
  return best;
}

type ChartEventHandlers = Record<string, (params: any) => void>;

const CHART_EVENTS = ['click', 'mouseover', 'globalout', 'datazoom', 'updateAxisPointer'];
const MIN_BOX_ZOOM_PX = 8;

function useEChart(option: EChartsCoreOption, handlers: ChartEventHandlers = {}) {
  const [container, setContainer] = useState<HTMLDivElement | null>(null);
  const chartRef = useRef<EChartsType | null>(null);
  const handlersRef = useRef(handlers);
  const hasSetOptionRef = useRef(false);
  handlersRef.current = handlers;
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!container) return;
    let chart: EChartsType;
    try {
      chart = echarts.getInstanceByDom(container) ?? echarts.init(container, undefined, { renderer: 'canvas' });
    } catch {
      setFailed(true);
      return;
    }
    chartRef.current = chart;
    hasSetOptionRef.current = false;
    setFailed(false);
    setReady(true);
    for (const name of CHART_EVENTS) {
      chart.on(name, (params: any) => {
        let payload = params;
        if (name === 'datazoom') {
          // A dataZoom action dispatched with startValue/endValue emits an
          // event without percentages. Read the resulting window from the
          // chart so React zoom state stays in sync with ECharts.
          try {
            const optionZoom = chart.getOption()?.dataZoom;
            const state = Array.isArray(optionZoom) ? optionZoom[0] : null;
            if (state && typeof state.start === 'number' && typeof state.end === 'number') {
              const patch = (item: any) => ({
                ...item,
                start: typeof item?.start === 'number' ? item.start : state.start,
                end: typeof item?.end === 'number' ? item.end : state.end,
              });
              payload = Array.isArray(params?.batch)
                ? { ...params, batch: params.batch.map(patch) }
                : patch(params ?? {});
            }
          } catch {
            /* keep original payload */
          }
        }
        handlersRef.current[name]?.(payload);
      });
    }
    let frame = 0;
    let lastWidth = -1;
    let lastHeight = -1;
    const resize = () => {
      const width = container.clientWidth;
      const height = container.clientHeight;
      if (frame || (width === lastWidth && height === lastHeight)) return;
      frame = window.requestAnimationFrame(() => {
        frame = 0;
        const nextWidth = container.clientWidth;
        const nextHeight = container.clientHeight;
        if (nextWidth === lastWidth && nextHeight === lastHeight) return;
        lastWidth = nextWidth;
        lastHeight = nextHeight;
        try {
          chart.resize();
        } catch {
          /* ignore resize before layout settles */
        }
      });
    };
    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(resize);
      observer.observe(container);
    } else if (typeof window !== 'undefined') {
      window.addEventListener('resize', resize);
    }
    return () => {
      if (frame) window.cancelAnimationFrame(frame);
      observer?.disconnect();
      if (typeof window !== 'undefined') window.removeEventListener('resize', resize);
      try {
        chart.dispose();
      } catch {
        /* ignore */
      }
      chartRef.current = null;
      setReady(false);
    };
  }, [container]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!ready || !chart) return;
    let previousZoom: Array<{
      start?: number;
      end?: number;
      startValue?: number;
      endValue?: number;
    }> = [];
    // ECharts notMerge resets dataZoom windows when the option refreshes. Capture
    // the current x/y zoom windows before applying the new option and restore
    // them immediately after, including exact startValue/endValue ranges so
    // live data extending an axis does not shift the user's selected region.
    if (hasSetOptionRef.current) {
      try {
        const rawZoom = (chart as any).getOption?.()?.dataZoom;
        if (Array.isArray(rawZoom)) {
          previousZoom = rawZoom.map((item: any) => ({
            start: item?.start,
            end: item?.end,
            startValue: item?.startValue,
            endValue: item?.endValue,
          }));
        }
      } catch {
        /* ignore restoration read failures */
      }
    }
    try {
      chart.setOption(option, { notMerge: true, lazyUpdate: false });
    } catch {
      setFailed(true);
      return;
    }
    hasSetOptionRef.current = true;
    previousZoom.forEach((state, index) => {
      const action: {
        type: 'dataZoom';
        dataZoomIndex: number;
        start?: number;
        end?: number;
        startValue?: number;
        endValue?: number;
      } = {
        type: 'dataZoom',
        dataZoomIndex: index,
      };
      const isFullRange =
        typeof state.start === 'number' &&
        Number.isFinite(state.start) &&
        typeof state.end === 'number' &&
        Number.isFinite(state.end) &&
        state.start <= 0.01 &&
        state.end >= 99.99;
      if (isFullRange) {
        action.start = 0;
        action.end = 100;
      } else if (
        typeof state.startValue === 'number' &&
        Number.isFinite(state.startValue) &&
        typeof state.endValue === 'number' &&
        Number.isFinite(state.endValue)
      ) {
        action.startValue = state.startValue;
        action.endValue = state.endValue;
      } else if (
        typeof state.start === 'number' &&
        Number.isFinite(state.start) &&
        typeof state.end === 'number' &&
        Number.isFinite(state.end)
      ) {
        action.start = state.start;
        action.end = state.end;
      } else {
        return;
      }
      try {
        chart.dispatchAction(action);
      } catch {
        /* ignore restoration dispatch failures */
      }
    });
  }, [option, ready]);

  // Rectangular drag-to-zoom using Pointer Events with capture, so dragging
  // stays responsive and cannot leave an orphaned overlay if the pointer is
  // released outside the browser window.
  useEffect(() => {
    const chart = chartRef.current;
    if (!container || !ready || !chart) return;
    const surface = container.parentElement;
    const overlay = surface?.querySelector('.chart-zoom-box') as HTMLElement | null;
    const hideOverlay = () => {
      if (overlay) overlay.style.display = 'none';
    };
    const showOverlay = (left: number, top: number, width: number, height: number) => {
      if (!overlay) return;
      const maxWidth = container.clientWidth;
      const maxHeight = container.clientHeight;
      const x = Math.max(0, Math.min(left, maxWidth));
      const y = Math.max(0, Math.min(top, maxHeight));
      const w = Math.max(0, Math.min(width, maxWidth - x));
      const h = Math.max(0, Math.min(height, maxHeight - y));
      overlay.style.display = 'block';
      overlay.style.left = `${x}px`;
      overlay.style.top = `${y}px`;
      overlay.style.width = `${w}px`;
      overlay.style.height = `${h}px`;
    };

    type GridBounds = { left: number; right: number; top: number; bottom: number };
    const gridBounds = (): GridBounds | null => {
      try {
        const model: any = (chart as any).getModel?.();
        if (!model) return null;
        let left = Infinity;
        let right = -Infinity;
        let top = Infinity;
        let bottom = -Infinity;
        for (const index of [0, 1]) {
          const grid = model.getComponent?.('grid', index);
          const rect = grid?.coordinateSystem?.getRect?.();
          if (
            rect &&
            Number.isFinite(rect.x) &&
            Number.isFinite(rect.y) &&
            Number.isFinite(rect.width) &&
            Number.isFinite(rect.height)
          ) {
            left = Math.min(left, rect.x);
            right = Math.max(right, rect.x + rect.width);
            top = Math.min(top, rect.y);
            bottom = Math.max(bottom, rect.y + rect.height);
          }
        }
        return Number.isFinite(left) && Number.isFinite(right) ? { left, right, top, bottom } : null;
      } catch {
        return null;
      }
    };
    const insideGrid = (x: number, y: number): number => {
      if (typeof (chart as any).containPixel === 'function') {
        for (const index of [0, 1]) {
          try {
            if ((chart as any).containPixel({ gridIndex: index }, [x, y])) return index;
          } catch {
            /* try next grid */
          }
        }
        return -1;
      }
      return 0;
    };
    const localPoint = (event: { clientX: number; clientY: number }) => {
      const rect = container.getBoundingClientRect();
      return { x: event.clientX - rect.left, y: event.clientY - rect.top };
    };
    const clampPoint = (x: number, y: number, bounds: GridBounds | null) => {
      if (!bounds) return { x, y };
      return {
        x: Math.max(bounds.left, Math.min(x, bounds.right)),
        y: Math.max(bounds.top, Math.min(y, bounds.bottom)),
      };
    };

    let drag: {
      pointerId: number;
      startX: number;
      startY: number;
      lastX: number;
      lastY: number;
      moved: boolean;
      gridIndex: number;
      bounds: GridBounds | null;
    } | null = null;
    let swallowClick: ((event: MouseEvent) => void) | null = null;
    let swallowTimer: number | null = null;

    const releasePointer = (pointerId: number) => {
      try {
        if (typeof container.releasePointerCapture === 'function') {
          container.releasePointerCapture(pointerId);
        }
      } catch {
        /* ignore */
      }
    };

    const endDrag = (pointerId: number, commit: boolean) => {
      if (!drag || drag.pointerId !== pointerId) return;
      const current = drag;
      drag = null;
      hideOverlay();
      releasePointer(pointerId);
      if (!commit || !current.moved) return;
      if (Math.abs(current.lastX - current.startX) < MIN_BOX_ZOOM_PX) return;
      const startX = Math.min(current.startX, current.lastX);
      const endX = Math.max(current.startX, current.lastX);
      const convert = (pixel: number): number => {
        try {
          const converted = chart.convertFromPixel({ xAxisIndex: current.gridIndex }, pixel);
          if (typeof converted === 'number' && Number.isFinite(converted)) return converted;
          if (Array.isArray(converted) && Number.isFinite(Number(converted[0]))) return Number(converted[0]);
        } catch {
          /* ignore conversions outside the grid */
        }
        return Number.NaN;
      };
      let startValue = convert(startX);
      let endValue = convert(endX);
      if (!Number.isFinite(startValue) || !Number.isFinite(endValue)) {
        try {
          const fallbackStart = chart.convertFromPixel({ xAxisIndex: 0 }, startX);
          const fallbackEnd = chart.convertFromPixel({ xAxisIndex: 0 }, endX);
          if (typeof fallbackStart === 'number') startValue = fallbackStart;
          else if (Array.isArray(fallbackStart)) startValue = Number(fallbackStart[0]);
          if (typeof fallbackEnd === 'number') endValue = fallbackEnd;
          else if (Array.isArray(fallbackEnd)) endValue = Number(fallbackEnd[0]);
        } catch {
          /* ignore */
        }
      }
      if (!Number.isFinite(startValue) || !Number.isFinite(endValue) || startValue === endValue) return;
      try {
        chart.dispatchAction({
          type: 'dataZoom',
          dataZoomIndex: 0,
          startValue: Math.min(startValue, endValue),
          endValue: Math.max(startValue, endValue),
        });
      } catch {
        return;
      }
      // If the chart exposes a y-axis dataZoom for this grid, zoom y too.
      try {
        const rawZoom = (chart as any).getOption?.()?.dataZoom;
        const zoomList: any[] = Array.isArray(rawZoom) ? rawZoom : [];
        const yAxisIndex = current.gridIndex;
        const yZoomIndex = zoomList.findIndex((item) => {
          const yAxes = item?.yAxisIndex;
          return Array.isArray(yAxes) ? yAxes.includes(yAxisIndex) : yAxes === yAxisIndex;
        });
        if (yZoomIndex >= 0) {
          const convertY = (pixel: number): number => {
            try {
              const value = chart.convertFromPixel({ yAxisIndex }, pixel);
              if (typeof value === 'number' && Number.isFinite(value)) return value;
              if (Array.isArray(value) && Number.isFinite(Number(value[0]))) return Number(value[0]);
            } catch {
              /* ignore */
            }
            return Number.NaN;
          };
          const yStart = convertY(Math.min(current.startY, current.lastY));
          const yEnd = convertY(Math.max(current.startY, current.lastY));
          if (Number.isFinite(yStart) && Number.isFinite(yEnd) && yStart !== yEnd) {
            chart.dispatchAction({
              type: 'dataZoom',
              dataZoomIndex: yZoomIndex,
              startValue: Math.min(yStart, yEnd),
              endValue: Math.max(yStart, yEnd),
            });
          }
        }
      } catch {
        /* ignore y zoom failures */
      }
      if (swallowClick) container.removeEventListener('click', swallowClick, true);
      swallowClick = (clickEvent: MouseEvent) => {
        clickEvent.stopPropagation();
        clickEvent.preventDefault();
      };
      container.addEventListener('click', swallowClick, true);
      if (swallowTimer != null) window.clearTimeout(swallowTimer);
      swallowTimer = window.setTimeout(() => {
        swallowTimer = null;
        if (swallowClick) {
          container.removeEventListener('click', swallowClick, true);
          swallowClick = null;
        }
      }, 0);
    };

    const onPointerDown = (event: PointerEvent) => {
      if (event.button !== 0 || event.isPrimary === false || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) {
        return;
      }
      const { x, y } = localPoint(event);
      if (x < 0 || y < 0) return;
      if (container.clientWidth > 0 && x > container.clientWidth) return;
      if (container.clientHeight > 0 && y > container.clientHeight) return;
      const gridIndex = insideGrid(x, y);
      if (gridIndex < 0) return;
      event.stopPropagation();
      try {
        chart.dispatchAction({ type: 'hideTip' });
      } catch {
        /* ignore */
      }
      const bounds = gridBounds();
      const start = clampPoint(x, y, bounds);
      drag = {
        pointerId: event.pointerId,
        startX: start.x,
        startY: start.y,
        lastX: start.x,
        lastY: start.y,
        moved: false,
        gridIndex,
        bounds,
      };
      try {
        if (typeof container.setPointerCapture === 'function') container.setPointerCapture(event.pointerId);
      } catch {
        /* ignore */
      }
    };

    const onPointerMove = (event: PointerEvent) => {
      if (!drag || event.pointerId !== drag.pointerId) return;
      event.preventDefault();
      event.stopPropagation();
      const raw = localPoint(event);
      const point = clampPoint(raw.x, raw.y, drag.bounds);
      drag.lastX = point.x;
      drag.lastY = point.y;
      const width = Math.abs(point.x - drag.startX);
      const height = Math.abs(point.y - drag.startY);
      if (width >= MIN_BOX_ZOOM_PX || height >= MIN_BOX_ZOOM_PX) drag.moved = true;
      showOverlay(Math.min(drag.startX, point.x), Math.min(drag.startY, point.y), width, height);
    };

    const onPointerUp = (event: PointerEvent) => {
      if (!drag || event.pointerId !== drag.pointerId) return;
      const raw = localPoint(event);
      const point = clampPoint(raw.x, raw.y, drag.bounds);
      drag.lastX = point.x;
      drag.lastY = point.y;
      const moved = drag.moved;
      if (moved) {
        event.preventDefault();
        event.stopPropagation();
      }
      endDrag(event.pointerId, true);
    };

    const onPointerCancel = (event: PointerEvent) => {
      if (!drag || event.pointerId !== drag.pointerId) return;
      endDrag(event.pointerId, false);
    };
    const cancelDrag = () => {
      if (!drag) return;
      endDrag(drag.pointerId, false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') cancelDrag();
    };
    const swallowMouseDuringDrag = (event: MouseEvent) => {
      if (!drag) return;
      event.preventDefault();
      event.stopPropagation();
    };
    const onDoubleClick = (event: MouseEvent) => {
      event.preventDefault();
      event.stopPropagation();
      cancelDrag();
      try {
        const rawZoom = (chart as any).getOption?.()?.dataZoom;
        const count = Array.isArray(rawZoom) && rawZoom.length > 0 ? rawZoom.length : 1;
        for (let index = 0; index < count; index += 1) {
          chart.dispatchAction({ type: 'dataZoom', dataZoomIndex: index, start: 0, end: 100 });
        }
      } catch {
        /* ignore */
      }
    };

    container.addEventListener('pointerdown', onPointerDown, true);
    container.addEventListener('pointermove', onPointerMove, true);
    container.addEventListener('pointerup', onPointerUp, true);
    container.addEventListener('pointercancel', onPointerCancel, true);
    container.addEventListener('lostpointercapture', onPointerCancel as EventListener);
    container.addEventListener('dblclick', onDoubleClick, true);
    container.addEventListener('mousedown', swallowMouseDuringDrag, true);
    container.addEventListener('mousemove', swallowMouseDuringDrag, true);
    window.addEventListener('blur', cancelDrag);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      container.removeEventListener('pointerdown', onPointerDown, true);
      container.removeEventListener('pointermove', onPointerMove, true);
      container.removeEventListener('pointerup', onPointerUp, true);
      container.removeEventListener('pointercancel', onPointerCancel, true);
      container.removeEventListener('lostpointercapture', onPointerCancel as EventListener);
      container.removeEventListener('dblclick', onDoubleClick, true);
      container.removeEventListener('mousedown', swallowMouseDuringDrag, true);
      container.removeEventListener('mousemove', swallowMouseDuringDrag, true);
      window.removeEventListener('blur', cancelDrag);
      window.removeEventListener('keydown', onKeyDown);
      if (swallowTimer != null) window.clearTimeout(swallowTimer);
      if (swallowClick) container.removeEventListener('click', swallowClick, true);
      if (drag) releasePointer(drag.pointerId);
      drag = null;
      hideOverlay();
    };
  }, [container, ready]);

  const resetZoom = useCallback(() => {
    const chart = chartRef.current;
    if (!chart) return;
    try {
      const rawZoom = (chart as any).getOption?.()?.dataZoom;
      const count = Array.isArray(rawZoom) && rawZoom.length > 0 ? rawZoom.length : 1;
      for (let index = 0; index < count; index += 1) {
        chart.dispatchAction({ type: 'dataZoom', dataZoomIndex: index, start: 0, end: 100 });
      }
    } catch {
      /* ignore */
    }
  }, []);

  return { containerRef: setContainer, chartRef, ready, failed, resetZoom };
}

function useChartZoom() {
  const zoomRef = useRef({ start: 0, end: 100 });
  const [zoomed, setZoomed] = useState(false);
  const onDataZoom = useCallback((params: any) => {
    const payload = Array.isArray(params?.batch) ? params.batch[0] : params;
    if (typeof payload?.start !== 'number' && typeof payload?.end !== 'number') {
      if (payload?.startValue != null || payload?.endValue != null) setZoomed(true);
      return;
    }
    const start = typeof payload?.start === 'number' ? payload.start : zoomRef.current.start;
    const end = typeof payload?.end === 'number' ? payload.end : zoomRef.current.end;
    zoomRef.current = { start, end };
    setZoomed(start > 0.01 || end < 99.99);
  }, []);
  const resetZoomState = useCallback(() => {
    zoomRef.current = { start: 0, end: 100 };
    setZoomed(false);
  }, []);
  return { zoom: zoomRef.current, zoomed, onDataZoom, resetZoomState };
}

function ChartSurface({
  containerRef,
  height,
  ariaLabel,
  failed,
  fallback,
  hidden = false,
}: {
  containerRef: (node: HTMLDivElement | null) => void;
  height: number;
  ariaLabel: string;
  failed: boolean;
  fallback: ReactNode;
  hidden?: boolean;
}) {
  if (hidden) {
    return (
      <div className="chart-empty" style={{ height }} role="img" aria-label={ariaLabel}>
        Waiting for data to plot.
      </div>
    );
  }
  return (
    <div className="chart-surface" style={{ height }}>
      <div
        ref={containerRef}
        className="chart-canvas"
        style={{ height, display: failed ? 'none' : undefined }}
        role="img"
        aria-label={ariaLabel}
      />
      <div className="chart-zoom-box" aria-hidden="true" />
      {failed && (
        <div className="chart-fallback" role="img" aria-label={ariaLabel}>
          {fallback}
        </div>
      )}
    </div>
  );
}

export function buildLineOption({
  series,
  markers,
  xLabel,
  yLabel,
  logY,
  selectedX,
  palette,
  zoom,
}: {
  series: LineSeries[];
  markers: { x: number; label?: string; color?: string; dashed?: boolean }[];
  xLabel: string;
  yLabel: string;
  logY: boolean;
  selectedX?: number | null;
  palette: ChartPalette;
  zoom: { start: number; end: number };
}): EChartsCoreOption {
  const finiteSeries = series.map((item) => ({
    ...item,
    points: item.points.filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y)),
  }));
  const allPoints = finiteSeries.flatMap((item) => item.points);
  if (allPoints.length === 0) return {};
  let xMin = minOf(allPoints.map((point) => point.x));
  let xMax = maxOf(allPoints.map((point) => point.x));
  if (xMin === xMax) {
    xMin -= 0.5;
    xMax += 0.5;
  }
  const positiveYs = allPoints.map((point) => point.y).filter((value) => value > 0);
  const effectiveLogY = logY && positiveYs.length > 0;
  const markLineData: any[] = [];
  for (const marker of markers) {
    markLineData.push({
      xAxis: marker.x,
      lineStyle: {
        color: marker.color ?? palette.marker,
        width: 1.2,
        type: marker.dashed === false ? 'solid' : 'dashed',
        opacity: 0.75,
      },
      label: marker.label
        ? {
            show: true,
            formatter: marker.label,
            color: palette.marker,
            fontSize: 10,
            fontWeight: 600,
            position: 'insideEndTop',
          }
        : { show: false },
    });
  }
  if (selectedX != null && selectedX >= xMin && selectedX <= xMax) {
    markLineData.push({
      xAxis: selectedX,
      lineStyle: { color: palette.primary, width: 1.6, type: 'dashed' },
      label: { show: false },
    });
  }
  const chartSeries = finiteSeries.map((item, index) => {
    const points = item.points.filter((point) => !effectiveLogY || point.y > 0);
    const seriesOption: any = {
      name: item.name,
      type: 'line',
      data: points.map((point) => [point.x, point.y]),
      showSymbol: points.length <= 40,
      symbol: 'circle',
      symbolSize: 5,
      lineStyle: { color: item.color, width: 2.2, type: item.dashed ? 'dashed' : 'solid' },
      sampling: 'lttb',
      samplingThreshold: 500,
      itemStyle: { color: item.color },
      emphasis: { focus: 'series' },
      animation: false,
    };
    if (item.area) {
      seriesOption.areaStyle = { color: item.color, opacity: 0.08 };
    }
    if (index === 0 && markLineData.length > 0) {
      seriesOption.markLine = {
        silent: true,
        symbol: 'none',
        data: markLineData,
      };
    }
    return seriesOption;
  });
  return {
    animation: false,
    grid: { left: 64, right: 22, top: 20, bottom: 46 },
    tooltip: {
      ...tooltipBase(palette),
      trigger: 'axis',
      axisPointer: { type: 'line', lineStyle: { color: palette.textMuted, width: 1, type: 'dashed' } },
      formatter: (params: any) => {
        const items = Array.isArray(params) ? params : [params];
        if (!items.length) return '';
        const first = items[0];
        const xValue = Array.isArray(first.value) ? Number(first.value[0]) : Number(first.axisValue);
        const rows = items.map((item: any) => {
          const itemSeries = finiteSeries.find((entry) => entry.name === item.seriesName);
          const yValue = Array.isArray(item.value) ? Number(item.value[1]) : Number(item.value);
          return tooltipRow(itemSeries?.color ?? palette.observed, item.seriesName ?? '', fmtMetric(yValue));
        });
        return tooltipHtml(`x ${fmtTick(xValue)}`, rows);
      },
    },
    xAxis: {
      type: 'value',
      min: xMin,
      max: xMax,
      name: xLabel,
      nameLocation: 'middle',
      nameGap: 28,
      nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
      ...axisLineStyle(palette),
      axisLabel: { ...axisLabelStyle(palette), formatter: (value: number) => fmtTick(value), hideOverlap: true },
      splitLine: { show: true, lineStyle: { color: palette.grid } },
    },
    yAxis: {
      type: effectiveLogY ? 'log' : 'value',
      logBase: 10,
      name: yLabel,
      nameLocation: 'middle',
      nameRotate: 90,
      nameGap: 44,
      nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
      ...axisLineStyle(palette),
      axisLabel: { ...axisLabelStyle(palette), formatter: (value: number) => fmtTick(value), hideOverlap: true },
      splitLine: { show: true, lineStyle: { color: palette.grid } },
    },
    dataZoom: [
      {
        type: 'inside',
        xAxisIndex: 0,
        start: zoom.start,
        end: zoom.end,
        filterMode: 'none',
        zoomOnMouseWheel: 'ctrl',
        moveOnMouseMove: 'shift',
        moveOnMouseWheel: false,
      },
      {
        type: 'inside',
        yAxisIndex: 0,
        start: 0,
        end: 100,
        filterMode: 'none',
        zoomOnMouseWheel: false,
        moveOnMouseMove: false,
      },
    ],
    series: chartSeries,
  };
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
  const palette = useChartPalette();
  const { zoom, zoomed, onDataZoom, resetZoomState } = useChartZoom();
  const hasData = series.some((item) =>
    item.points.some((point) => Number.isFinite(point.x) && Number.isFinite(point.y)),
  );
  const resolvedSeries = useMemo(
    () => series.map((item) => ({ ...item, color: resolveCssColor(item.color) })),
    [series, palette],
  );
  const resolvedMarkers = useMemo(
    () => markers.map((marker) => ({ ...marker, color: marker.color ? resolveCssColor(marker.color) : marker.color })),
    [markers, palette],
  );
  const option = useMemo(
    () =>
      buildLineOption({
        series: resolvedSeries,
        markers: resolvedMarkers,
        xLabel,
        yLabel,
        logY,
        selectedX,
        palette,
        zoom: { start: zoom.start, end: zoom.end },
      }),
    // `zoomed` changes when reset restores the zoom window; datazoom itself updates the ref only.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [resolvedSeries, resolvedMarkers, xLabel, yLabel, logY, selectedX, palette],
  );
  const handlers = useMemo<ChartEventHandlers>(() => ({ datazoom: onDataZoom }), [onDataZoom]);
  const { containerRef, chartRef, ready, failed, resetZoom } = useEChart(option, handlers);

  const selectTimerRef = useRef<number | null>(null);
  useEffect(() => {
    if (!ready || !onSelectX) return;
    const chart = chartRef.current;
    if (!chart) return;
    const primary = series[0];
    if (!primary || primary.points.length === 0) return;
    const points = primary.points.filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
    if (points.length === 0) return;
    const zr = chart.getZr();
    const cancelSelect = () => {
      if (selectTimerRef.current != null) {
        window.clearTimeout(selectTimerRef.current);
        selectTimerRef.current = null;
      }
    };
    const handleClick = (event: any) => {
      const detail = Number(event?.event?.detail ?? event?.detail ?? 1);
      if (detail > 1) {
        cancelSelect();
        return;
      }
      let xValue: number | null = null;
      try {
        if (!chart.containPixel({ gridIndex: 0 }, [event.offsetX, event.offsetY])) return;
        const converted = chart.convertFromPixel({ xAxisIndex: 0 }, event.offsetX);
        if (typeof converted === 'number' && Number.isFinite(converted)) xValue = converted;
        else if (Array.isArray(converted) && Number.isFinite(Number(converted[0]))) xValue = Number(converted[0]);
      } catch {
        return;
      }
      if (xValue == null) return;
      const nearest = nearestProfilePoint(points, xValue);
      // Defer selection so a double-click can cancel it before it switches
      // iteration views.
      cancelSelect();
      selectTimerRef.current = window.setTimeout(() => {
        selectTimerRef.current = null;
        onSelectX(nearest.x);
      }, 220);
    };
    const handleDblClick = () => cancelSelect();
    zr.on('click', handleClick);
    zr.on('dblclick', handleDblClick);
    return () => {
      cancelSelect();
      try {
        zr.off('click', handleClick);
        zr.off('dblclick', handleDblClick);
      } catch {
        /* ignore */
      }
    };
  }, [ready, onSelectX, series, chartRef]);

  const fallbackSummary =
    series
      .map((item) => `${item.name}: ${item.points.length} point${item.points.length === 1 ? '' : 's'}`)
      .join(' · ') || 'No chart data.';

  return (
    <div className="chart-wrap">
      {(showLegend || zoomed) && (
        <div className="chart-toolbar">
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
              {markers.some((marker) => marker.label) && (
                <span className="legend-item">
                  <span className="legend-swatch legend-swatch-marker" /> Event
                </span>
              )}
            </div>
          )}
          {zoomed && (
            <div className="chart-controls">
              <button
                type="button"
                className="chart-btn"
                onClick={() => {
                  resetZoomState();
                  resetZoom();
                }}
              >
                Reset zoom
              </button>
            </div>
          )}
        </div>
      )}
      <ChartSurface
        containerRef={containerRef}
        height={height}
        ariaLabel={ariaLabel}
        failed={failed}
        fallback={<p>{fallbackSummary}</p>}
        hidden={!hasData}
      />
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
  const min = minOf(values);
  const max = maxOf(values);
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

export function buildSwarmDensityOption({
  data,
  logScale = false,
  palette,
  zoom,
}: {
  data: SwarmSeries;
  logScale?: boolean;
  palette: ChartPalette;
  zoom: { start: number; end: number };
}): EChartsCoreOption {
  const density = data.density;
  if (!density || !density.x?.length || !density.per_swarm?.length) return {};
  const xValues = density.x;
  if (!xValues.every((value) => Number.isFinite(value) && value > 0)) return {};
  const paletteColors = [
    palette.observed,
    palette.calculated,
    palette.residual,
    palette.marker,
    palette.primary,
  ];
  const colorFor = (swarmIndex: number) => {
    if (swarmIndex < paletteColors.length) return paletteColors[swarmIndex];
    const hue = Math.round((swarmIndex * 137.508) % 360);
    return `hsl(${hue} 62% 48%)`;
  };
  const aggregate = density.per_swarm.length > 8;
  const fallbackTotals = xValues.map((_, pointIndex) =>
    density.per_swarm.reduce((sum, curve) => sum + (curve[pointIndex] ?? 0), 0),
  );
  const totals = density.totals?.length === xValues.length ? density.totals : fallbackTotals;
  const aggregateAllowed = aggregate && totals.length === xValues.length;
  const curves = aggregateAllowed ? [totals] : density.per_swarm;
  const coordinate = (value: number) => (logScale ? Math.log10(Math.max(value, 1e-12)) : value);
  const xCoords = xValues.map(coordinate);
  let xMin: number;
  let xMax: number;
  let tickValues: number[];
  let xFormatter: (value: number) => string;
  if (logScale) {
    const logAxis = buildLogAxis(minOf(xValues), maxOf(xValues), 5);
    xMin = logAxis.low;
    xMax = logAxis.high;
    tickValues = logAxis.ticks.map((tick) => tick.position);
    xFormatter = (value) => fmtTick(Math.pow(10, value));
  } else {
    const min = minOf(xValues);
    const max = maxOf(xValues);
    const pad = max > min ? (max - min) * 0.03 : Math.max(Math.abs(min) * 0.05, 0.5);
    xMin = Math.max(0, min - pad);
    xMax = max + pad;
    tickValues = niceTicks(xMin, xMax, 5);
    xFormatter = (value) => fmtTick(value);
  }
  const series = curves.map((curve, seriesIndex) => {
    const aggregateSeries = aggregateAllowed && seriesIndex === 0;
    const name = aggregateSeries ? 'All swarms' : `S${seriesIndex + 1}`;
    const color = aggregateSeries ? palette.observed : colorFor(seriesIndex);
    return {
      name,
      type: 'line',
      data: xCoords.map((x, pointIndex) => [x, curve[pointIndex] ?? 0]),
      showSymbol: false,
      smooth: true,
      lineStyle: { width: aggregateSeries ? 1.8 : 1.6, color },
      itemStyle: { color },
      areaStyle: aggregateSeries
        ? { color, opacity: 0.12 }
        : seriesIndex === 0
          ? { color, opacity: 0.08 }
          : undefined,
      animation: false,
    };
  });
  return {
    animation: false,
    grid: { left: 54, right: 22, top: 18, bottom: 46 },
    tooltip: {
      ...tooltipBase(palette),
      trigger: 'axis',
      formatter: (params: any) => {
        const items = Array.isArray(params) ? params : [params];
        if (!items.length) return '';
        const xValue = Array.isArray(items[0].value) ? Number(items[0].value[0]) : 0;
        const chiValue = logScale ? Math.pow(10, xValue) : xValue;
        const rows = items
          .map((item: any) => {
            const value = Array.isArray(item.value) ? Number(item.value[1]) : 0;
            if (!Number.isFinite(value) || value === 0) return '';
            return tooltipRow(item.color ?? palette.observed, `${item.seriesName} density`, fmtMetric(value, 4));
          })
          .filter(Boolean);
        if (!rows.length) return '';
        return tooltipHtml(`χ² ${fmtTick(chiValue)}`, rows);
      },
    },
    xAxis: {
      type: 'value',
      min: xMin,
      max: xMax,
      name: `Particle χ²${logScale ? ' (log scale)' : ''}`,
      nameLocation: 'middle',
      nameGap: 28,
      nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
      ...axisLineStyle(palette),
      axisTick: { show: true, customValues: tickValues },
      axisLabel: {
        ...axisLabelStyle(palette),
        customValues: tickValues,
        formatter: xFormatter,
        hideOverlap: true,
      },
      splitLine: { show: true, lineStyle: { color: palette.grid } },
    },
    yAxis: {
      type: 'value',
      name: 'Density',
      nameLocation: 'middle',
      nameRotate: 90,
      nameGap: 42,
      nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
      ...axisLineStyle(palette),
      axisLabel: { ...axisLabelStyle(palette), formatter: (value: number) => fmtTick(value), hideOverlap: true },
      splitLine: { show: true, lineStyle: { color: palette.grid } },
    },
    dataZoom: [
      {
        type: 'inside',
        xAxisIndex: 0,
        start: zoom.start,
        end: zoom.end,
        filterMode: 'none',
        zoomOnMouseWheel: 'ctrl',
        moveOnMouseMove: 'shift',
        moveOnMouseWheel: false,
      },
    ],
    series,
  };
}

export function SwarmPlot({
  data,
  logScale = false,
  onLogScaleChange,
  sortByBest = true,
  onSortByBestChange,
  view = 'strip',
  height = 300,
  maxHeight = 460,
  ariaLabel,
}: {
  data: SwarmSeries;
  logScale?: boolean;
  onLogScaleChange?: (log: boolean) => void;
  sortByBest?: boolean;
  onSortByBestChange?: (sort: boolean) => void;
  view?: 'strip' | 'density';
  height?: number;
  maxHeight?: number;
  ariaLabel?: string;
}) {
  const palette = useChartPalette();
  const [logState, setLogState] = useState(logScale);
  const [sortState, setSortState] = useState(sortByBest);
  const [hover, setHover] = useState<{ particle: number; swarm: number; chisqd: number; best: boolean } | null>(
    null,
  );
  const { zoom, zoomed, onDataZoom, resetZoomState } = useChartZoom();
  const { containerRef, ready, failed, resetZoom } = useEChart(
    useMemo(
      () =>
        view === 'density'
          ? buildSwarmDensityOption({
              data,
              logScale: logState,
              palette,
              zoom: { start: zoom.start, end: zoom.end },
            })
          : buildSwarmOption({
              data,
              logScale: logState,
              sortByBest: sortState,
              palette,
              zoom: { start: zoom.start, end: zoom.end },
            }),
      // eslint-disable-next-line react-hooks/exhaustive-deps
      [data, logState, palette, view, sortState],
    ),
    useMemo<ChartEventHandlers>(
      () => ({
        datazoom: onDataZoom,
        mouseover: (params: any) => {
          const datum = params?.data;
          if (datum && typeof datum.chisqd === 'number') {
            const next = {
              particle: datum.particle,
              swarm: datum.swarm,
              chisqd: datum.chisqd,
              best: Boolean(datum.isBest),
            };
            setHover((current) =>
              current &&
              current.particle === next.particle &&
              current.swarm === next.swarm &&
              current.chisqd === next.chisqd &&
              current.best === next.best
                ? current
                : next,
            );
          }
        },
        globalout: () => setHover(null),
      }),
      [onDataZoom],
    ),
  );

  useEffect(() => {
    setLogState(logScale);
  }, [logScale]);

  useEffect(() => {
    setSortState(sortByBest);
  }, [sortByBest]);

  useEffect(() => {
    setHover(null);
  }, [data]);

  const nSwarms = Math.max(1, data.n_swarms);
  const chartHeight = view === 'strip' ? Math.max(height, nSwarms * 24 + 80) : height;
  const scrollLimit = Math.max(height, maxHeight);
  const label = ariaLabel ?? `Swarm χ² distribution across ${nSwarms} swarms`;
  const finite = useMemo(
    () => data.points.filter((point) => Number.isFinite(point.chisqd)),
    [data.points],
  );
  const hasDensity = Boolean(view === 'density' && data.density && data.density.x?.length && data.density.per_swarm?.length);
  const densityUnavailable = view === 'density' && !hasDensity;
  const hasData = view === 'density' ? hasDensity : finite.length > 0;
  const toggleLog = () => {
    const next = !logState;
    setLogState(next);
    onLogScaleChange?.(next);
    resetZoomState();
    resetZoom();
    setHover(null);
  };
  const readout = hover
    ? `Swarm S${hover.swarm} · particle ${hover.particle + 1} · χ² ${fmtMetric(hover.chisqd, 2)}${hover.best ? ' · global best' : ''}`
    : view === 'density'
      ? `Best particle χ² ${fmtMetric(data.best_chisqd, 2)} · median ${fmtMetric(data.percentiles?.p50, 2)} · KDE density from the full particle swarm in log₁₀ χ² space; drag to box-zoom, Ctrl+scroll to zoom, Shift+drag to pan, double-click to reset.`
      : `Best particle χ² ${fmtMetric(data.best_chisqd, 2)} · median ${fmtMetric(data.percentiles?.p50, 2)} · hover or tap a point for its swarm, particle and χ²; drag to box-zoom, Ctrl+scroll to zoom, Shift+drag to pan, double-click to reset.`;
  const sampledCountLabel = data.sampled
    ? `Quantile sample: ${finite.length.toLocaleString()} representative particles of ${data.total_particles.toLocaleString()}`
    : `${data.total_particles.toLocaleString()} particles`;
  const fallbackText = `Swarm distribution: ${sampledCountLabel} across ${nSwarms} swarms. Best χ² ${fmtMetric(data.best_chisqd, 2)}, median ${fmtMetric(data.percentiles?.p50, 2)}.`;

  return (
    <div className="chart-wrap">
      <div className="chart-toolbar">
        <div className="chart-legend" aria-hidden="true">
          {view === 'strip' ? (
            <>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: palette.observed }} /> Particle χ²
              </span>
              <span className="legend-item">
                <span className="legend-swatch legend-swatch-best" /> Best particle
              </span>
            </>
          ) : (
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: palette.observed }} /> KDE density
            </span>
          )}
          <span className="legend-meta">
            {sampledCountLabel} · {nSwarms} swarms
            {logState ? ' · log scale' : ''}
          </span>
        </div>
        <div className="chart-controls">
          {view === 'strip' && (
            <button
              type="button"
              className={`chart-toggle${sortState ? ' is-on' : ''}`}
              aria-pressed={sortState}
              onClick={() => {
                const next = !sortState;
                setSortState(next);
                onSortByBestChange?.(next);
              }}
              title="Sort swarms by their best χ²"
            >
              Best first
            </button>
          )}
          <button
            type="button"
            className={`chart-toggle${logState ? ' is-on' : ''}`}
            aria-pressed={logState}
            onClick={toggleLog}
          >
            Log χ² scale
          </button>
          <button
            type="button"
            className="chart-btn"
            disabled={!zoomed}
            onClick={() => {
              resetZoomState();
              resetZoom();
            }}
          >
            Reset zoom
          </button>
        </div>
      </div>
      {densityUnavailable ? (
        <div className="chart-empty" style={{ height: chartHeight }} role="img" aria-label={label}>
          Density curves are unavailable for this saved run because it predates KDE swarm data. Switch to Strip view.
        </div>
      ) : (
        <div
          className="swarm-chart-scroll"
          style={{
            maxHeight: chartHeight > scrollLimit ? scrollLimit : undefined,
            overflowY: chartHeight > scrollLimit ? 'auto' : 'visible',
          }}
        >
          <ChartSurface
            containerRef={containerRef}
            height={chartHeight}
            ariaLabel={label}
            failed={failed}
            fallback={<p>{fallbackText}</p>}
            hidden={!hasData}
          />
        </div>
      )}
      <div className="chart-readout" aria-live="polite">
        {readout}
      </div>
    </div>
  );
}

export function buildSwarmOption({
  data,
  logScale,
  sortByBest = true,
  palette,
  zoom,
}: {
  data: SwarmSeries;
  logScale: boolean;
  sortByBest?: boolean;
  palette: ChartPalette;
  zoom: { start: number; end: number };
}): EChartsCoreOption {
  const nSwarms = Math.max(1, data.n_swarms);
  const finite = data.points.filter((point) => Number.isFinite(point.chisqd));
  if (finite.length === 0) return {};
  const positive = finite.filter((point) => point.chisqd > 0);
  const effectiveLog = logScale && positive.length > 0;
  let xMin: number;
  let xMax: number;
  let xPosition: (value: number) => number;
  let xFormatter: (value: number) => string;
  let tickValues: number[];
  if (effectiveLog) {
    const logAxis = buildLogAxis(
      minOf(positive.map((point) => point.chisqd)),
      maxOf(positive.map((point) => point.chisqd)),
      5,
    );
    xMin = logAxis.low;
    xMax = logAxis.high;
    xPosition = (value) => Math.log10(Math.max(value, 1e-12));
    xFormatter = (value) => fmtTick(Math.pow(10, value));
    tickValues = logAxis.ticks.map((tick) => tick.position);
  } else {
    const min = minOf(finite.map((point) => point.chisqd));
    const max = maxOf(finite.map((point) => point.chisqd));
    const pad = min === max ? Math.max(Math.abs(min) * 0.1, 1) : (max - min) * 0.08;
    xMin = min - pad;
    xMax = max + pad;
    xPosition = (value) => value;
    xFormatter = (value) => fmtTick(value);
    tickValues = niceTicks(xMin, xMax, 5);
  }
  const singleSwarm = nSwarms === 1;
  const collapsed = singleSwarm;
  const perSwarmBest = new Map<number, number>();
  if (Array.isArray(data.per_swarm)) {
    for (const row of data.per_swarm) {
      const value = row.best_chisqd ?? row.min;
      if (Number.isFinite(value)) perSwarmBest.set(row.swarm - 1, value);
    }
  }
  if (perSwarmBest.size === 0) {
    for (const point of finite) {
      const swarmIndex = Math.max(0, Math.min(nSwarms - 1, Math.round(point.swarm) - 1));
      const current = perSwarmBest.get(swarmIndex);
      if (current == null || point.chisqd < current) perSwarmBest.set(swarmIndex, point.chisqd);
    }
  }
  // Use one canonical best particle for the label, tooltip and row ordering.
  // Prefer the backend's global best_particle when it is present in the plotted
  // points; otherwise fall back to the minimum plotted point. This keeps the
  // label and the top row in sync even when rounded per-swarm minima tie.
  let canonicalBest = data.best_particle != null
    ? finite.find((point) => point.particle === data.best_particle)
    : undefined;
  if (!canonicalBest) {
    canonicalBest = finite.reduce<SwarmSeries['points'][number] | undefined>((best, point) => {
      if (!best) return point;
      if (point.chisqd < best.chisqd) return point;
      if (point.chisqd === best.chisqd && point.particle < best.particle) return point;
      return best;
    }, undefined);
  }
  const canonicalBestSwarm = canonicalBest
    ? Math.max(0, Math.min(nSwarms - 1, Math.round(canonicalBest.swarm) - 1))
    : -1;
  const bestValue = canonicalBest ? canonicalBest.chisqd : data.best_chisqd;
  if (canonicalBest) {
    const existing = perSwarmBest.get(canonicalBestSwarm);
    if (existing == null || canonicalBest.chisqd <= existing) {
      perSwarmBest.set(canonicalBestSwarm, canonicalBest.chisqd);
    }
  }
  const swarmOrder = Array.from({ length: nSwarms }, (_, index) => index);
  if (sortByBest) {
    // Highest y is rendered at the top, so order worst-to-best to place the
    // best sub-swarm at the top of the plot. When rounded per-swarm minima tie,
    // the canonical best swarm is explicitly placed last (top row).
    swarmOrder.sort((a, b) => {
      const aValue = perSwarmBest.get(a) ?? -Infinity;
      const bValue = perSwarmBest.get(b) ?? -Infinity;
      if (aValue !== bValue) return bValue - aValue;
      if (a === canonicalBestSwarm) return 1;
      if (b === canonicalBestSwarm) return -1;
      return a - b;
    });
  }
  const rowForSwarm = new Map<number, number>(swarmOrder.map((swarmIndex, row) => [swarmIndex, row]));
  const scatterData = finite
    .filter((point) => !effectiveLog || point.chisqd > 0)
    .map((point) => {
      const swarmIndex = Math.max(0, Math.min(nSwarms - 1, Math.round(point.swarm) - 1));
      const row = rowForSwarm.get(swarmIndex) ?? swarmIndex;
      const rawJitter = Math.sin((point.particle + 1) * 12.9898 + point.swarm * 3.17) * 0.26;
      const baseY = collapsed ? 0.5 : row;
      // Leave room above the top and below the bottom swarm so jitter is not
      // clamped onto the plot boundary.
      const yPosition = baseY + rawJitter;
      const isBest = canonicalBest != null && point.particle === canonicalBest.particle;
      return {
        value: [xPosition(point.chisqd), yPosition],
        particle: point.particle,
        swarm: point.swarm,
        chisqd: point.chisqd,
        isBest,
        symbolSize: isBest ? 10 : 5,
        itemStyle: isBest
          ? { color: palette.marker, borderColor: palette.surface, borderWidth: 1.5, opacity: 1 }
          : { color: palette.observed, opacity: 0.62 },
        label: isBest
          ? {
              show: true,
              position: 'top',
              distance: 6,
              formatter: `best ${fmtMetric(bestValue, 2)}`,
              color: palette.marker,
              fontSize: 10,
              fontWeight: 600,
            }
          : undefined,
      };
    });
  const swarmTicks = swarmOrder;
  return {
    animation: false,
    grid: { left: 54, right: 22, top: 36, bottom: 46 },
    tooltip: {
      ...tooltipBase(palette),
      trigger: 'item',
      formatter: (params: any) => {
        const datum = params?.data;
        if (!datum) return '';
        const rows = [
          tooltipRow(palette.residual, 'Sub-swarm', `S${datum.swarm}`),
          tooltipRow(palette.calculated, 'Particle', String(datum.particle + 1)),
          tooltipRow(palette.observed, 'χ²', fmtMetric(datum.chisqd, 3)),
        ];
        if (datum.isBest) rows.push(tooltipRow(palette.marker, 'Status', 'global best'));
        return tooltipHtml(`Particle ${datum.particle + 1}`, rows);
      },
    },
    xAxis: {
      type: 'value',
      min: xMin,
      max: xMax,
      name: `Particle χ²${effectiveLog ? ' (log scale)' : ''}`,
      nameLocation: 'middle',
      nameGap: 28,
      nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
      ...axisLineStyle(palette),
      axisLine: { lineStyle: { color: palette.axis, type: 'dashed' } },
      axisTick: { show: true, customValues: tickValues },
      axisLabel: {
        ...axisLabelStyle(palette),
        customValues: tickValues,
        formatter: (value: number) => xFormatter(value),
        hideOverlap: true,
      },
      splitLine: { show: true, lineStyle: { color: palette.grid } },
    },
    yAxis: {
      type: 'value',
      min: collapsed ? 0 : -0.4,
      max: collapsed ? 1 : nSwarms - 0.6,
      interval: collapsed ? 0.5 : 1,
      ...axisLineStyle(palette),
      axisTick: { show: false, customValues: collapsed ? [0.5] : swarmTicks },
      axisLabel: {
        ...axisLabelStyle(palette),
        customValues: collapsed ? [0.5] : swarmTicks,
        formatter: (value: number) => {
          if (collapsed) {
            if (Math.abs(value - 0.5) > 1e-6) return '';
            return 'S1';
          }
          if (!Number.isInteger(value) || value < 0 || value >= nSwarms) return '';
          const swarmIndex = swarmOrder[value] ?? value;
          return `S${swarmIndex + 1}`;
        },
      },
      splitLine: { show: true, lineStyle: { color: palette.grid, type: 'dashed' } },
    },
    dataZoom: [
      {
        type: 'inside',
        xAxisIndex: 0,
        start: zoom.start,
        end: zoom.end,
        filterMode: 'none',
        zoomOnMouseWheel: 'ctrl',
        moveOnMouseMove: 'shift',
        moveOnMouseWheel: false,
      },
      {
        type: 'inside',
        yAxisIndex: 0,
        start: 0,
        end: 100,
        filterMode: 'none',
        zoomOnMouseWheel: false,
        moveOnMouseMove: false,
      },
    ],
    series: [
      {
        name: 'Particle χ²',
        type: 'scatter',
        data: scatterData,
        symbol: 'circle',
        emphasis: { scale: 1.6 },
        progressive: 400,
        progressiveThreshold: 3000,
        animation: false,
      },
    ],
  };
}

export function buildProfileOption({
  data,
  palette,
  visibility,
  height,
  zoom,
}: {
  data: ProfileSeries;
  palette: ChartPalette;
  visibility: { observed: boolean; calculated: boolean; residual: boolean };
  height: number;
  zoom: { start: number; end: number };
}): EChartsCoreOption {
  const points = alignProfileSeries(data);
  if (points.length === 0) return {};
  const xs = points.map((point) => point.x);
  const xMin = minOf(xs);
  const xMax = maxOf(xs);
  const topValues = points.flatMap((point) => [point.observed, point.calculated]);
  let yMin = minOf(topValues);
  let yMax = maxOf(topValues);
  const yPad = yMax === yMin ? Math.max(Math.abs(yMin) * 0.05, 1) : (yMax - yMin) * 0.08;
  yMin -= yPad;
  yMax += yPad;
  const maxResidual = Math.max(maxOf(points.map((point) => Math.abs(point.residual))), 1e-6);
  const residualLimit = maxResidual * 1.1;
  const marginTop = 18;
  const marginBottom = 38;
  const plotTotal = height - marginTop - marginBottom;
  const gap = 26;
  const topHeight = Math.max(90, Math.round((plotTotal - gap) * 0.68));
  const bottomHeight = Math.max(50, plotTotal - gap - topHeight);
  const bottomTop = marginTop + topHeight + gap;
  const axisName = data.x_label || '2θ (°)';
  const nearestPoint = (xValue: number) => nearestProfilePoint(points, xValue);
  const series: any[] = [
    {
      name: 'Observed',
      type: 'line',
      xAxisIndex: 0,
      yAxisIndex: 0,
      data: visibility.observed ? points.map((point) => [point.x, point.observed]) : [],
      showSymbol: false,
      lineStyle: { color: palette.observed, width: 1.6 },
      itemStyle: { color: palette.observed },
      sampling: 'lttb',
      samplingThreshold: 500,
      animation: false,
      z: 3,
    },
    {
      name: 'Calculated',
      type: 'line',
      xAxisIndex: 0,
      yAxisIndex: 0,
      data: visibility.calculated ? points.map((point) => [point.x, point.calculated]) : [],
      showSymbol: false,
      lineStyle: { color: palette.calculated, width: 1.4, type: 'dashed' },
      itemStyle: { color: palette.calculated },
      sampling: 'lttb',
      samplingThreshold: 500,
      animation: false,
      z: 2,
    },
    {
      name: 'Residual ΔI/σ',
      type: 'line',
      xAxisIndex: 1,
      yAxisIndex: 1,
      data: visibility.residual ? points.map((point) => [point.x, point.residual]) : [],
      showSymbol: false,
      lineStyle: { color: palette.residual, width: 1.2 },
      itemStyle: { color: palette.residual },
      areaStyle: { color: palette.residual, opacity: 0.1 },
      sampling: 'lttb',
      samplingThreshold: 500,
      animation: false,
      z: 2,
    },
  ];
  const xAxisBase = {
    type: 'value' as const,
    min: xMin,
    max: xMax,
    ...axisLineStyle(palette),
    axisLabel: { ...axisLabelStyle(palette), formatter: (value: number) => fmtTick(value), hideOverlap: true },
    axisPointer: { show: true, lineStyle: { color: palette.textMuted, width: 1, type: 'dashed' } },
  };
  return {
    animation: false,
    axisPointer: {
      link: [{ xAxisIndex: 'all' }],
      lineStyle: { color: palette.textMuted, width: 1, type: 'dashed' },
    },
    grid: [
      { left: 64, right: 22, top: marginTop, height: topHeight },
      { left: 64, right: 22, top: bottomTop, height: bottomHeight },
    ],
    tooltip: {
      ...tooltipBase(palette),
      trigger: 'axis',
      axisPointer: { type: 'line', lineStyle: { color: palette.textMuted, width: 1, type: 'dashed' } },
      formatter: (params: any) => {
        const items = Array.isArray(params) ? params : [params];
        const first = items[0];
        if (!first) return '';
        const raw = first.axisValue ?? (Array.isArray(first.value) ? first.value[0] : undefined);
        const xValue = Number(raw);
        if (!Number.isFinite(xValue)) return '';
        const point = nearestPoint(xValue);
        const rows = [
          tooltipRow(palette.observed, 'Observed', fmtMetric(point.observed, 2)),
          tooltipRow(palette.calculated, 'Calculated', fmtMetric(point.calculated, 2)),
          tooltipRow(palette.residual, 'Residual ΔI/σ', fmtMetric(point.residual, 2)),
        ];
        return tooltipHtml(`${axisName} ${fmtMetric(point.x, 3)}`, rows);
      },
    },
    xAxis: [
      { ...xAxisBase, gridIndex: 0, axisLabel: { show: false }, splitLine: { show: true, lineStyle: { color: palette.grid } } },
      {
        ...xAxisBase,
        gridIndex: 1,
        name: axisName,
        nameLocation: 'middle',
        nameGap: 26,
        nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
        splitLine: { show: true, lineStyle: { color: palette.grid } },
      },
    ],
    yAxis: [
      {
        type: 'value',
        gridIndex: 0,
        min: yMin,
        max: yMax,
        name: 'Intensity',
        nameLocation: 'middle',
        nameRotate: 90,
        nameGap: 46,
        nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
        ...axisLineStyle(palette),
        axisLabel: { ...axisLabelStyle(palette), formatter: (value: number) => fmtTick(value), hideOverlap: true },
        splitLine: { show: true, lineStyle: { color: palette.grid } },
      },
      {
        type: 'value',
        gridIndex: 1,
        min: -residualLimit,
        max: residualLimit,
        interval: residualLimit,
        name: 'ΔI/σ',
        nameLocation: 'middle',
        nameRotate: 90,
        nameGap: 42,
        nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
        ...axisLineStyle(palette),
        axisLabel: { ...axisLabelStyle(palette), formatter: (value: number) => fmtTick(value), hideOverlap: true },
        splitLine: { show: true, lineStyle: { color: palette.grid } },
      },
    ],
    dataZoom: [
      {
        type: 'inside',
        xAxisIndex: [0, 1],
        start: zoom.start,
        end: zoom.end,
        filterMode: 'none',
        zoomOnMouseWheel: 'ctrl',
        moveOnMouseMove: 'shift',
        moveOnMouseWheel: false,
      },
      {
        type: 'inside',
        yAxisIndex: 0,
        start: 0,
        end: 100,
        filterMode: 'none',
        zoomOnMouseWheel: false,
        moveOnMouseMove: false,
      },
      {
        type: 'inside',
        yAxisIndex: 1,
        start: 0,
        end: 100,
        filterMode: 'none',
        zoomOnMouseWheel: false,
        moveOnMouseMove: false,
      },
    ],
    series,
  };
}

export function ProfileChart({
  data,
  height = 380,
  ariaLabel,
  showReadout = true,
}: {
  data: ProfileSeries;
  height?: number;
  ariaLabel?: string;
  showReadout?: boolean;
}) {
  const palette = useChartPalette();
  const [visibility, setVisibility] = useState({ observed: true, calculated: true, residual: true });
  const [cursor, setCursor] = useState<ProfileDatum | null>(null);
  const { zoom, zoomed, onDataZoom, resetZoomState } = useChartZoom();
  const points = useMemo(() => alignProfileSeries(data), [data]);
  const label = ariaLabel ?? 'Observed and calculated diffraction profile with residual';
  const axisName = data.x_label || '2θ (°)';

  const option = useMemo(
    () =>
      buildProfileOption({
        data,
        palette,
        visibility,
        height,
        zoom: { start: zoom.start, end: zoom.end },
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [data, palette, visibility, height],
  );

  const handlers = useMemo<ChartEventHandlers>(
    () => ({
      datazoom: onDataZoom,
      updateAxisPointer: (params: any) => {
        const axes: any[] = Array.isArray(params?.axesInfo) ? params.axesInfo : [];
        const info = axes.find((entry) => entry?.axisDim === 'x') ?? axes[0];
        if (!info) return;
        const raw = info.value;
        const xValue = Array.isArray(raw) ? Number(raw[0]) : Number(raw);
        if (!Number.isFinite(xValue) || points.length === 0) return;
        const nearest = nearestProfilePoint(points, xValue);
        setCursor((current) =>
          current && current.x === nearest.x && current.observed === nearest.observed ? current : nearest,
        );
      },
      globalout: () => setCursor(null),
    }),
    [onDataZoom, points],
  );

  const { containerRef, failed, resetZoom } = useEChart(option, handlers);
  useEffect(() => {
    setCursor(null);
  }, [data]);
  const hasData = points.length > 0;
  const toggleSeries = (key: keyof typeof visibility) =>
    setVisibility((current) => ({ ...current, [key]: !current[key] }));
  const readout = cursor
    ? `Cursor · ${axisName} ${fmtMetric(cursor.x, 3)} · Observed ${fmtMetric(cursor.observed, 2)} · Calculated ${fmtMetric(cursor.calculated, 2)} · Residual ${fmtMetric(cursor.residual, 2)}`
    : `Hover across the profile to read ${axisName}, observed, calculated and residual values; drag to box-zoom, Ctrl+scroll to zoom, Shift+drag to pan, double-click to reset.`;
  const fallbackText = useMemo(
    () =>
      `Profile series: ${points.length.toLocaleString()} points (${axisName}). ΔI/σ max ${fmtMetric(
        Math.max(maxOf(points.map((point) => Math.abs(point.residual))), 0),
        2,
      )}.`,
    [points, axisName],
  );

  return (
    <div className="chart-wrap">
      <div className="chart-toolbar">
        <div className="chart-legend" role="group" aria-label="Series visibility">
          <button
            type="button"
            className={`legend-toggle${visibility.observed ? '' : ' is-off'}`}
            aria-pressed={visibility.observed}
            onClick={() => toggleSeries('observed')}
          >
            <span className="legend-swatch" style={{ background: palette.observed }} /> Observed
          </button>
          <button
            type="button"
            className={`legend-toggle${visibility.calculated ? '' : ' is-off'}`}
            aria-pressed={visibility.calculated}
            onClick={() => toggleSeries('calculated')}
          >
            <span className="legend-swatch" style={{ background: palette.calculated }} /> Calculated
          </button>
          <button
            type="button"
            className={`legend-toggle${visibility.residual ? '' : ' is-off'}`}
            aria-pressed={visibility.residual}
            onClick={() => toggleSeries('residual')}
          >
            <span className="legend-swatch" style={{ background: palette.residual }} /> Residual ΔI/σ
          </button>
        </div>
        <div className="chart-controls">
          <button
            type="button"
            className="chart-btn"
            disabled={!zoomed}
            onClick={() => {
              resetZoomState();
              resetZoom();
            }}
          >
            Reset zoom
          </button>
        </div>
      </div>
      <ChartSurface
        containerRef={containerRef}
        height={height}
        ariaLabel={label}
        failed={failed}
        fallback={<p>{fallbackText}</p>}
        hidden={!hasData}
      />
      {showReadout && (
        <div className="chart-readout" aria-live="polite">
          {readout}
        </div>
      )}
    </div>
  );
}

export function buildPatternPreviewOption({
  x,
  observed,
  xLabel,
  palette,
  zoom,
}: {
  x: number[];
  observed: number[];
  xLabel: string;
  palette: ChartPalette;
  zoom: { start: number; end: number };
}): EChartsCoreOption {
  const count = Math.min(x.length, observed.length);
  const points: [number, number][] = [];
  for (let index = 0; index < count; index += 1) {
    const xv = x[index];
    const yv = observed[index];
    if (Number.isFinite(xv) && Number.isFinite(yv)) points.push([xv, yv]);
  }
  if (!points.length) return {};
  const xs = points.map((point) => point[0]);
  const ys = points.map((point) => point[1]);
  let xMin = minOf(xs);
  let xMax = maxOf(xs);
  if (xMin === xMax) {
    xMin -= 0.5;
    xMax += 0.5;
  }
  let yMin = minOf(ys);
  let yMax = maxOf(ys);
  const yPad = yMax === yMin ? Math.max(Math.abs(yMin) * 0.05, 1) : (yMax - yMin) * 0.05;
  yMin -= yPad;
  yMax += yPad;
  return {
    animation: false,
    grid: { left: 58, right: 22, top: 18, bottom: 46 },
    tooltip: { show: false },
    xAxis: {
      type: 'value',
      min: xMin,
      max: xMax,
      name: xLabel,
      nameLocation: 'middle',
      nameGap: 28,
      nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
      ...axisLineStyle(palette),
      axisLabel: { ...axisLabelStyle(palette), formatter: (value: number) => fmtTick(value), hideOverlap: true },
      splitLine: { show: true, lineStyle: { color: palette.grid } },
    },
    yAxis: {
      type: 'value',
      min: yMin,
      max: yMax,
      name: 'Observed intensity',
      nameLocation: 'middle',
      nameRotate: 90,
      nameGap: 44,
      nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
      ...axisLineStyle(palette),
      axisLabel: { ...axisLabelStyle(palette), formatter: (value: number) => fmtTick(value), hideOverlap: true },
      splitLine: { show: true, lineStyle: { color: palette.grid } },
    },
    dataZoom: [
      {
        type: 'inside',
        xAxisIndex: 0,
        start: zoom.start,
        end: zoom.end,
        filterMode: 'none',
        zoomOnMouseWheel: 'ctrl',
        moveOnMouseMove: 'shift',
        moveOnMouseWheel: false,
      },
    ],
    series: [
      {
        name: 'Observed',
        type: 'line',
        data: points,
        showSymbol: false,
        lineStyle: { color: palette.observed, width: 1.3 },
        itemStyle: { color: palette.observed },
        animation: false,
      },
    ],
  };
}

/** Observed-only PXRD pattern preview sharing the chart/zoom infrastructure. */
export function PatternPreviewChart({
  x,
  observed,
  xLabel = '2θ (°)',
  height = 300,
  ariaLabel,
}: {
  x: number[];
  observed: number[];
  xLabel?: string;
  height?: number;
  ariaLabel?: string;
}) {
  const palette = useChartPalette();
  const { zoom, zoomed, onDataZoom, resetZoomState } = useChartZoom();
  const points = useMemo(() => {
    const count = Math.min(x.length, observed.length);
    const next: { x: number; y: number }[] = [];
    for (let index = 0; index < count; index += 1) {
      if (Number.isFinite(x[index]) && Number.isFinite(observed[index])) {
        next.push({ x: x[index], y: observed[index] });
      }
    }
    return next;
  }, [x, observed]);
  const label = ariaLabel ?? `Observed PXRD pattern preview (${xLabel})`;
  const option = useMemo(
    () =>
      buildPatternPreviewOption({
        x,
        observed,
        xLabel,
        palette,
        zoom: { start: zoom.start, end: zoom.end },
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [x, observed, xLabel, palette],
  );
  const handlers = useMemo<ChartEventHandlers>(() => ({ datazoom: onDataZoom }), [onDataZoom]);
  const { containerRef, failed, resetZoom } = useEChart(option, handlers);
  useEffect(() => {
    /* keep the current zoom window while live data refreshes */
  }, [x, observed]);
  const hasData = points.length > 0;
  const readout = `Drag to box-zoom, scroll to zoom, double-click to reset. ${points.length.toLocaleString()} data points plotted.`;
  return (
    <div className="chart-wrap">
      <div className="chart-toolbar">
        <div className="chart-legend" aria-hidden="true">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: palette.observed }} /> Observed pattern
          </span>
          <span className="legend-meta">{points.length.toLocaleString()} points · no downsampling</span>
        </div>
        <div className="chart-controls">
          <button
            type="button"
            className="chart-btn"
            disabled={!zoomed}
            onClick={() => {
              resetZoomState();
              resetZoom();
            }}
          >
            Reset zoom
          </button>
        </div>
      </div>
      <ChartSurface
        containerRef={containerRef}
        height={height}
        ariaLabel={label}
        failed={failed}
        fallback={<p>Observed pattern preview unavailable.</p>}
        hidden={!hasData}
      />
      <div className="chart-readout" aria-live="polite">
        {readout}
      </div>
    </div>
  );
}

export function buildLrSweepOption({
  sweep,
  palette,
  zoom = { start: 0, end: 100 },
}: {
  sweep: NormalisedLrSweep;
  palette: ChartPalette;
  zoom?: { start: number; end: number };
}): EChartsCoreOption {
  if (sweep.points.length === 0) return {};
  const lrs = sweep.points.map((point) => point.learningRate);
  const logAxis = buildLogAxis(minOf(lrs), maxOf(lrs), 5);
  const xPosition = (learningRate: number) => Math.log10(Math.max(learningRate, 1e-12));
  const tickPositions = logAxis.ticks.map((tick) => tick.position);
  const losses = sweep.points.map((point) => point.loss);
  const normalised = sweep.points.map((point) => point.normalised);
  let lossMin = minOf(losses);
  let lossMax = maxOf(losses);
  const lossPad = lossMax === lossMin ? Math.max(Math.abs(lossMin) * 0.05, 1) : (lossMax - lossMin) * 0.1;
  lossMin -= lossPad;
  lossMax += lossPad;
  let normMin = minOf(normalised);
  let normMax = maxOf(normalised);
  const normPad = normMax === normMin ? Math.max(Math.abs(normMin) * 0.05, 0.1) : (normMax - normMin) * 0.1;
  normMin -= normPad;
  normMax += normPad;
  const nearestPoint = (xValue: number) => {
    let nearest = sweep.points[0];
    for (const point of sweep.points) {
      if (Math.abs(xPosition(point.learningRate) - xValue) < Math.abs(xPosition(nearest.learningRate) - xValue)) {
        nearest = point;
      }
    }
    return nearest;
  };
  const markLineData: any[] = [];
  if (sweep.selected) {
    markLineData.push({
      xAxis: xPosition(sweep.selected.learningRate),
      lineStyle: { color: palette.marker, width: 1.2, type: 'dashed', opacity: 0.8 },
      label: { show: false },
    });
  }
  const series: any[] = [
    {
      name: 'Raw loss',
      type: 'line',
      yAxisIndex: 0,
      data: sweep.points.map((point) => [xPosition(point.learningRate), point.loss]),
      symbol: 'circle',
      symbolSize: 7,
      lineStyle: { color: palette.observed, width: 2 },
      itemStyle: { color: palette.observed },
      sampling: 'lttb',
      samplingThreshold: 500,
      animation: false,
      markLine: { silent: true, symbol: 'none', data: markLineData },
    },
    {
      name: 'Loss / min loss',
      type: 'line',
      yAxisIndex: 1,
      data: sweep.points.map((point) => [xPosition(point.learningRate), point.normalised]),
      symbol: 'circle',
      symbolSize: 6,
      lineStyle: { color: palette.calculated, width: 1.8, type: 'dashed' },
      itemStyle: { color: palette.calculated },
      sampling: 'lttb',
      samplingThreshold: 500,
      animation: false,
    },
  ];
  if (sweep.selected) {
    series.push({
      name: 'Selected learning rate',
      type: 'scatter',
      yAxisIndex: 0,
      data: [
        {
          value: [xPosition(sweep.selected.learningRate), sweep.selected.loss],
          learningRate: sweep.selected.learningRate,
          loss: sweep.selected.loss,
          normalised: sweep.selected.normalised,
        },
      ],
      symbolSize: 12,
      itemStyle: { color: palette.marker, borderColor: palette.surface, borderWidth: 2 },
      label: {
        show: true,
        position: 'top',
        formatter: `selected ${fmtLr(sweep.selected.learningRate)}`,
        color: palette.marker,
        fontSize: 10,
        fontWeight: 600,
      },
      z: 10,
      animation: false,
    });
  }
  return {
    animation: false,
    grid: { left: 64, right: 64, top: 34, bottom: 46 },
    tooltip: {
      ...tooltipBase(palette),
      trigger: 'axis',
      axisPointer: { type: 'line', lineStyle: { color: palette.textMuted, width: 1, type: 'dashed' } },
      formatter: (params: any) => {
        const items = Array.isArray(params) ? params : [params];
        const first = items[0];
        if (!first) return '';
        const raw = first.axisValue ?? (Array.isArray(first.value) ? first.value[0] : undefined);
        const xValue = Number(raw);
        if (!Number.isFinite(xValue)) return '';
        const point = nearestPoint(xValue);
        const rows = [
          tooltipRow(palette.observed, 'Raw loss', fmtMetric(point.loss, 2)),
          tooltipRow(palette.calculated, 'Loss / min loss', fmtMetric(point.normalised, 3)),
        ];
        if (point.selected) rows.push(tooltipRow(palette.marker, 'Status', 'selected'));
        return tooltipHtml(`lr ${fmtLr(point.learningRate)}`, rows);
      },
    },
    xAxis: {
      type: 'value',
      min: logAxis.low,
      max: logAxis.high,
      name: 'Trial learning rate (log scale)',
      nameLocation: 'middle',
      nameGap: 28,
      nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
      ...axisLineStyle(palette),
      axisTick: { show: true, customValues: tickPositions },
      axisLabel: {
        ...axisLabelStyle(palette),
        customValues: tickPositions,
        formatter: (value: number) => fmtTick(Math.pow(10, value)),
        hideOverlap: true,
      },
      splitLine: { show: true, lineStyle: { color: palette.grid } },
    },
    yAxis: [
      {
        type: 'value',
        min: lossMin,
        max: lossMax,
        name: 'Raw loss',
        nameLocation: 'middle',
        nameRotate: 90,
        nameGap: 46,
        nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
        ...axisLineStyle(palette),
        axisLabel: { ...axisLabelStyle(palette), formatter: (value: number) => fmtTick(value), hideOverlap: true },
        splitLine: { show: true, lineStyle: { color: palette.grid } },
      },
      {
        type: 'value',
        min: normMin,
        max: normMax,
        name: 'Loss / min loss',
        nameLocation: 'middle',
        nameRotate: 90,
        nameGap: 46,
        nameTextStyle: { color: palette.textMuted, fontSize: 11.5, fontWeight: 550 },
        ...axisLineStyle(palette),
        axisLabel: { ...axisLabelStyle(palette), formatter: (value: number) => fmtTick(value), hideOverlap: true },
        splitLine: { show: false },
      },
    ],
    dataZoom: [
      {
        type: 'inside',
        xAxisIndex: 0,
        start: zoom.start,
        end: zoom.end,
        filterMode: 'none',
        zoomOnMouseWheel: 'ctrl',
        moveOnMouseMove: 'shift',
        moveOnMouseWheel: false,
      },
    ],
    series,
  };
}

export function LearningRateChart({
  data,
  selectedLr,
  height = 260,
  ariaLabel = 'Learning-rate sweep: raw and normalised loss per trial learning rate',
}: {
  data: LearningRateResult;
  selectedLr?: number | null;
  height?: number;
  ariaLabel?: string;
}) {
  const palette = useChartPalette();
  const sweep = useMemo(() => normaliseLrSweep(data, selectedLr), [data, selectedLr]);
  const { zoom, zoomed, onDataZoom, resetZoomState } = useChartZoom();
  const option = useMemo(
    () =>
      buildLrSweepOption({
        sweep,
        palette,
        zoom: { start: zoom.start, end: zoom.end },
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [sweep, palette],
  );
  const handlers = useMemo<ChartEventHandlers>(() => ({ datazoom: onDataZoom }), [onDataZoom]);
  const { containerRef, failed, resetZoom } = useEChart(option, handlers);
  const hasData = sweep.points.length > 0;
  const selectedLabel = sweep.selected
    ? `Selected lr ${fmtLr(sweep.selected.learningRate)} · raw loss ${fmtMetric(sweep.selected.loss, 2)} · loss / min ${fmtMetric(sweep.selected.normalised, 3)}`
    : sweep.selectedLr != null
      ? `Selected learning rate ${fmtLr(sweep.selectedLr)} is not one of the recorded trial values.`
      : `Minimum recorded loss ${fmtMetric(sweep.minLoss ?? NaN, 2)} across ${sweep.points.length} trials.`;
  return (
    <div className="chart-wrap">
      <div className="chart-toolbar">
        <div className="chart-legend" aria-hidden="true">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: palette.observed }} /> Raw loss
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: palette.calculated }} /> Loss / min loss
          </span>
          <span className="legend-item">
            <span className="legend-swatch legend-swatch-best" /> Selected trial
          </span>
        </div>
        <div className="chart-controls">
          <button
            type="button"
            className="chart-btn"
            disabled={!zoomed}
            onClick={() => {
              resetZoomState();
              resetZoom();
            }}
          >
            Reset zoom
          </button>
        </div>
      </div>
      <ChartSurface
        containerRef={containerRef}
        height={height}
        ariaLabel={ariaLabel}
        failed={failed}
        fallback={<p>{selectedLabel}</p>}
        hidden={!hasData}
      />
      <div className="chart-readout" aria-live="polite">
        {hasData ? selectedLabel : 'No per-trial sweep samples recorded.'}
      </div>
    </div>
  );
}
