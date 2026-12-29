import { useCallback, useEffect, useRef, useState } from 'react';
import * as echarts from 'echarts/core';
import { LineChart as EChartsLineChart } from 'echarts/charts';
import {
  DataZoomInsideComponent,
  DataZoomSliderComponent,
  GridComponent,
  TooltipComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { EChartsCoreOption, EChartsType } from 'echarts/core';
import { Button } from './ui';
import { formatNumber } from '../utils';

echarts.use([
  EChartsLineChart,
  DataZoomInsideComponent,
  DataZoomSliderComponent,
  GridComponent,
  TooltipComponent,
  CanvasRenderer,
]);

export interface DataPreviewChartProps {
  x: number[];
  observed: number[];
  xLabel?: string;
  height?: number;
}

function readColor(name: string, fallback: string): string {
  if (typeof window === 'undefined' || typeof document === 'undefined') return fallback;
  return window.getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

function buildOption(x: number[], observed: number[], xLabel: string): EChartsCoreOption {
  const observedColor = readColor('--chart-observed', '#0072b2');
  const gridColor = readColor('--chart-grid', '#dde5ef');
  const axisColor = readColor('--chart-axis', '#a9b7c9');
  const textColor = readColor('--text-muted', '#5b677a');
  const pairs: [number, number][] = [];
  const count = Math.min(x.length, observed.length);
  for (let index = 0; index < count; index += 1) {
    const xv = x[index];
    const yv = observed[index];
    if (Number.isFinite(xv) && Number.isFinite(yv)) pairs.push([xv, yv]);
  }
  return {
    animation: false,
    grid: { left: 58, right: 20, top: 18, bottom: 62 },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'line' },
      formatter: (params: any) => {
        const item = Array.isArray(params) ? params[0] : params;
        const value = Array.isArray(item?.value) ? item.value : [];
        const xv = Number(value[0]);
        const yv = Number(value[1]);
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) return '';
        return `${xLabel}: <strong>${formatNumber(xv, 3)}</strong><br/>Observed intensity: <strong>${formatNumber(yv, 1)}</strong>`;
      },
      textStyle: { fontSize: 11 },
    },
    xAxis: {
      type: 'value',
      name: xLabel,
      nameLocation: 'middle',
      nameGap: 26,
      nameTextStyle: { color: textColor, fontSize: 11 },
      min: 'dataMin',
      max: 'dataMax',
      axisLabel: { color: textColor, fontSize: 10.5 },
      axisLine: { lineStyle: { color: axisColor } },
      splitLine: { show: false },
    },
    yAxis: {
      type: 'value',
      name: 'Observed',
      nameTextStyle: { color: textColor, fontSize: 11 },
      scale: true,
      axisLabel: { color: textColor, fontSize: 10.5 },
      axisLine: { lineStyle: { color: axisColor } },
      splitLine: { lineStyle: { color: gridColor } },
    },
    dataZoom: [
      { type: 'inside', filterMode: 'none' },
      { type: 'slider', height: 16, bottom: 10, borderColor: gridColor, fillerColor: 'rgba(0, 114, 178, 0.14)' },
    ],
    series: [
      {
        type: 'line',
        name: 'Observed',
        data: pairs,
        showSymbol: false,
        sampling: 'lttb',
        lineStyle: { width: 1.3, color: observedColor },
        itemStyle: { color: observedColor },
      },
    ],
  };
}

export function DataPreviewChart({ x, observed, xLabel = '2θ (°)', height = 280 }: DataPreviewChartProps) {
  const [container, setContainer] = useState<HTMLDivElement | null>(null);
  const chartRef = useRef<EChartsType | null>(null);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const [zoomed, setZoomed] = useState(false);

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
    setFailed(false);
    setReady(true);
    const onDataZoom = () => {
      const option = chart.getOption?.() as any;
      const dataZoom = option?.dataZoom?.[0];
      const start = Number(dataZoom?.start ?? 0);
      const end = Number(dataZoom?.end ?? 100);
      setZoomed(start > 0.01 || end < 99.99);
    };
    chart.on('datazoom', onDataZoom);
    let observer: ResizeObserver | null = null;
    const resize = () => {
      try {
        chart.resize();
      } catch {
        /* ignore resize before layout settles */
      }
    };
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(resize);
      observer.observe(container);
    } else if (typeof window !== 'undefined') {
      window.addEventListener('resize', resize);
    }
    return () => {
      chart.off?.('datazoom', onDataZoom);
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
    try {
      chart.setOption(buildOption(x, observed, xLabel), { notMerge: true, lazyUpdate: false });
      setZoomed(false);
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }, [x, observed, xLabel, ready]);

  const resetZoom = useCallback(() => {
    const chart = chartRef.current;
    if (!chart) return;
    try {
      chart.dispatchAction({ type: 'dataZoom', start: 0, end: 100 });
      setZoomed(false);
    } catch {
      /* ignore */
    }
  }, []);

  return (
    <div className="stack-sm">
      {zoomed && !failed && (
        <div className="chart-toolbar">
          <Button size="sm" variant="secondary" icon="refresh" onClick={resetZoom}>
            Reset zoom
          </Button>
        </div>
      )}
      <div className="chart-surface" style={{ height }}>
        <div
          ref={setContainer}
          className="chart-canvas"
          style={{ height, display: failed ? 'none' : undefined }}
          role="img"
          aria-label={`Observed data preview plot of ${xLabel}`}
        />
        {failed && (
          <div className="chart-fallback" role="img" aria-label="Observed data preview plot unavailable">
            The preview plot could not be drawn. The dataset statistics above remain available.
          </div>
        )}
      </div>
    </div>
  );
}
