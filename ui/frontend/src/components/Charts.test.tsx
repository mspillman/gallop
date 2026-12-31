// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import type { LearningRateResult, ProfileSeries, SwarmSeries } from '../types';

if (typeof globalThis.PointerEvent === 'undefined') {
  class PointerEventPolyfill extends MouseEvent {
    pointerId: number;
    isPrimary: boolean;
    constructor(type: string, init: PointerEventInit = {}) {
      super(type, init);
      this.pointerId = init.pointerId ?? 0;
      this.isPrimary = init.isPrimary ?? true;
    }
  }
  (globalThis as any).PointerEvent = PointerEventPolyfill;
}

const chartMocks = vi.hoisted(() => {
  const handlers = new Map<string, (params: any) => void>();
  const zrHandlers = new Map<string, (event: any) => void>();
  const chart = {
    setOption: vi.fn(),
    on: vi.fn((name: string, handler: (params: any) => void) => {
      handlers.set(name, handler);
    }),
    off: vi.fn(),
    resize: vi.fn(),
    dispose: vi.fn(),
    dispatchAction: vi.fn(),
    getZr: vi.fn(() => ({
      on: vi.fn((name: string, handler: (event: any) => void) => zrHandlers.set(name, handler)),
      off: vi.fn((name: string) => zrHandlers.delete(name)),
    })),
    containPixel: vi.fn(() => true),
    convertFromPixel: vi.fn((_axis: any, pixel: number) => pixel / 10),
    getOption: vi.fn(() => ({ dataZoom: [{ start: 0, end: 100 }] })),
    getModel: vi.fn(() => ({
      getComponent: () => ({
        coordinateSystem: { getRect: () => ({ x: 0, y: 0, width: 300, height: 200 }) },
      }),
    })),
  };
  return {
    chart,
    handlers,
    zrHandlers,
    use: vi.fn(),
    init: vi.fn(() => chart),
    getInstanceByDom: vi.fn(() => undefined),
  };
});

vi.mock('echarts/core', () => ({
  use: chartMocks.use,
  init: chartMocks.init,
  getInstanceByDom: chartMocks.getInstanceByDom,
}));
vi.mock('echarts/charts', () => ({ LineChart: {}, ScatterChart: {} }));
vi.mock('echarts/components', () => ({
  AxisPointerComponent: {},
  DataZoomInsideComponent: {},
  GridComponent: {},
  MarkLineComponent: {},
  TooltipComponent: {},
}));
vi.mock('echarts/renderers', () => ({ CanvasRenderer: {} }));

import {
  alignProfileSeries,
  buildLogAxis,
  LearningRateChart,
  LineChart,
  normaliseLrSweep,
  PatternPreviewChart,
  ProfileChart,
  summariseSwarms,
  SwarmPlot,
} from './Charts';

function lastOption(): any {
  const calls = chartMocks.chart.setOption.mock.calls;
  return calls[calls.length - 1]?.[0];
}

const swarmData: SwarmSeries = {
  iteration_index: 0,
  n_swarms: 2,
  swarm_size: 2,
  total_particles: 4,
  sampled: false,
  best_particle: 2,
  best_chisqd: 40,
  percentiles: { p25: 45, p50: 62.5, p90: 130, max: 150 },
  markers: [],
  elapsed_seconds: 1.2,
  iteration_seconds: 0.4,
  points: [
    { particle: 0, swarm: 1, chisqd: 100 },
    { particle: 1, swarm: 1, chisqd: 50 },
    { particle: 2, swarm: 2, chisqd: 40 },
    { particle: 3, swarm: 2, chisqd: 150 },
  ],
  density: {
    method: 'kde',
    space: 'log10',
    bandwidth: 0.2,
    x: [40, 50, 100, 150],
    per_swarm: [
      [0.005, 0.02, 0.004, 0],
      [0, 0.01, 0.03, 0.002],
    ],
    totals: [0.005, 0.03, 0.034, 0.002],
  },
};

const profileData: ProfileSeries = {
  iteration_index: 0,
  program: 'DASH',
  x: [10, 11, 12],
  observed: [100, 110, 90],
  calculated: [98, 112, 88],
  residual: [0.5, -0.4, 0.2],
  downsampled: false,
  stride: 1,
  x_label: '2θ (°)',
  stats: { chisqd_int: 1.2, profile_chisqd: 2.3, pawley_chisqd: 1.1, ratio: 2.09 },
};

const lrData: LearningRateResult = {
  trial_values: [0.001, 0.005, 0.01],
  losses: [120.1, 80.3, 95.2],
  multiplication_factor: 5,
  learning_rate: 0.005,
};

beforeEach(() => {
  chartMocks.chart.setOption.mockClear();
  chartMocks.chart.on.mockClear();
  chartMocks.chart.dispatchAction.mockClear();
  chartMocks.chart.dispose.mockClear();
  chartMocks.handlers.clear();
  chartMocks.zrHandlers.clear();
  chartMocks.chart.getOption.mockImplementation(() => ({ dataZoom: [{ start: 0, end: 100 }] }));
  chartMocks.chart.convertFromPixel.mockImplementation((_axis: any, pixel: number) => pixel / 10);
});

afterEach(() => {
  cleanup();
});

describe('chart data transforms', () => {
  it('computes log-space ticks and padding for a log axis', () => {
    const axis = buildLogAxis(40, 150, 5);
    expect(axis.low).toBeLessThan(Math.log10(40));
    expect(axis.high).toBeGreaterThan(Math.log10(150));
    expect(axis.ticks.length).toBeGreaterThanOrEqual(3);
    const positions = axis.ticks.map((tick) => tick.position);
    expect([...positions].sort((a, b) => a - b)).toEqual(positions);
    for (const tick of axis.ticks) {
      expect(tick.position).toBeGreaterThanOrEqual(axis.low);
      expect(tick.position).toBeLessThanOrEqual(axis.high);
      expect(tick.value).toBeGreaterThan(10);
      expect(tick.value).toBeLessThan(1000);
      expect(tick.label).not.toContain('e+');
    }
    expect(axis.ticks.map((tick) => tick.label)).toEqual(expect.arrayContaining(['40', '100']));
  });

  it('pads a degenerate log domain in log space instead of returning huge ticks', () => {
    const axis = buildLogAxis(100, 100, 5);
    expect(axis.low).toBeLessThan(2);
    expect(axis.high).toBeGreaterThan(2);
    expect(axis.ticks.every((tick) => tick.value > 50 && tick.value < 200)).toBe(true);
    expect(buildLogAxis(0, -1).ticks).toEqual([]);
  });

  it('summarises swarms without emitting raw point rows', () => {
    const rows = summariseSwarms({
      ...swarmData,
      n_swarms: 3,
    });
    expect(rows).toHaveLength(3);
    expect(rows[0]).toMatchObject({ swarm: 1, count: 2, min: 50, median: 75, max: 100 });
    expect(rows[1]).toMatchObject({ swarm: 2, count: 2, min: 40, median: 95, max: 150 });
    expect(rows[2]).toMatchObject({ swarm: 3, count: 0 });
  });

  it('aligns profile arrays to the shortest finite length', () => {
    const aligned = alignProfileSeries({
      ...profileData,
      x: [10, 11, 12, 13],
      observed: [100, 110, 90],
      residual: [0.5, Number.NaN, 0.2],
    });
    expect(aligned).toEqual([
      { x: 10, observed: 100, calculated: 98, residual: 0.5 },
      { x: 12, observed: 90, calculated: 88, residual: 0.2 },
    ]);
  });

  it('normalises learning-rate sweep losses and marks the selected trial', () => {
    const sweep = normaliseLrSweep(lrData, 0.005);
    expect(sweep.minLoss).toBeCloseTo(80.3);
    expect(sweep.points.map((point) => point.learningRate)).toEqual([0.001, 0.005, 0.01]);
    expect(sweep.points[0].normalised).toBeCloseTo(120.1 / 80.3);
    expect(sweep.points[1]).toMatchObject({ learningRate: 0.005, normalised: 1, selected: true });
    expect(sweep.points[2].selected).toBe(false);
    expect(sweep.selected?.learningRate).toBe(0.005);
    const unfiltered = normaliseLrSweep(
      { trial_values: [0.01, -1, 0], losses: [5, 2, 3], learning_rate: null },
      null,
    );
    expect(unfiltered.points.map((point) => point.learningRate)).toEqual([0.01]);
    expect(unfiltered.selected).toBeNull();
  });
});

describe('chart components', () => {
  it('renders a swarm plot with a working log toggle, hover readout and zoom reset', () => {
    render(<SwarmPlot data={swarmData} height={200} />);
    expect(screen.getByRole('img', { name: /Swarm χ² distribution across 2 swarms/ })).toBeTruthy();
    expect(screen.getByText(/Best particle χ² 40/)).toBeTruthy();

    const logButton = screen.getByRole('button', { name: /Log χ² scale/ });
    expect(logButton.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(logButton);
    expect(logButton.getAttribute('aria-pressed')).toBe('true');
    const option = lastOption();
    expect(option.xAxis.min).toBeCloseTo(Math.log10(40) - Math.max(0.05, (Math.log10(150) - Math.log10(40)) * 0.08), 5);
    expect(option.xAxis.max).toBeGreaterThan(Math.log10(150));
    expect(option.xAxis.axisLabel.customValues.length).toBeGreaterThanOrEqual(3);
    expect(option.xAxis.axisLabel.formatter(Math.log10(100))).toBe('100');

    act(() => {
      chartMocks.handlers.get('mouseover')?.({
        data: { particle: 2, swarm: 1, chisqd: 75, isBest: false },
      });
    });
    expect(screen.getByText('Swarm S1 · particle 3 · χ² 75')).toBeTruthy();

    act(() => {
      chartMocks.handlers.get('datazoom')?.({ start: 20, end: 80 });
    });
    const resetButton = screen.getByRole('button', { name: /Reset zoom/ });
    fireEvent.click(resetButton);
    expect(chartMocks.chart.dispatchAction).toHaveBeenCalledWith({
      type: 'dataZoom',
      dataZoomIndex: 0,
      start: 0,
      end: 100,
    });
  });

  it('preserves x and y zoom windows when chart data refreshes', () => {
    const first = [
      { name: 'Best', color: '#0072b2', points: [{ x: 1, y: 10 }, { x: 2, y: 8 }] },
    ];
    const refreshed = [
      { name: 'Best', color: '#0072b2', points: [{ x: 1, y: 10 }, { x: 2, y: 8 }, { x: 3, y: 6 }] },
    ];
    const { rerender } = render(
      <LineChart series={first} xLabel="Iteration" yLabel="χ²" ariaLabel="Zoom persistence chart" />,
    );
    chartMocks.chart.getOption.mockImplementation(() => ({
      dataZoom: [
        { start: 20, end: 50, startValue: 2, endValue: 5 },
        { start: 10, end: 90, startValue: 1, endValue: 9 },
      ],
    }));
    chartMocks.chart.dispatchAction.mockClear();
    rerender(
      <LineChart series={refreshed} xLabel="Iteration" yLabel="χ²" ariaLabel="Zoom persistence chart" />,
    );
    expect(chartMocks.chart.dispatchAction).toHaveBeenCalledWith({
      type: 'dataZoom',
      dataZoomIndex: 0,
      startValue: 2,
      endValue: 5,
    });
    expect(chartMocks.chart.dispatchAction).toHaveBeenCalledWith({
      type: 'dataZoom',
      dataZoomIndex: 1,
      startValue: 1,
      endValue: 9,
    });
  });

  it('renders KDE density curves with a working linear/log x-axis toggle', () => {
    render(<SwarmPlot data={swarmData} view="density" height={200} logScale={false} />);
    let option = lastOption();
    expect(option.series.map((series: any) => series.name)).toEqual(['S1', 'S2']);
    expect(option.series[0].data[0]).toEqual([40, 0.005]);
    expect(option.xAxis.name).toBe('Particle χ²');
    expect(option.xAxis.min).toBeLessThan(40);
    expect(option.xAxis.max).toBeGreaterThan(150);
    expect(screen.getByText(/KDE density from the full particle swarm/)).toBeTruthy();

    const logButton = screen.getByRole('button', { name: /Log χ² scale/ });
    fireEvent.click(logButton);
    option = lastOption();
    expect(option.series[0].data[0][0]).toBeCloseTo(Math.log10(40), 6);
    expect(option.series[0].data[0][1]).toBeCloseTo(0.005, 8);
    expect(option.xAxis.name).toBe('Particle χ² (log scale)');
    expect(option.xAxis.min).toBeLessThan(Math.log10(40));
    expect(option.xAxis.max).toBeGreaterThan(Math.log10(150));
    expect(option.xAxis.axisLabel.formatter(Math.log10(100))).toBe('100');
    const tooltip = option.tooltip.formatter([
      { value: [Math.log10(50), 0.02], seriesName: 'S1', color: '#0072b2' },
    ]);
    expect(tooltip).toContain('S1 density');
    expect(tooltip).toContain('χ² 50');
  });

  it('aggregates KDE density curves above eight swarms', () => {
    const base = swarmData.density!;
    const perSwarm = Array.from({ length: 9 }, (_, swarmIndex) =>
      base.x.map(() => 1 / (swarmIndex + 1)),
    );
    const totals = base.x.map((_, index) =>
      perSwarm.reduce((sum, curve) => sum + curve[index], 0),
    );
    render(
      <SwarmPlot
        data={{ ...swarmData, n_swarms: 9, density: { ...base, per_swarm: perSwarm, totals } }}
        view="density"
        height={200}
      />,
    );
    const option = lastOption();
    expect(option.series).toHaveLength(1);
    expect(option.series[0].name).toBe('All swarms');
    expect(option.series[0].data).toHaveLength(4);
    expect(option.series[0].data[0][1]).toBeCloseTo(totals[0], 8);
  });

  it('keeps the best-particle label inside top headroom with best-first ordering', () => {
    render(<SwarmPlot data={swarmData} height={200} />);
    const option = lastOption();
    expect(option.grid.top).toBeGreaterThanOrEqual(32);
    const best = option.series[0].data.find((datum: any) => datum.isBest);
    expect(best).toBeTruthy();
    expect(best.label).toMatchObject({ show: true, position: 'top' });
    expect(best.value[1]).toBeGreaterThan(0.5);
    expect(best.value[1]).toBeLessThanOrEqual(option.yAxis.max);
  });

  it('renders a linked profile chart with series toggles, tooltip values and cursor readout', () => {
    render(<ProfileChart data={profileData} height={320} />);
    const option = lastOption();
    expect(option.grid).toHaveLength(2);
    expect(option.xAxis).toHaveLength(2);
    expect(option.series[2].xAxisIndex).toBe(1);
    const tooltip = option.tooltip.formatter([{ axisValue: 10.2 }]);
    expect(tooltip).toContain('Observed');
    expect(tooltip).toContain('Calculated');
    expect(tooltip).toContain('Residual ΔI/σ');
    expect(tooltip).toContain('10');

    act(() => {
      chartMocks.handlers.get('updateAxisPointer')?.({ axesInfo: [{ axisDim: 'x', axisIndex: 0, value: 11 }] });
    });
    expect(screen.getByText(/Cursor · 2θ \(°\) 11/)).toBeTruthy();

    const observedToggle = screen.getByRole('button', { name: /Observed/ });
    expect(observedToggle.getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(observedToggle);
    expect(observedToggle.getAttribute('aria-pressed')).toBe('false');
    expect(lastOption().series[0].data).toEqual([]);
  });

  it('keeps the LineChart prop contract for convergence and comparison screens', () => {
    const onSelectX = vi.fn();
    render(
      <LineChart
        series={[
          { name: 'Best χ² so far', color: '#0072b2', points: [{ x: 1, y: 100 }, { x: 2, y: 50 }], area: true },
          { name: 'Iteration best', color: '#d55e00', points: [{ x: 1, y: 100 }, { x: 2, y: 50 }], dashed: true },
        ]}
        markers={[{ x: 2, label: 'Global', color: '#b96e00', dashed: true }]}
        height={240}
        xLabel="Global iteration"
        yLabel="χ²"
        logY
        selectedX={2}
        onSelectX={onSelectX}
        ariaLabel="Convergence test chart"
      />,
    );
    const option = lastOption();
    expect(option.series).toHaveLength(2);
    expect(option.series[1].lineStyle.type).toBe('dashed');
    expect(option.series[0].areaStyle.opacity).toBe(0.08);
    expect(option.series[0].markLine.data).toHaveLength(2);
    expect(option.yAxis.type).toBe('log');
    expect(option.dataZoom.some((entry: any) => entry.yAxisIndex === 0)).toBe(true);
    expect(screen.getByText('Best χ² so far')).toBeTruthy();
    expect(screen.getByText('Event')).toBeTruthy();
    vi.useFakeTimers();
    try {
      act(() => {
        chartMocks.zrHandlers.get('click')?.({ offsetX: 200, offsetY: 120 });
      });
      expect(onSelectX).not.toHaveBeenCalled();
      act(() => {
        vi.advanceTimersByTime(250);
      });
      expect(onSelectX).toHaveBeenCalledWith(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it('enables Reset zoom when a box-zoom datazoom event only carries startValue/endValue', () => {
    chartMocks.chart.getOption.mockImplementation(() => ({ dataZoom: [{ start: 25, end: 75 }] }));
    render(<SwarmPlot data={swarmData} height={200} />);
    const resetButton = screen.getByRole('button', { name: /Reset zoom/ });
    expect((resetButton as HTMLButtonElement).disabled).toBe(true);
    act(() => {
      chartMocks.handlers.get('datazoom')?.({ startValue: 40, endValue: 60 });
    });
    expect((resetButton as HTMLButtonElement).disabled).toBe(false);
  });

  it('dispatches a value-based box zoom from pointer drag and suppresses click selection', () => {
    const { container } = render(<SwarmPlot data={swarmData} height={200} />);
    const canvas = container.querySelector('.chart-canvas') as HTMLDivElement;
    expect(canvas).toBeTruthy();
    fireEvent.pointerDown(canvas, { pointerId: 1, isPrimary: true, button: 0, clientX: 10, clientY: 20 });
    fireEvent.pointerMove(canvas, { pointerId: 1, isPrimary: true, clientX: 40, clientY: 20 });
    fireEvent.pointerUp(canvas, { pointerId: 1, isPrimary: true, clientX: 40, clientY: 20 });
    expect(chartMocks.chart.dispatchAction).toHaveBeenCalledWith({
      type: 'dataZoom',
      dataZoomIndex: 0,
      startValue: 1,
      endValue: 4,
    });
    const option = lastOption();
    expect(option.dataZoom[0].zoomOnMouseWheel).toBe('ctrl');
    expect(option.dataZoom[0].moveOnMouseMove).toBe('shift');
  });

  it('zooms both x and y for box zoom on observed PXRD patterns', () => {
    chartMocks.chart.getOption.mockImplementation(() => ({
      dataZoom: [
        { xAxisIndex: 0, start: 0, end: 100 },
        { yAxisIndex: 0, start: 0, end: 100 },
      ],
    }));
    const { container } = render(
      <PatternPreviewChart x={[10, 11, 12]} observed={[100, 110, 90]} xLabel="2θ (°)" />,
    );
    const canvas = container.querySelector('.chart-canvas') as HTMLDivElement;
    fireEvent.pointerDown(canvas, { pointerId: 1, isPrimary: true, button: 0, clientX: 10, clientY: 20 });
    fireEvent.pointerMove(canvas, { pointerId: 1, isPrimary: true, clientX: 40, clientY: 40 });
    fireEvent.pointerUp(canvas, { pointerId: 1, isPrimary: true, clientX: 40, clientY: 40 });
    expect(chartMocks.chart.dispatchAction).toHaveBeenCalledWith({
      type: 'dataZoom',
      dataZoomIndex: 0,
      startValue: 1,
      endValue: 4,
    });
    expect(chartMocks.chart.dispatchAction).toHaveBeenCalledWith({
      type: 'dataZoom',
      dataZoomIndex: 1,
      startValue: 2,
      endValue: 4,
    });
  });

  it('does not fire click-to-select when a double click resets zoom', () => {
    vi.useFakeTimers();
    const onSelectX = vi.fn();
    try {
      render(
        <LineChart
          series={[{ name: 'Run', color: '#0072b2', points: [{ x: 1, y: 10 }, { x: 2, y: 5 }] }]}
          markers={[]}
          height={200}
          xLabel="Iteration"
          yLabel="χ²"
          onSelectX={onSelectX}
          ariaLabel="Double click test chart"
        />,
      );
      act(() => {
        chartMocks.zrHandlers.get('click')?.({ offsetX: 200, offsetY: 120 });
        chartMocks.zrHandlers.get('dblclick')?.({ offsetX: 200, offsetY: 120 });
        vi.advanceTimersByTime(300);
      });
      expect(onSelectX).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it('renders a learning-rate sweep chart with raw, normalised and selected series', () => {
    render(<LearningRateChart data={lrData} selectedLr={0.005} height={220} />);
    const option = lastOption();
    expect(option.series.map((series: any) => series.name)).toEqual([
      'Raw loss',
      'Loss / min loss',
      'Selected learning rate',
    ]);
    expect(option.series[0].data).toHaveLength(3);
    expect(option.series[2].data[0].value[0]).toBeCloseTo(Math.log10(0.005));
    expect(option.series[0].markLine.data[0].xAxis).toBeCloseTo(Math.log10(0.005));
    expect(option.xAxis.min).toBeLessThan(Math.log10(0.001));
    expect(option.xAxis.max).toBeGreaterThan(Math.log10(0.01));
    expect(screen.getByText(/Selected lr 0\.005/)).toBeTruthy();
  });
});
