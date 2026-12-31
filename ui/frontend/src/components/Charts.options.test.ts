import { describe, expect, it } from 'vitest';
import * as echarts from 'echarts/core';
import { SVGRenderer } from 'echarts/renderers';
import type { LearningRateResult, ProfileSeries, SwarmSeries } from '../types';
import {
  buildLineOption,
  buildLrSweepOption,
  buildPatternPreviewOption,
  buildProfileOption,
  buildSwarmDensityOption,
  buildSwarmOption,
  normaliseLrSweep,
  readChartPalette,
} from './Charts';

echarts.use([SVGRenderer]);

function renderOption(option: any, width = 640, height = 320): string {
  const chart = echarts.init(null as unknown as HTMLElement, undefined, {
    renderer: 'svg',
    ssr: true,
    width,
    height,
  });
  chart.setOption(option, { notMerge: true });
  const svg = (chart as any).renderToSVGString();
  chart.dispose();
  return svg;
}

const palette = readChartPalette();
const zoom = { start: 0, end: 100 };

const swarm: SwarmSeries = {
  iteration_index: 0,
  n_swarms: 2,
  swarm_size: 2,
  total_particles: 4,
  sampled: false,
  best_particle: 2,
  best_chisqd: 40,
  percentiles: { p25: 45, p50: 62.5, p90: 130, max: 150 },
  markers: [],
  elapsed_seconds: 1,
  points: [
    { particle: 0, swarm: 1, chisqd: 100 },
    { particle: 1, swarm: 1, chisqd: 50 },
    { particle: 2, swarm: 2, chisqd: 40 },
    { particle: 3, swarm: 2, chisqd: 150 },
  ],
};

const profile: ProfileSeries = {
  iteration_index: 0,
  program: 'DASH',
  x: [10, 10.5, 11, 11.5],
  observed: [100, 105, 95, 90],
  calculated: [98, 102, 97, 91],
  residual: [0.5, -0.4, 0.2, -0.1],
  downsampled: false,
  stride: 1,
  x_label: '2θ (°)',
  stats: {},
};

const lr: LearningRateResult = {
  trial_values: [0.001, 0.005, 0.01],
  losses: [120.1, 80.3, 95.2],
  learning_rate: 0.005,
};

describe('real ECharts option rendering (SSR)', () => {
  it('renders the line, swarm, profile and learning-rate options without errors', () => {
    const lineSvg = renderOption(
      buildLineOption({
        series: [
          { name: 'Best', color: '#0072b2', points: [{ x: 1, y: 100 }, { x: 2, y: 50 }], area: true },
          { name: 'Iter', color: '#d55e00', points: [{ x: 1, y: 100 }, { x: 2, y: 50 }], dashed: true },
        ],
        markers: [{ x: 2, label: 'Global' }],
        xLabel: 'Global iteration',
        yLabel: 'χ²',
        logY: true,
        selectedX: 2,
        palette,
        zoom,
      }),
    );
    expect(lineSvg).toContain('<svg');
    expect(lineSvg).toContain('Global iteration');

    const swarmSvg = renderOption(buildSwarmOption({ data: swarm, logScale: true, palette, zoom }));
    expect(swarmSvg).toContain('<svg');
    expect(swarmSvg).toContain('S1');
    expect(swarmSvg).toContain('S2');

    const density = {
      method: 'kde' as const,
      space: 'log10' as const,
      bandwidth: 0.2,
      x: [40, 50, 100, 150],
      per_swarm: [[0.005, 0.02, 0.004, 0], [0, 0.01, 0.03, 0.002]],
      totals: [0.005, 0.03, 0.034, 0.002],
    };
    const densityLinearSvg = renderOption(
      buildSwarmDensityOption({ data: { ...swarm, density }, logScale: false, palette, zoom }),
    );
    expect(densityLinearSvg).toContain('<svg');
    expect(densityLinearSvg).toContain('Density');
    const densityLogSvg = renderOption(
      buildSwarmDensityOption({ data: { ...swarm, density }, logScale: true, palette, zoom }),
    );
    expect(densityLogSvg).toContain('<svg');
    expect(densityLogSvg).toContain('log scale');

    const profileSvg = renderOption(
      buildProfileOption({
        data: profile,
        palette,
        visibility: { observed: true, calculated: true, residual: true },
        height: 320,
        zoom,
      }),
    );
    expect(profileSvg).toContain('<svg');
    expect(profileSvg).toContain('Intensity');
    expect(profileSvg).toContain('ΔI/σ');

    const lrSvg = renderOption(buildLrSweepOption({ sweep: normaliseLrSweep(lr, 0.005), palette }));
    expect(lrSvg).toContain('<svg');
    expect(lrSvg).toContain('Trial learning rate');
  });

  it('renders every observed PXRD preview point without chart downsampling', () => {
    const x = Array.from({ length: 2000 }, (_, index) => index * 0.01);
    const observed = x.map((value) => Math.sin(value) + 2);
    const option = buildPatternPreviewOption({
      x,
      observed,
      xLabel: '2θ (°)',
      palette,
      zoom,
    }) as any;
    const series = option.series[0];
    expect(series.data).toHaveLength(2000);
    expect(series.sampling).toBeUndefined();
    expect(series.samplingThreshold).toBeUndefined();
  });

  it('renders the full profile series without chart downsampling', () => {
    const n = 2500;
    const x = Array.from({ length: n }, (_, index) => 5 + index * 0.01);
    const observed = x.map((value) => 100 + Math.sin(value * 4) * 10);
    const calculated = x.map((value) => 99 + Math.sin(value * 4) * 9.5);
    const residual = observed.map((value, index) => (value - calculated[index]) / 2);
    const option = buildProfileOption({
      data: {
        ...profile,
        x,
        observed,
        calculated,
        residual,
        downsampled: false,
        stride: 1,
      },
      palette,
      visibility: { observed: true, calculated: true, residual: true },
      height: 320,
      zoom,
    }) as any;
    for (const series of option.series) {
      expect(series.data).toHaveLength(n);
      expect(series.sampling).toBeUndefined();
      expect(series.samplingThreshold).toBeUndefined();
    }
  });

  it('places the canonical best-particle label in the top swarm row even on rounded ties', () => {
    const tied: SwarmSeries = {
      ...swarm,
      n_swarms: 2,
      swarm_size: 2,
      total_particles: 4,
      best_particle: 2,
      best_chisqd: 40,
      points: [
        { particle: 0, swarm: 1, chisqd: 40 },
        { particle: 1, swarm: 1, chisqd: 100 },
        { particle: 2, swarm: 2, chisqd: 40 },
        { particle: 3, swarm: 2, chisqd: 150 },
      ],
      per_swarm: [
        { swarm: 1, count: 2, min: 40, median: 70, max: 100, best_chisqd: 40, best_particle: 0 },
        { swarm: 2, count: 2, min: 40, median: 95, max: 150, best_chisqd: 40, best_particle: 2 },
      ],
    };
    const option = buildSwarmOption({
      data: tied,
      logScale: false,
      sortByBest: true,
      palette,
      zoom,
    }) as any;
    const points = option.series[0].data as any[];
    const labeled = points.filter((point) => point.isBest);
    expect(labeled).toHaveLength(1);
    expect(labeled[0].particle).toBe(2);
    expect(Math.round(labeled[0].value[1])).toBe(1);
    expect(option.yAxis.axisLabel.formatter(1)).toBe('S2');
    expect(labeled[0].label.formatter).toBe('best 40');
  });

  it('renders a single-swarm and empty-profile edge case', () => {
    const singleSwarmSvg = renderOption(
      buildSwarmOption({
        data: { ...swarm, n_swarms: 1, points: swarm.points.slice(0, 2).map((point) => ({ ...point, swarm: 1 })) },
        logScale: false,
        palette,
        zoom,
      }),
    );
    expect(singleSwarmSvg).toContain('S1');
    expect(renderOption(buildLineOption({
      series: [],
      markers: [],
      xLabel: 'x',
      yLabel: 'y',
      logY: false,
      palette,
      zoom,
    }))).toBeDefined();
  });
});
