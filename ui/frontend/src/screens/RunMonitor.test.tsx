// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { RouterProvider } from '../router';
import { RunMonitorScreen } from './RunMonitor';
import type { Draft, DraftEnvelope, RunSnapshot, TuningResolution } from '../types';

const mocks = vi.hoisted(() => {
  class MockApiError extends Error {
    status = 0;
    issues: any[] = [];
    extra = {};
  }
  return {
    api: {
      getRun: vi.fn(),
      getLog: vi.fn(),
      duplicateRun: vi.fn(),
      putDraft: vi.fn(),
      rerun: vi.fn(),
      cancelRun: vi.fn(),
      artifactUrl: vi.fn((runId: string, key: string) => `/api/v1/runs/${runId}/artifacts/${key}`),
      eventsUrl: vi.fn((runId: string) => `/api/v1/runs/${runId}/events?after=0`),
      getProfileSeries: vi.fn(),
      getSwarmSeries: vi.fn(),
      getSwarmSeriesFull: vi.fn(),
    },
    state: {
      value: {} as Record<string, any>,
    },
    MockApiError,
  };
});

vi.mock('../api', () => ({ api: mocks.api, ApiError: mocks.MockApiError, triggerDownload: vi.fn() }));
vi.mock('../state', () => ({ useApp: () => mocks.state.value }));
vi.mock('../components/Charts', () => ({
  LearningRateChart: () => <div />,
  LineChart: () => <div />,
}));
vi.mock('../components/LivePlots', () => ({ LivePlots: () => <div /> }));
vi.mock('../components/IterationsTable', () => ({ IterationsTable: () => <div /> }));

const draft: Draft = {
  source: 'upload',
  example_id: null,
  program: 'DASH',
  files: [],
  settings: {
    pso: { swarm_size: 1000 },
    calculation: { reflection_percentage: 100 },
    structure: { ignore_H_atoms: true },
  },
  launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
};

const oomRun = {
  id: 'run-oom',
  workspace_id: 'ws-old',
  name: 'OOM run',
  slug: 'oom-run',
  status: 'failed',
  phase: 'running',
  created_at: '2026-05-01T10:00:00Z',
  started_at: '2026-05-01T10:00:00Z',
  finished_at: '2026-05-01T10:01:00Z',
  run_index: 1,
  total_runs: 1,
  iteration: 1,
  total_iterations: 1,
  elapsed_seconds: 60,
  metadata: {},
  warnings: [],
  markers: [],
  artifacts: [],
  error: {
    code: 'oom',
    message: 'GPU out of memory',
    phase: 'running',
    recovery: ['Reduce particles or reflections.'],
    raw: 'torch.OutOfMemoryError',
  },
  events_revision: 0,
  cancel_requested: false,
  provenance: {
    program: 'DASH',
    structure_name: 'OOM run',
    input_files: [],
    request: {},
    settings: draft.settings,
    launch: draft.launch,
    metadata: {},
    warnings: [],
    h_torsion_override: false,
  },
  series: [],
  settings_summary: {},
  input_hashes: {},
  program: 'DASH',
  resolved_backend: 'cpu',
  device: 'cpu',
  seed: 1,
} as unknown as RunSnapshot;

describe('RunMonitor OOM duplicate with reduced load', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
    mocks.state.value = {
      workspaceId: 'ws-old',
      setWorkspaceId: vi.fn(),
      applyDraft: vi.fn().mockResolvedValue(undefined),
      updateDraft: vi.fn(),
      pushToast: vi.fn(),
      refreshActiveRun: vi.fn().mockResolvedValue(undefined),
      theme: 'light',
    };
    mocks.api.getRun.mockResolvedValue(oomRun);
    mocks.api.getLog.mockRejectedValue(new Error('no log'));
    mocks.api.duplicateRun.mockResolvedValue({
      workspace_id: 'ws-other',
      draft: { draft, version: 4, updated_at: '2026-05-02T00:00:00Z' },
    });
    mocks.api.putDraft.mockImplementation(async (_workspaceId: string, submitted: Draft, version: number) => ({
      draft: submitted,
      version: version + 1,
      updated_at: '2026-05-02T00:00:00Z',
    }));
  });

  afterEach(() => cleanup());

  it('persists reductions to the target workspace even when duplicating across workspaces', async () => {
    window.history.replaceState(null, '', '/runs/run-oom');
    render(
      <RouterProvider>
        <RunMonitorScreen runId="run-oom" />
      </RouterProvider>,
    );

    const button = await screen.findByRole('button', { name: 'Duplicate with reduced load' });
    fireEvent.click(button);

    await waitFor(() => expect(mocks.api.putDraft).toHaveBeenCalled());
    const [targetWorkspace, submitted, expectedVersion] = mocks.api.putDraft.mock.calls[0] as [string, Draft, number];
    expect(targetWorkspace).toBe('ws-other');
    expect(expectedVersion).toBe(4);
    expect(submitted.settings.pso.swarm_size).toBe(500);
    expect(submitted.settings.pso.particle_count_mode).toBe('manual');
    expect(submitted.settings.pso.auto_max_particles).toBe(500);
    expect(Number(submitted.settings.pso.auto_memory_fraction)).toBeLessThan(0.8);
    expect(submitted.settings.calculation.reflection_percentage).toBe(50);
    expect(submitted.launch.memory_opt).toBe(true);
    expect(mocks.state.value.pushToast.mock.calls[0][0]).toContain('switched to Manual');
    expect(mocks.state.value.setWorkspaceId).toHaveBeenCalledWith('ws-other');
    expect(mocks.state.value.applyDraft).not.toHaveBeenCalled();
    await waitFor(() => expect(window.location.pathname).toBe('/setup/settings'));
  });
});


const tuningResolution: TuningResolution = {
  requested_modes: {
    particle_count_mode: 'auto_throughput',
    triton_block_mode: 'auto',
    intensity_triton_blocks: 'auto',
  },
  cache_dir_present: true,
  cache_dir: '/tmp/ws/tuning_cache',
  tuning_performed: true,
  particle: {
    requested_mode: 'auto_throughput',
    source: 'cache',
    n_swarms: 4,
    swarm_size: 100,
    total_particles: 400,
    cache_key: 'cachekey0000000000000000000',
    cache_age_seconds: 120,
    fallback_reason: null,
    predicted_iteration_seconds: 1.4,
    predicted_iteration_scope: 'local_optimisation_phase',
    predicted_throughput: 571,
    peak_memory_bytes: 2048,
    stop_reason: 'plateau',
    probe_elapsed_seconds: 7.5,
    probe_triton: { triton_block_s: 64, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
    run_triton: { triton_block_s: 128, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
    triton_config_matches_run: false,
    selected_measurement: {
      candidate: 400,
      throughput: 571,
      step_time_seconds: 0.056,
      predicted_iteration_seconds: 1.4,
      peak_memory_bytes: 2048,
      sample_count: 15,
      step_time_mad_seconds: 0.002,
      step_time_range_seconds: 0.01,
      succeeded: true,
      failure_reason: null,
    },
    measurements: { count: 0, succeeded: 0, failed: 0, candidates: [] },
  },
  triton: {
    requested_modes: { triton_block_mode: 'auto', intensity_triton_blocks: 'auto' },
    triton_block_s: 64,
    intensity_blocks: [128, 16, 128, 8],
    fast_trig: true,
    families: {
      geometry: {
        kernel: 'geometry',
        block_sizes: { triton_block_s: 64 },
        source: 'fallback',
        requested_mode: 'auto',
        cache_key: null,
        cache_age_seconds: null,
        fallback_reason: 'CPU fallback uses tested defaults',
        selected_candidate: null,
        selected_step_seconds: null,
        predicted_step_seconds: null,
        predicted_iteration_seconds: null,
        predicted_throughput: null,
        measurements: { count: 0, succeeded: 0, failed: 0, candidates: [] },
      },
    },
  },
  warnings: ['CUDA kernel block auto-tuning fell back to tested defaults'],
};

const preparingRun = {
  ...oomRun,
  id: 'run-tuning',
  workspace_id: 'ws-1',
  name: 'Tuning run',
  slug: 'tuning-run',
  status: 'preparing',
  phase: 'tuning',
  iteration: 0,
  total_iterations: 4,
  elapsed_seconds: 1,
  error: null,
  metadata: {},
  warnings: [],
  settings_summary: {
    swarms: 2,
    swarm_size: 100,
    total_particles: 200,
    particle_count_mode: 'auto_throughput',
    triton_block_mode: 'auto',
    intensity_triton_blocks: 'auto',
  },
  provenance: {
    program: 'DASH',
    structure_name: 'Tuning run',
    input_files: [],
    request: {},
    settings: draft.settings,
    launch: draft.launch,
    metadata: {},
    warnings: [],
    h_torsion_override: false,
  },
} as unknown as RunSnapshot;

describe('RunMonitor tuning phase and provenance', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
    mocks.state.value = {
      workspaceId: 'ws-1',
      setWorkspaceId: vi.fn(),
      applyDraft: vi.fn().mockResolvedValue(undefined),
      updateDraft: vi.fn(),
      pushToast: vi.fn(),
      refreshActiveRun: vi.fn().mockResolvedValue(undefined),
      theme: 'light',
    };
    mocks.api.eventsUrl.mockImplementation((runId: string) => `/api/v1/runs/${runId}/events?after=0`);
    mocks.api.getProfileSeries.mockResolvedValue({});
    mocks.api.getSwarmSeries.mockResolvedValue({});
    mocks.api.artifactUrl.mockImplementation((runId: string, key: string) => `/api/v1/runs/${runId}/artifacts/${key}`);
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('shows the tuning phase and frozen metadata provenance with fallback warnings', async () => {
    const withTuning = {
      ...preparingRun,
      metadata: { tuning: tuningResolution },
      warnings: [...tuningResolution.warnings, 'Non-tuning runner warning'],
      settings_summary: {
        ...preparingRun.settings_summary,
        swarms: 4,
        total_particles: 400,
        resolved_triton_block_s: 64,
        triton_block_s: 64,
        particle_source: 'cache',
      },
    };
    mocks.api.getRun.mockResolvedValue(withTuning);
    mocks.api.getLog.mockRejectedValue(new Error('no log'));
    let source: any = null;
    class FakeEventSource {
      onopen: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      close = vi.fn();
      constructor(_url: string) {
        source = this;
      }
    }
    vi.stubGlobal('EventSource', FakeEventSource as unknown as typeof EventSource);
    window.history.replaceState(null, '', '/runs/run-tuning');
    render(
      <RouterProvider>
        <RunMonitorScreen runId="run-tuning" />
      </RouterProvider>,
    );

    expect(await screen.findByText('Tuning — measuring particles and CUDA kernel block sizes')).toBeTruthy();
    expect(screen.getByText(/Resolving automatic particle count and CUDA kernel block sizes/)).toBeTruthy();
    expect(screen.getByText('Performance tuning')).toBeTruthy();
    expect(screen.getAllByText('400 particles (4 swarms × 100 per swarm)').length).toBeGreaterThan(0);
    expect(screen.getAllByText('571 particles/s per local step').length).toBeGreaterThan(0);
    expect(screen.getByText('Stopped at throughput plateau')).toBeTruthy();
    expect(screen.getByText('15 samples · MAD 2 ms · range 10 ms')).toBeTruthy();
    expect(screen.getAllByText(/triton_block_s=64/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Probe and run CUDA kernel blocks differ/).length).toBeGreaterThan(0);
    expect(screen.getByText('Tuning fallback recorded')).toBeTruthy();
    expect(screen.getAllByText(/CUDA kernel block auto-tuning fell back to tested defaults/)).toHaveLength(1);
    expect(screen.getAllByText('Non-tuning runner warning')).toHaveLength(1);
    expect(screen.getByText('Runner warning')).toBeTruthy();
    expect(screen.queryByText(/→/)).toBeNull();
    expect(source).toBeTruthy();
  });

  it('reports terminal Auto runs without a tuning resolution instead of resolving forever', async () => {
    const failedAutoRun = {
      ...preparingRun,
      id: 'run-failed-auto',
      status: 'failed',
      phase: 'tuning',
      metadata: {},
      warnings: [],
      error: {
        code: 'worker_failed',
        message: 'Worker exited before tuning completed',
        phase: 'tuning',
        recovery: ['Check the run log.'],
        raw: 'worker exited',
      },
    };
    mocks.api.getRun.mockResolvedValue(failedAutoRun);
    mocks.api.getLog.mockRejectedValue(new Error('no log'));
    window.history.replaceState(null, '', '/runs/run-failed-auto');
    render(
      <RouterProvider>
        <RunMonitorScreen runId="run-failed-auto" />
      </RouterProvider>,
    );

    expect((await screen.findAllByText('Auto — not resolved (run ended before tuning completed)')).length).toBeGreaterThan(0);
    expect(screen.queryByText('Auto — resolving…')).toBeNull();
    expect(screen.queryByText(/Automatic tuning is resolving/)).toBeNull();
    expect(screen.getByText('Automatic tuning was not resolved')).toBeTruthy();
  });

  it('shows Auto — resolving… before tuning.resolved instead of the configured requested count', async () => {
    mocks.api.getRun.mockResolvedValue(preparingRun);
    mocks.api.getLog.mockRejectedValue(new Error('no log'));
    class FakeEventSource {
      onopen: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      close = vi.fn();
      constructor(_url: string) {}
    }
    vi.stubGlobal('EventSource', FakeEventSource as unknown as typeof EventSource);
    window.history.replaceState(null, '', '/runs/run-tuning');
    render(
      <RouterProvider>
        <RunMonitorScreen runId="run-tuning" />
      </RouterProvider>,
    );

    expect((await screen.findAllByText('Auto — resolving…')).length).toBeGreaterThan(0);
    expect(screen.queryByText(/200 particles \(2 swarms × 100 per swarm\)/)).toBeNull();
    expect(screen.getByText('Performance tuning')).toBeTruthy();
  });

  it('applies a tuning.resolved SSE event immediately without waiting for a snapshot refetch', async () => {
    mocks.api.getRun.mockResolvedValue(preparingRun);
    mocks.api.getLog.mockRejectedValue(new Error('no log'));
    let source: any = null;
    class FakeEventSource {
      onopen: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      close = vi.fn();
      constructor(_url: string) {
        source = this;
      }
    }
    vi.stubGlobal('EventSource', FakeEventSource as unknown as typeof EventSource);
    window.history.replaceState(null, '', '/runs/run-tuning');
    render(
      <RouterProvider>
        <RunMonitorScreen runId="run-tuning" />
      </RouterProvider>,
    );

    await screen.findByText('Tuning — measuring particles and CUDA kernel block sizes');
    await waitFor(() => expect(source?.onmessage).toBeTruthy());
    source?.onmessage?.({
      data: JSON.stringify({
        type: 'tuning.resolved',
        data: { tuning: tuningResolution, warnings: tuningResolution.warnings },
        timestamp: '2026-05-01T10:00:01Z',
      }),
    });

    expect(await screen.findByText('Performance tuning')).toBeTruthy();
    expect((await screen.findAllByText('400 particles (4 swarms × 100 per swarm)')).length).toBeGreaterThan(0);
    expect(screen.getByText('Tuning fallback recorded')).toBeTruthy();
    expect(screen.queryByText(/Automatic tuning is resolving/)).toBeNull();
  });

  it('collapses Performance tuning details for a non-fallback resolution and shows summary line', async () => {
    const cleanResolution: TuningResolution = {
      ...tuningResolution,
      warnings: [],
      particle: {
        ...tuningResolution.particle,
        source: 'cache',
        triton_config_matches_run: true,
        run_triton: { triton_block_s: 64, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
      },
      triton: {
        ...tuningResolution.triton,
        families: {
          geometry: {
            ...tuningResolution.triton.families.geometry,
            source: 'cache',
            fallback_reason: null,
          },
        },
      },
    };
    const cleanRun = {
      ...preparingRun,
      metadata: { tuning: cleanResolution },
      warnings: [],
      settings_summary: {
        particle_count_mode: 'auto_throughput',
        triton_block_mode: 'auto',
        intensity_triton_blocks: 'auto',
        swarms: 4,
        swarm_size: 100,
        total_particles: 400,
        particle_source: 'cache',
        triton_block_s: 64,
      },
    };
    mocks.api.getRun.mockResolvedValue(cleanRun);
    mocks.api.getLog.mockRejectedValue(new Error('no log'));
    let source: any = null;
    class FakeEventSource {
      onopen: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      close = vi.fn();
      constructor(_url: string) {
        source = this;
      }
    }
    vi.stubGlobal('EventSource', FakeEventSource as unknown as typeof EventSource);
    window.history.replaceState(null, '', '/runs/run-tuning');
    render(
      <RouterProvider>
        <RunMonitorScreen runId="run-tuning" />
      </RouterProvider>,
    );

    expect(await screen.findByText('Performance tuning')).toBeTruthy();
    expect(screen.queryByText('Tuning fallback recorded')).toBeNull();
    expect(screen.getAllByText('400 particles (4 swarms × 100 per swarm)').length).toBeGreaterThan(0);
    expect(screen.getByText(/cache 2m 00s old/)).toBeTruthy();
    expect(screen.queryByText(/→/)).toBeNull();
    const details = screen.getByText('Performance tuning details').closest('details') as HTMLDetailsElement;
    expect(details.open).toBe(false);
    expect(source).toBeTruthy();
  });

  it('suppresses Performance tuning when no tuning work was performed', async () => {
    const manualRun = {
      ...preparingRun,
      phase: 'preparing',
      status: 'preparing',
      metadata: {},
      warnings: [],
      settings_summary: {
        particle_count_mode: 'manual',
        triton_block_mode: 'manual',
        intensity_triton_blocks: 'default',
        swarms: 2,
        swarm_size: 100,
        total_particles: 200,
        particle_source: 'manual',
      },
    };
    mocks.api.getRun.mockResolvedValue(manualRun);
    mocks.api.getLog.mockRejectedValue(new Error('no log'));
    class FakeEventSource {
      onopen: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      close = vi.fn();
      constructor(_url: string) {}
    }
    vi.stubGlobal('EventSource', FakeEventSource as unknown as typeof EventSource);
    window.history.replaceState(null, '', '/runs/run-tuning');
    render(
      <RouterProvider>
        <RunMonitorScreen runId="run-tuning" />
      </RouterProvider>,
    );

    expect(await screen.findByText(/Preparing — loading structure/)).toBeTruthy();
    expect(screen.queryByText('Performance tuning')).toBeNull();
  });
});
