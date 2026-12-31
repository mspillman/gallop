// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { RouterProvider } from '../../router';
import { AppStateProvider, useApp } from '../../state';
import { TuningEstimatePanel } from './TuningEstimatePanel';
import type {
  Draft,
  SettingsSchema,
  SystemInfo,
  TuningEstimateResponse,
  ValidationResult,
  WorkspaceOverview,
} from '../../types';

const mocks = vi.hoisted(() => {
  class MockApiError extends Error {
    status = 0;
    issues: any[] = [];
    extra = {};
    constructor(message: string, status = 0, issues: any[] = [], extra: Record<string, any> = {}) {
      super(message);
      this.name = 'ApiError';
      this.status = status;
      this.issues = issues;
      this.extra = extra;
    }
  }
  return {
    api: {
      getSystem: vi.fn(),
      getSettingsSchema: vi.fn(),
      getExamples: vi.fn(),
      listPresets: vi.fn(),
      listWorkspaces: vi.fn(),
      getWorkspace: vi.fn(),
      getDraft: vi.fn(),
      putDraft: vi.fn(),
      validate: vi.fn(),
      listRuns: vi.fn(),
      estimateTuning: vi.fn(),
    },
    MockApiError,
  };
});

vi.mock('../../api', () => ({ api: mocks.api, ApiError: mocks.MockApiError }));

const schema = {
  sections: [],
  defaults: { pso: { particle_count_mode: 'manual' } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: [],
} as unknown as SettingsSchema;

const manualDraft: Draft = {
  source: 'upload',
  example_id: null,
  program: 'DASH',
  files: [],
  settings: {
    run: { n_GALLOP_runs: 2, n_GALLOP_iters: 100 },
    optimiser: { n_LO_iters: 25 },
    pso: { n_swarms: 2, swarm_size: 100, particle_count_mode: 'manual', auto_probe_seconds: 30 },
    backend: { triton_block_mode: 'manual', intensity_triton_blocks: 'default', triton_block_s: 128 },
  },
  launch: { structure_name: 'Test structure', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
};

const autoDraft: Draft = {
  ...manualDraft,
  settings: {
    ...manualDraft.settings,
    pso: { n_swarms: 2, swarm_size: 100, particle_count_mode: 'auto_throughput', auto_probe_seconds: 30 },
    backend: { triton_block_mode: 'auto', intensity_triton_blocks: 'auto', triton_block_s: 128 },
  },
};

const workspace = {
  id: 'ws-1',
  name: 'Default',
  path: '/tmp/ws-1',
  is_default: true,
  created_at: '2026-05-01T00:00:00Z',
  uploads: [],
} as unknown as WorkspaceOverview;

const system = {
  workspace_root: '/tmp',
  default_workspace: 'ws-1',
  cuda_available: true,
  device_count: 1,
  devices: [{ index: 0, name: 'Test GPU', total_memory_bytes: 8_000_000_000, capability: '8.6', available: true }],
  default_backend: { resolved: 'fused', device: 'cuda:0', notes: [] },
  runtime: { python: '3.11', platform: 'linux', torch: '2.0', gallop: '0.1' },
  triton: { available: true, version: '3.0' },
  compile: { available: false, disabled_in_process: false },
  env_overrides: {},
  app: { name: 'GALLOP', version: '0.1', ui_version: '0.1' },
  server: { host: '127.0.0.1', port: 8765, loopback: true, bind_host: '127.0.0.1' },
  ui_limits: {},
  default_device: 'cuda:0',
} as unknown as SystemInfo;

const validation: ValidationResult = {
  ready: true,
  issues: [],
  structure: null,
  derived_name: 'Test structure',
  slug: 'test-structure',
  planned: {},
  changed_fields: [],
};

function makeResponse(overrides: Partial<TuningEstimateResponse> = {}): TuningEstimateResponse {
  return {
    resolution: {
      requested_modes: {
        particle_count_mode: 'auto_throughput',
        triton_block_mode: 'auto',
        intensity_triton_blocks: 'auto',
      },
      cache_dir_present: true,
      cache_dir: '/tmp/ws-1/tuning_cache',
      tuning_performed: true,
      particle: {
        requested_mode: 'auto_throughput',
        source: 'cache',
        n_swarms: 20,
        swarm_size: 1000,
        total_particles: 20000,
        cache_key: 'cache-key-abcdef-123456',
        cache_age_seconds: 90,
        fallback_reason: null,
        predicted_iteration_seconds: 1.25,
        predicted_iteration_scope: 'local_optimisation_phase',
        predicted_throughput: 800,
        peak_memory_bytes: 4_000_000,
        stop_reason: 'plateau',
        probe_elapsed_seconds: 12.5,
        probe_triton: { triton_block_s: 64, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
        run_triton: { triton_block_s: 64, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
        triton_config_matches_run: true,
        selected_measurement: {
          candidate: 20000,
          throughput: 800,
          step_time_seconds: 0.05,
          predicted_iteration_seconds: 1.25,
          peak_memory_bytes: 4_000_000,
          sample_count: 15,
          step_time_mad_seconds: 0.002,
          step_time_range_seconds: 0.01,
          succeeded: true,
          failure_reason: null,
        },
        measurements: {
          count: 3,
          succeeded: 2,
          failed: 1,
          candidates: [
            {
              candidate: 10000,
              throughput: 500,
              step_time_seconds: 0.02,
              predicted_iteration_seconds: 0.5,
              peak_memory_bytes: 2_000_000,
              sample_count: 15,
              step_time_mad_seconds: 0.001,
              step_time_range_seconds: 0.004,
              succeeded: true,
              failure_reason: null,
            },
            {
              candidate: 20000,
              throughput: 800,
              step_time_seconds: 0.05,
              predicted_iteration_seconds: 1.25,
              peak_memory_bytes: 4_000_000,
              sample_count: 15,
              step_time_mad_seconds: 0.002,
              step_time_range_seconds: 0.01,
              succeeded: true,
              failure_reason: null,
            },
            {
              candidate: 40000,
              throughput: 0,
              step_time_seconds: null,
              predicted_iteration_seconds: null,
              peak_memory_bytes: 7_000_000,
              sample_count: null,
              step_time_mad_seconds: null,
              step_time_range_seconds: null,
              succeeded: false,
              failure_reason: 'Out of memory',
            },
          ],
        },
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
            source: 'probe',
            requested_mode: 'auto',
            cache_key: null,
            cache_age_seconds: null,
            fallback_reason: null,
            selected_candidate: 64,
            selected_step_seconds: 0.11,
            predicted_step_seconds: 0.11,
            predicted_iteration_seconds: 0.9,
            predicted_throughput: 900,
            measurements: { count: 1, succeeded: 1, failed: 0, candidates: [] },
          },
        },
      },
      probe_budgets: {
        particle_probe_seconds: 30,
        cuda_kernel_candidate_timeout_seconds: 20,
        cuda_kernel_family_probe_time_budget_seconds: 120,
        cuda_kernel_probe_warmup: 2,
        cuda_kernel_probe_repeats: 5,
      },
      warnings: [],
    },
    warnings: [],
    settings_summary: {},
    ...overrides,
  };
}

let app: ReturnType<typeof useApp> | null = null;
function Harness() {
  app = useApp();
  return <TuningEstimatePanel />;
}

async function mountPanel(draft: Draft, validationResult: ValidationResult = validation, runs: unknown[] = []) {
  mocks.api.getSystem.mockResolvedValue(system);
  mocks.api.getSettingsSchema.mockResolvedValue(schema);
  mocks.api.getExamples.mockResolvedValue([]);
  mocks.api.listPresets.mockResolvedValue([]);
  mocks.api.listWorkspaces.mockResolvedValue([workspace]);
  mocks.api.getWorkspace.mockResolvedValue(workspace);
  mocks.api.getDraft.mockResolvedValue({ draft, version: 1, updated_at: '2026-05-01T00:00:00Z' });
  mocks.api.putDraft.mockResolvedValue({ draft, version: 2, updated_at: '2026-05-01T00:00:00Z' });
  mocks.api.validate.mockResolvedValue(validationResult);
  mocks.api.listRuns.mockResolvedValue(runs);
  render(
    <RouterProvider>
      <AppStateProvider>
        <Harness />
      </AppStateProvider>
    </RouterProvider>,
  );
  await screen.findByText('Performance check');
  await waitFor(() => expect(app?.draft).not.toBeNull());
  await waitFor(() => expect(app?.validation).not.toBeNull());
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe('TuningEstimatePanel (Performance check)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
    window.history.replaceState(null, '', '/setup/settings');
    app = null;
  });

  afterEach(() => cleanup());

  it('does not auto-run an estimate, labels probe cost and shows requested baseline', async () => {
    await mountPanel(autoDraft);
    expect(mocks.api.estimateTuning).not.toHaveBeenCalled();
    expect(
      screen.getByText(/Resolves automatic particle count and CUDA kernel block sizes/),
    ).toBeTruthy();
    expect(
      screen.getByText(/Particle probing uses a best-effort auto_probe_seconds budget/),
    ).toBeTruthy();
    expect(screen.getByText(/checked between probe steps and candidates/)).toBeTruthy();
    expect(screen.getByText(/CUDA kernel block tuning may additionally probe and cache on first use/)).toBeTruthy();
    expect(screen.queryByText(/Takes up to ~30 s/)).toBeNull();
    expect(
      screen.getByText(/Stop waiting stops waiting for this estimate; a server-side probe already in flight/),
    ).toBeTruthy();
    expect(screen.getByText(/Auto — pending \(100 per swarm\)/)).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Estimate' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Recompute ignoring cache' })).toBeTruthy();
    expect(screen.getByText(/Estimate reuses cached probe results/)).toBeTruthy();
    expect(screen.queryByText(/No performance estimate has been computed/)).toBeTruthy();
  });

  it('runs Estimate with cache reuse, shows summary and keeps measurement details behind disclosure', async () => {
    await mountPanel(autoDraft);
    const pending = deferred<TuningEstimateResponse>();
    mocks.api.estimateTuning.mockReturnValue(pending.promise);
    const response = makeResponse();
    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }));
    expect(mocks.api.estimateTuning.mock.calls[0].slice(0, 3)).toEqual(['ws-1', autoDraft, false]);
    expect(mocks.api.estimateTuning.mock.calls[0][3]).toBeInstanceOf(AbortSignal);
    expect(await screen.findByText(/Estimating performance for this structure and device/)).toBeTruthy();

    pending.resolve(response);
    expect((await screen.findAllByText('20,000 particles (20 swarms × 1,000 per swarm)')).length).toBeGreaterThan(0);
    expect(screen.getAllByText('800 particles/s per local step').length).toBeGreaterThan(0);
    expect(screen.getAllByText('1.3s').length).toBeGreaterThan(0);
    expect(
      screen.getAllByText((_, element) => element?.tagName === 'DD' && /≈ 4m 10s for 200 iterations/.test(element.textContent ?? '')).length,
    ).toBeGreaterThan(0);
    expect(screen.getAllByText(/local-optimisation phase only; excludes LR search and PSO updates/).length).toBeGreaterThan(0);
    expect(screen.getAllByText('3.8 MB').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Stopped at throughput plateau').length).toBeGreaterThan(0);
    expect(screen.getAllByText('15 samples · MAD 2 ms · range 10 ms').length).toBeGreaterThan(0);
    expect(screen.getAllByText(/cache-key-abcdef-123… · age 1m 30s/).length).toBeGreaterThan(0);
    expect(screen.queryByText(/→/)).toBeNull();
    expect(screen.queryByText(/Triton/)).toBeNull();

    const disclosure = screen.getByText('How these numbers were measured').closest('details') as HTMLDetailsElement;
    expect(disclosure.open).toBe(false);
    expect(within(disclosure).getByText(/Out of memory/)).toBeTruthy();
    expect(within(disclosure).getByText('20,000')).toBeTruthy();
    const selectedRow = disclosure.querySelector('tr[data-selected="true"]');
    expect(selectedRow?.textContent).toContain('Selected');
    expect(within(disclosure).getByText(/triton_block_s=64/)).toBeTruthy();
    expect(within(disclosure).getByText(/Help: performance tuning/)).toBeTruthy();
    expect(mocks.api.putDraft).not.toHaveBeenCalled();
    expect(app?.draft?.settings.pso.particle_count_mode).toBe('auto_throughput');
  });

  it('displays particle and CUDA kernel probe budgets from the backend resolution payload', async () => {
    await mountPanel(autoDraft);
    const response = makeResponse();
    response.resolution.probe_budgets = {
      particle_probe_seconds: 45,
      cuda_kernel_candidate_timeout_seconds: 20,
      cuda_kernel_family_probe_time_budget_seconds: 120,
      cuda_kernel_probe_warmup: 2,
      cuda_kernel_probe_repeats: 5,
    };
    mocks.api.estimateTuning.mockResolvedValue(response);
    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }));
    await screen.findAllByText('20,000 particles (20 swarms × 1,000 per swarm)');
    expect(screen.getByText(/currently 45s/)).toBeTruthy();
    expect(screen.getByText(/up to 2m 00s per kernel family/)).toBeTruthy();
  });

  it('shows manual no-override details and probe/run config mismatch warnings', async () => {
    await mountPanel(manualDraft);
    const manualResponse = makeResponse();
    manualResponse.resolution.requested_modes.particle_count_mode = 'manual';
    manualResponse.resolution.particle.requested_mode = 'manual';
    manualResponse.resolution.particle.source = 'manual';
    manualResponse.resolution.particle.n_swarms = 2;
    manualResponse.resolution.particle.swarm_size = 100;
    manualResponse.resolution.particle.total_particles = 200;
    manualResponse.resolution.particle.stop_reason = null;
    manualResponse.resolution.particle.selected_measurement = null;
    manualResponse.resolution.particle.measurements = { count: 0, succeeded: 0, failed: 0, candidates: [] };
    manualResponse.resolution.particle.triton_config_matches_run = false;
    manualResponse.resolution.particle.run_triton = {
      triton_block_s: 128,
      intensity_blocks: [128, 16, 128, 8],
      fast_trig: true,
    };
    mocks.api.estimateTuning.mockResolvedValue(manualResponse);

    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }));
    expect((await screen.findAllByText('200 particles (2 swarms × 100 per swarm)')).length).toBeGreaterThan(0);
    expect(screen.getByText('Manual tuning requested')).toBeTruthy();
    const disclosure = screen.getByText('How these numbers were measured').closest('details') as HTMLDetailsElement;
    disclosure.open = true;
    fireEvent(disclosure, new Event('toggle'));
    expect(disclosure.open).toBe(true);
    expect(screen.getAllByText(/Probe and run CUDA kernel blocks differ/)).toHaveLength(1);
    expect(within(disclosure).getByText(/No population override occurs in manual mode/)).toBeTruthy();
    expect(within(disclosure).getByText(/Manual particle count: no probe measurements/)).toBeTruthy();
  });

  it('Recompute ignoring cache forces a fresh probe and replaces the shown result', async () => {
    await mountPanel(autoDraft);
    const first = makeResponse();
    const second = makeResponse();
    second.resolution.particle.source = 'probe';
    second.resolution.particle.n_swarms = 30;
    second.resolution.particle.total_particles = 30000;
    second.resolution.particle.cache_key = null;
    mocks.api.estimateTuning.mockResolvedValueOnce(first).mockResolvedValueOnce(second);

    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }));
    expect((await screen.findAllByText('20,000 particles (20 swarms × 1,000 per swarm)')).length).toBeGreaterThan(0);
    fireEvent.click(screen.getByRole('button', { name: 'Recompute ignoring cache' }));
    await waitFor(() =>
      expect(mocks.api.estimateTuning.mock.calls.at(-1)?.slice(0, 3)).toEqual(['ws-1', autoDraft, true]),
    );
    expect((await screen.findAllByText('30,000 particles (30 swarms × 1,000 per swarm)')).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Fresh probe/).length).toBeGreaterThan(0);
  });

  it('disables Estimate and Recompute while blocking validation issues remain', async () => {
    const blocked: ValidationResult = {
      ...validation,
      ready: false,
      issues: [
        {
          path: 'files',
          severity: 'error',
          code: 'missing_primary',
          message: 'Upload a primary data file.',
        },
      ],
    };
    await mountPanel(autoDraft, blocked);
    expect((screen.getByRole('button', { name: 'Estimate' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Recompute ignoring cache' }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(/Resolve blocking issues before estimating performance/)).toBeTruthy();
  });

  it('keeps the last estimate visible and marks it stale only for performance-relevant changes', async () => {
    await mountPanel(autoDraft);
    mocks.api.estimateTuning.mockResolvedValue(makeResponse());
    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }));
    expect((await screen.findAllByText('20,000 particles (20 swarms × 1,000 per swarm)')).length).toBeGreaterThan(0);

    app?.updateDraft((next) => {
      next.launch.structure_name = 'Renamed harmless structure';
      next.settings.run.seed = 7;
      next.settings.run.n_GALLOP_runs = 5;
    });
    await waitFor(() => expect(app?.draft?.launch.structure_name).toBe('Renamed harmless structure'));
    expect(screen.queryByText('Estimate is stale')).toBeNull();
    expect(screen.getAllByText('20,000 particles (20 swarms × 1,000 per swarm)').length).toBeGreaterThan(0);

    app?.updateDraft((next) => {
      next.settings.pso.swarm_size = 300;
    });
    expect(await screen.findByText('Estimate is stale')).toBeTruthy();
    expect(screen.getAllByText('20,000 particles (20 swarms × 1,000 per swarm)').length).toBeGreaterThan(0);
    expect(screen.queryByText(/No performance estimate has been computed/)).toBeNull();
    expect(screen.getByText(/Performance-relevant settings changed after this estimate/)).toBeTruthy();

    app?.updateDraft((next) => {
      next.settings.pso.auto_probe_seconds = 60;
    });
    expect(await screen.findByText(/currently 1m 00s/)).toBeTruthy();
    expect(screen.queryByText(/currently 30s/)).toBeNull();
  });

  it('disables Estimate and Recompute and warns while a queued run exists in another workspace', async () => {
    const queuedRun = {
      id: 'run-queued',
      workspace_id: 'ws-2',
      name: 'Queued run',
      slug: 'queued-run',
      status: 'queued',
      phase: 'queued',
      created_at: '2026-05-01T10:00:00Z',
      run_index: 1,
      total_runs: 1,
      iteration: 0,
      total_iterations: 1,
      elapsed_seconds: 0,
      metadata: {},
      warnings: [],
      markers: [],
      artifacts: [],
      events_revision: 0,
      cancel_requested: false,
      provenance: { input_files: [], request: {}, settings: {}, launch: {}, metadata: {}, warnings: [], h_torsion_override: false },
      series: [],
      settings_summary: {},
      input_hashes: {},
    };
    await mountPanel(autoDraft, validation, [queuedRun]);
    await waitFor(() => expect((screen.getByRole('button', { name: 'Estimate' }) as HTMLButtonElement).disabled).toBe(true));
    expect((screen.getByRole('button', { name: 'Recompute ignoring cache' }) as HTMLButtonElement).disabled).toBe(true);
    expect(await screen.findByText('A run is active or queued')).toBeTruthy();
    expect(screen.getByText(/\(in another workspace\)/)).toBeTruthy();
    expect(screen.getAllByText(/Performance probing is disabled/).length).toBeGreaterThan(0);
  });

  it('surfaces a structured 409 active-run conflict as a warning and re-enables actions', async () => {
    await mountPanel(autoDraft);
    mocks.api.estimateTuning.mockRejectedValue(
      new mocks.MockApiError(
        'A GPU run (run-active) is running. Wait for it to finish or cancel it before estimating performance tuning.',
        409,
        [
          {
            path: 'run.device',
            severity: 'error',
            code: 'gpu_run_active',
            message:
              'A GPU run (run-active) is running. Wait for it to finish or cancel it before estimating performance tuning.',
            action: 'Wait for the active or queued GPU run to finish or cancel it, then estimate again.',
          },
        ],
        { code: 'gpu_run_active', active_run_id: 'run-active', active_run_status: 'running' },
      ),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }));
    expect(await screen.findByText('Performance check unavailable')).toBeTruthy();
    expect(
      screen.getAllByText(
        'A GPU run (run-active) is running. Wait for it to finish or cancel it before estimating performance tuning.',
      ).length,
    ).toBeGreaterThan(0);
    expect(
      screen.getByText('Wait for the active or queued GPU run to finish or cancel it, then estimate again.'),
    ).toBeTruthy();
    await waitFor(() => expect((screen.getByRole('button', { name: 'Estimate' }) as HTMLButtonElement).disabled).toBe(false));
  });

  it('shows each tuning warning once across the panel banner and measurement details', async () => {
    await mountPanel(autoDraft);
    const response = makeResponse({
      warnings: ['CUDA kernel fallback warning', 'Extra tuning warning'],
    });
    response.resolution.warnings = ['CUDA kernel fallback warning'];
    mocks.api.estimateTuning.mockResolvedValue(response);
    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }));
    await screen.findAllByText('20,000 particles (20 swarms × 1,000 per swarm)');
    expect(screen.getAllByText('CUDA kernel fallback warning')).toHaveLength(1);
    expect(screen.getAllByText('Extra tuning warning')).toHaveLength(1);
    const disclosure = screen.getByText('How these numbers were measured').closest('details') as HTMLDetailsElement;
    expect(within(disclosure).queryByText('CUDA kernel fallback warning')).toBeNull();
  });

  it('stops waiting for an in-flight estimate by aborting its browser request', async () => {
    await mountPanel(autoDraft);
    const pending = deferred<TuningEstimateResponse>();
    mocks.api.estimateTuning.mockReturnValue(pending.promise);
    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }));
    expect(await screen.findByText(/Estimating performance for this structure and device/)).toBeTruthy();
    const signal = mocks.api.estimateTuning.mock.calls[0][3] as AbortSignal;
    fireEvent.click(screen.getByRole('button', { name: 'Stop waiting' }));
    await waitFor(() => expect(signal.aborted).toBe(true));
    await waitFor(() =>
      expect(screen.queryByText(/Estimating performance for this structure and device/)).toBeNull(),
    );
  });

  it('flushes pending draft saves and navigates in-app from the analytics help link', async () => {
    await mountPanel(manualDraft);
    mocks.api.estimateTuning.mockResolvedValue(makeResponse());
    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }));
    await screen.findAllByText('20,000 particles (20 swarms × 1,000 per swarm)');
    fireEvent.click(screen.getByText('Help: performance tuning'));
    await waitFor(() => expect(mocks.api.putDraft).toHaveBeenCalled());
    expect(window.location.pathname).toBe('/help/results');
  });

  it('shows structured estimate errors without treating them as an estimate', async () => {
    await mountPanel(autoDraft);
    mocks.api.estimateTuning.mockRejectedValue(
      new mocks.MockApiError('Draft has blocking issues. Resolve them before estimating tuning.', 422, [
        {
          path: 'pso.particle_count_mode',
          severity: 'error',
          code: 'particle_tuning_unsupported',
          message: 'Draft has blocking issues. Resolve them before estimating tuning.',
        },
      ]),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Estimate' }));
    expect(await screen.findByText('Could not estimate performance')).toBeTruthy();
    expect(
      screen.getAllByText('Draft has blocking issues. Resolve them before estimating tuning.').length,
    ).toBeGreaterThan(0);
  });
});
