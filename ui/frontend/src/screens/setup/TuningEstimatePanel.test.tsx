// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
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
    pso: { n_swarms: 2, swarm_size: 100, particle_count_mode: 'manual' },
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
    pso: { n_swarms: 2, swarm_size: 100, particle_count_mode: 'auto_throughput' },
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
        requested_n_swarms: 10,
        requested_swarm_size: 1000,
        requested_particles: 10000,
        selected_n_swarms: 20,
        selected_swarm_size: 1000,
        selected_particles: 20000,
        source: 'cache',
        cache_key: 'cache-key-abcdef-123456',
        cache_age_seconds: 90,
        fallback_reason: null,
        predicted_iteration_seconds: 1.25,
        predicted_throughput: 800,
        peak_memory_bytes: 4_000_000,
        selected_measurement: {
          candidate: 20000,
          throughput: 800,
          step_time_seconds: 0.2,
          predicted_iteration_seconds: 1.25,
          peak_memory_bytes: 4_000_000,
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
              step_time_seconds: 0.5,
              predicted_iteration_seconds: 2.5,
              peak_memory_bytes: 2_000_000,
              succeeded: true,
              failure_reason: null,
            },
            {
              candidate: 20000,
              throughput: 800,
              step_time_seconds: 0.2,
              predicted_iteration_seconds: 1.25,
              peak_memory_bytes: 4_000_000,
              succeeded: true,
              failure_reason: null,
            },
            {
              candidate: 40000,
              throughput: 0,
              step_time_seconds: null,
              predicted_iteration_seconds: null,
              peak_memory_bytes: 7_000_000,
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

async function mountPanel(draft: Draft) {
  mocks.api.getSystem.mockResolvedValue(system);
  mocks.api.getSettingsSchema.mockResolvedValue(schema);
  mocks.api.getExamples.mockResolvedValue([]);
  mocks.api.listPresets.mockResolvedValue([]);
  mocks.api.listWorkspaces.mockResolvedValue([workspace]);
  mocks.api.getWorkspace.mockResolvedValue(workspace);
  mocks.api.getDraft.mockResolvedValue({ draft, version: 1, updated_at: '2026-05-01T00:00:00Z' });
  mocks.api.putDraft.mockResolvedValue({ draft, version: 2, updated_at: '2026-05-01T00:00:00Z' });
  mocks.api.validate.mockResolvedValue(validation);
  mocks.api.listRuns.mockResolvedValue([]);
  render(
    <AppStateProvider>
      <Harness />
    </AppStateProvider>,
  );
  await screen.findByText('Throughput & Triton estimate');
  await waitFor(() => expect(app?.draft).not.toBeNull());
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

describe('TuningEstimatePanel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
    app = null;
  });

  afterEach(() => cleanup());

  it('shows loading, manual no-override result and does not save or mutate the draft', async () => {
    await mountPanel(manualDraft);
    const pending = deferred<TuningEstimateResponse>();
    mocks.api.estimateTuning.mockReturnValue(pending.promise);
    const manualResponse = makeResponse();
    manualResponse.resolution.requested_modes.particle_count_mode = 'manual';
    manualResponse.resolution.particle.requested_mode = 'manual';
    manualResponse.resolution.particle.source = 'manual';
    manualResponse.resolution.particle.selected_n_swarms = 10;
    manualResponse.resolution.particle.selected_swarm_size = 1000;
    manualResponse.resolution.particle.selected_particles = 10000;
    manualResponse.resolution.particle.measurements = { count: 0, succeeded: 0, failed: 0, candidates: [] };

    fireEvent.click(screen.getByRole('button', { name: /Estimate throughput/ }));
    expect(mocks.api.estimateTuning).toHaveBeenCalledWith('ws-1', manualDraft, false);
    expect(await screen.findByText(/Estimating throughput/)).toBeTruthy();

    pending.resolve(manualResponse);
    expect(await screen.findByText(/No population override occurs in manual mode/)).toBeTruthy();
    expect(screen.getByText(/Manual particle-count mode: no probe measurements/)).toBeTruthy();
    expect(mocks.api.putDraft).not.toHaveBeenCalled();
    expect(app?.draft?.settings.pso.particle_count_mode).toBe('manual');
  });

  it('renders candidate measurements, selected highlight, Triton families and warnings', async () => {
    await mountPanel(autoDraft);
    const response = makeResponse();
    response.resolution.warnings = ['Triton block auto-tuning fell back to tested defaults'];
    response.warnings = ['Triton block auto-tuning fell back to tested defaults'];
    mocks.api.estimateTuning.mockResolvedValue(response);

    fireEvent.click(screen.getByRole('button', { name: /Estimate throughput/ }));
    expect(await screen.findByText('10,000 total · 1,000 per swarm × 10 swarms')).toBeTruthy();
    expect(screen.getByText('20,000 total · 1,000 per swarm × 20 swarms')).toBeTruthy();
    expect(
      screen.getByText(
        '10,000 total · 1,000 per swarm × 10 swarms → 20,000 total · 1,000 per swarm × 20 swarms',
      ),
    ).toBeTruthy();
    const selectedRow = document.querySelector('tr[data-selected="true"]');
    expect(selectedRow?.textContent).toContain('Selected');
    expect(selectedRow?.textContent).toContain('20,000');
    expect(screen.getByText(/Out of memory/)).toBeTruthy();
    expect(screen.getByText(/Triton block auto-tuning fell back to tested defaults/)).toBeTruthy();
    expect(screen.getByText(/triton_block_s=64/)).toBeTruthy();
    expect(screen.getByText(/automatic particle-count tuning requires a single CUDA device/i)).toBeTruthy();
  });

  it('recompute forces a fresh probe and replaces the panel result', async () => {
    await mountPanel(autoDraft);
    const first = makeResponse();
    const second = makeResponse();
    second.resolution.particle.selected_n_swarms = 30;
    second.resolution.particle.selected_swarm_size = 1000;
    second.resolution.particle.selected_particles = 30000;
    second.resolution.particle.source = 'probe';
    second.resolution.particle.cache_key = null;
    mocks.api.estimateTuning.mockResolvedValueOnce(first).mockResolvedValueOnce(second);

    fireEvent.click(screen.getByRole('button', { name: /Estimate throughput/ }));
    expect(await screen.findAllByText(/20,000 total · 1,000 per swarm × 20 swarms/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Recompute' }));
    await waitFor(() => expect(mocks.api.estimateTuning).toHaveBeenLastCalledWith('ws-1', autoDraft, true));
    expect(await screen.findAllByText(/30,000 total · 1,000 per swarm × 30 swarms/)).toBeTruthy();
    expect(screen.getAllByText('Fresh probe').length).toBeGreaterThan(0);
  });

  it('shows structured 422 errors without treating them as an estimate', async () => {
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
    fireEvent.click(screen.getByRole('button', { name: /Estimate throughput/ }));
    expect(await screen.findByText('Could not estimate tuning')).toBeTruthy();
    expect(
      screen.getAllByText('Draft has blocking issues. Resolve them before estimating tuning.').length,
    ).toBeGreaterThan(0);
  });

  it('ignores stale responses when the draft changes in flight and flags completed estimates as stale', async () => {
    await mountPanel(autoDraft);
    const pending = deferred<TuningEstimateResponse>();
    mocks.api.estimateTuning.mockReturnValueOnce(pending.promise);
    fireEvent.click(screen.getByRole('button', { name: /Estimate throughput/ }));
    expect(mocks.api.estimateTuning).toHaveBeenCalledTimes(1);

    app?.updateDraft((next) => {
      next.settings.pso.swarm_size = 300;
    });
    pending.resolve(makeResponse());
    await waitFor(() => expect(app?.draft?.settings.pso.swarm_size).toBe(300));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(screen.queryByText(/20,000 total · 1,000 per swarm × 20 swarms/)).toBeNull();
    expect(screen.getByText(/No estimate has been computed for the current draft/)).toBeTruthy();

    mocks.api.estimateTuning.mockResolvedValueOnce(makeResponse());
    fireEvent.click(screen.getByRole('button', { name: /Estimate throughput/ }));
    expect(await screen.findAllByText(/20,000 total · 1,000 per swarm × 20 swarms/)).toBeTruthy();
    app?.updateDraft((next) => {
      next.settings.pso.swarm_size = 400;
    });
    expect(await screen.findByText('Estimate is from an earlier draft')).toBeTruthy();
    expect(screen.queryByText(/20,000 total · 1,000 per swarm × 20 swarms/)).toBeNull();
  });
});
