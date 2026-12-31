// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { RouterProvider } from '../../router';
import { ReviewStep } from './ReviewStep';
import { tuningDraftKey, tuningPerformanceKey } from '../../tuning';
import type {
  Draft,
  RunSnapshot,
  SettingsSchema,
  TuningEstimateResponse,
  TuningResolution,
  ValidationResult,
} from '../../types';

const mocks = vi.hoisted(() => ({
  api: { listRuns: vi.fn() },
  state: { value: {} as Record<string, any> },
}));

vi.mock('../../api', () => ({ api: mocks.api }));

vi.mock('../../state', () => ({ useApp: () => mocks.state.value }));

const baseSettings = {
  run: { n_GALLOP_runs: 2, n_GALLOP_iters: 10, seed: 7, device: 'cuda:0' },
  structure: { ignore_H_atoms: true, temperature: 0 },
  calculation: { reflection_percentage: 100 },
  optimiser: { n_LO_iters: 25, restraints: [] },
  pso: { n_swarms: 2, swarm_size: 100, particle_count_mode: 'manual' },
  backend: { triton_block_mode: 'manual', intensity_triton_blocks: 'default', triton_block_s: 128 },
};

const draft: Draft = {
  source: 'upload',
  example_id: null,
  program: 'GSAS-II',
  files: [
    {
      file_id: 'gpx-1',
      original_name: 'first.gpx',
      role: 'primary',
      size: 10,
      sha256: 'hash-one',
      kind: 'gsas_gpx_pickle',
      source: 'upload',
    },
    {
      file_id: 'gpx-2',
      original_name: 'second.gpx',
      role: 'supporting',
      size: 20,
      sha256: 'hash-two',
      kind: 'gsas_gpx_pickle',
      source: 'upload',
    },
  ],
  settings: baseSettings,
  launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
};

const schema = {
  sections: [
    {
      id: 'pso',
      title: 'Search population',
      description: '',
      fields: [
        {
          path: 'pso.swarm_size',
          section: 'pso',
          key: 'swarm_size',
          label: 'Particles per swarm',
          description: '',
          level: 'standard',
          kind: 'int',
          default: 1000,
        },
      ],
    },
  ],
  defaults: { pso: { swarm_size: 1000 } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: ['pso.swarm_size'],
} as unknown as SettingsSchema;

const validation: ValidationResult = {
  ready: true,
  issues: [],
  structure: null,
  derived_name: '',
  slug: '',
  planned: { n_GALLOP_runs: 2, n_GALLOP_iters: 10, n_LO_iters: 25, total_iterations: 20, device: 'cuda:0', resolved_backend: 'fused' },
  changed_fields: [],
};

const activeRun = {
  id: 'run-active',
  workspace_id: 'ws-1',
  name: 'Active run',
  slug: 'active-run',
  status: 'running',
  phase: 'running',
  created_at: '2026-05-01T10:00:00Z',
  run_index: 1,
  total_runs: 1,
  iteration: 2,
  total_iterations: 10,
  elapsed_seconds: 10,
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
} as unknown as RunSnapshot;

const resolution: TuningResolution = {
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
    n_swarms: 4,
    swarm_size: 100,
    total_particles: 400,
    cache_key: 'learned-key',
    cache_age_seconds: 60,
    fallback_reason: null,
    predicted_iteration_seconds: 2.5,
    predicted_iteration_scope: 'local_optimisation_phase',
    predicted_throughput: 160,
    peak_memory_bytes: 1000,
    stop_reason: 'completed',
    probe_elapsed_seconds: 5,
    probe_triton: { triton_block_s: 64, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
    run_triton: { triton_block_s: 64, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
    triton_config_matches_run: true,
    selected_measurement: null,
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
        source: 'cache',
        requested_mode: 'auto',
        cache_key: 'triton-key',
        cache_age_seconds: 30,
        fallback_reason: null,
        selected_candidate: 64,
        selected_step_seconds: 0.2,
        predicted_step_seconds: 0.2,
        predicted_iteration_seconds: 1.0,
        predicted_throughput: 500,
        measurements: { count: 0, succeeded: 0, failed: 0, candidates: [] },
      },
    },
  },
  warnings: [],
};

function autoDraft(): Draft {
  return {
    ...draft,
    settings: {
      ...baseSettings,
      pso: { n_swarms: 2, swarm_size: 100, particle_count_mode: 'auto_throughput' },
      backend: { triton_block_mode: 'auto', intensity_triton_blocks: 'auto', triton_block_s: 128 },
    },
  };
}

function stateWith(overrides: Record<string, any> = {}) {
  return {
    draft,
    updateDraft: vi.fn(),
    validation,
    schema,
    system: null,
    activeRun,
    workspaceId: 'ws-1',
    tuningEstimate: null,
    tuningEstimateLoading: false,
    tuningEstimateError: null,
    tuningEstimateIssues: [],
    estimateTuning: vi.fn(),
    ...overrides,
  };
}

function renderReview(stateOverrides: Record<string, any> = {}, onEdit: (step: string) => void = () => undefined) {
  mocks.state.value = stateWith(stateOverrides);
  render(
    <RouterProvider>
      <ReviewStep
        onEdit={onEdit}
        onBack={() => undefined}
        onLaunch={() => undefined}
        onSavePreset={() => undefined}
        launching={false}
        launchError={null}
        launchIssues={[]}
      />
    </RouterProvider>,
  );
}

describe('ReviewStep acknowledgements, queue notice and run summary', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
  });

  afterEach(() => cleanup());

  it('acknowledges all current gpx files by hash and explains automatic queueing', async () => {
    const onLaunch = vi.fn();
    let updatedAcknowledgements: string[] = [];
    mocks.state.value = stateWith({
      activeRun: { ...activeRun, workspace_id: 'ws-2' },
      updateDraft: vi.fn((mutator: (next: Draft) => void) => {
        const next = structuredClone(draft);
        mutator(next);
        updatedAcknowledgements = next.acknowledgements;
      }),
    });
    render(
      <RouterProvider>
        <ReviewStep
          onEdit={() => undefined}
          onBack={() => undefined}
          onLaunch={onLaunch}
          onSavePreset={() => undefined}
          launching={false}
          launchError={null}
          launchIssues={[]}
        />
      </RouterProvider>,
    );

    expect(await screen.findByText(/queues this run behind the active run/)).toBeTruthy();
    expect(screen.getByText(/in another workspace/)).toBeTruthy();
    expect(screen.queryByText(/run concurrently/)).toBeNull();

    const checkbox = screen.getByRole('checkbox', { name: /Files: first\.gpx, second\.gpx/ });
    expect((checkbox as HTMLInputElement).checked).toBe(false);
    fireEvent.click(checkbox);
    expect(updatedAcknowledgements).toEqual(['gsas_pickle:hash-one', 'gsas_pickle:hash-two']);

    fireEvent.click(screen.getByRole('button', { name: 'Launch run' }));
    expect(onLaunch).toHaveBeenCalledTimes(1);
    expect(onLaunch).toHaveBeenCalledWith();
  });

  it('shows a full-width How this will run strip for auto modes without auto-running an estimate', async () => {
    renderReview({ draft: autoDraft(), workspaceId: 'ws-1', tuningEstimate: null });
    expect(await screen.findByText('How this will run')).toBeTruthy();
    expect(screen.queryByText('Tuning & auto-resolution')).toBeNull();
    expect(screen.queryByText('Throughput & Triton estimate')).toBeNull();
    expect(screen.getAllByText('Auto — pending (100 per swarm)').length).toBeGreaterThan(0);
    expect(screen.getByText(/Performance tuning: Auto/)).toBeTruthy();
    expect(screen.getByText('No performance estimate yet')).toBeTruthy();
    expect(screen.getByText(/Automatic particle count and CUDA kernel block sizes resolve during run preparation/)).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Details' })).toBeTruthy();
    expect(mocks.state.value.estimateTuning).not.toHaveBeenCalled();
  });

  it('shows resolved effective values and source in the strip and reuses details in the drawer', async () => {
    const auto = autoDraft();
    const response: TuningEstimateResponse = {
      resolution,
      warnings: [],
      settings_summary: {},
    };
    renderReview({
      draft: auto,
      workspaceId: 'ws-1',
      tuningEstimate: { workspaceId: 'ws-1', draftKey: tuningPerformanceKey(auto), response },
    });

    expect(await screen.findByText('400 particles (4 swarms × 100 per swarm)')).toBeTruthy();
    expect(screen.getAllByText('Cache').length).toBeGreaterThan(0);
    expect(screen.getByText(/Estimated local-optimisation time ≈ 50s \(local phase\)/)).toBeTruthy();
    expect(screen.getByText(/2.5s estimated local-optimisation time per iteration/)).toBeTruthy();
    expect(screen.queryByText(/→/)).toBeNull();
    // Effective run plan uses the shared particle summary, not a requested total.
    const planCard = screen.getByRole('heading', { name: 'Effective run plan' }).closest('section') as HTMLElement;
    expect(within(planCard).getByText(/400 particles \(4 swarms × 100 per swarm\)/)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Details' }));
    const dialog = await screen.findByRole('dialog');
    expect(within(dialog).getByText('Performance check')).toBeTruthy();
    expect(within(dialog).getByRole('button', { name: 'Estimate' })).toBeTruthy();
    expect(within(dialog).getByRole('button', { name: 'Recompute ignoring cache' })).toBeTruthy();
    expect(mocks.state.value.estimateTuning).not.toHaveBeenCalled();
  });

  it('marks a stale estimate as stale and does not present stale resolution values as effective', async () => {
    const auto = autoDraft();
    const response: TuningEstimateResponse = { resolution, warnings: [], settings_summary: {} };
    const modified: Draft = {
      ...auto,
      settings: { ...auto.settings, pso: { ...auto.settings.pso, swarm_size: 200 } },
    };
    renderReview({
      draft: modified,
      workspaceId: 'ws-1',
      tuningEstimate: { workspaceId: 'ws-1', draftKey: tuningPerformanceKey(auto), response },
    });
    expect(await screen.findByText(/previous performance estimate is stale/)).toBeTruthy();
    expect(screen.queryByText(/400 particles \(4 swarms × 100 per swarm\)/)).toBeNull();
    expect(screen.getAllByText('Auto — pending (200 per swarm)').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Stale estimate').length).toBeGreaterThan(0);
    expect(screen.getByText('Stale kernel estimate')).toBeTruthy();
    expect(screen.getByText(/Total LO-time estimate is stale/)).toBeTruthy();
  });

  it('de-duplicates tuning warnings from the generic warnings card', async () => {
    const auto = autoDraft();
    const tuningMessage =
      'Automatic CUDA kernel sample block size tuning is unavailable for this run: the resolved device (cpu) is not CUDA; tested defaults will be used without probing.';
    const validationWithTuning: ValidationResult = {
      ...validation,
      issues: [
        {
          path: 'backend.triton_block_mode',
          severity: 'warning',
          code: 'triton_auto_fallback',
          message: tuningMessage,
        },
        {
          path: 'pso.n_swarms',
          severity: 'warning',
          code: 'event_never_triggers',
          message: 'All-swarm global update will never trigger.',
        },
      ],
    };
    renderReview({ draft: auto, validation: validationWithTuning });
    expect(await screen.findByText(tuningMessage)).toBeTruthy();
    expect(screen.getAllByText(tuningMessage)).toHaveLength(1);
    const warningsCard = screen.getByRole('heading', { name: 'Warnings & notes' }).closest('section') as HTMLElement;
    expect(within(warningsCard).queryByText(tuningMessage)).toBeNull();
    expect(within(warningsCard).getByText('All-swarm global update will never trigger.')).toBeTruthy();
    expect(within(warningsCard).getByText(/Performance-tuning notes are shown once/)).toBeTruthy();
  });

  it('routes launch-option and restraint-weight issues to the step that renders the control', async () => {
    const onEdit = vi.fn();
    const navigationValidation: ValidationResult = {
      ...validation,
      ready: false,
      issues: [
        {
          path: 'launch.memory_opt',
          severity: 'warning',
          code: 'memory_warmup_note',
          message: 'Memory warm-up note.',
        },
        {
          path: 'optimiser.restraint_weight_type',
          severity: 'error',
          code: 'invalid_restraint_weight',
          message: 'Invalid restraint weight type.',
        },
      ],
    };
    renderReview({ validation: navigationValidation }, onEdit);
    fireEvent.click(await screen.findByText('Invalid restraint weight type.'));
    expect(onEdit).toHaveBeenLastCalledWith('structure');
    fireEvent.click(screen.getByText('Memory warm-up note.'));
    expect(onEdit).toHaveBeenLastCalledWith('settings');
  });

  it('shows DW annealing sigma values and additive boost equivalents in the effective run plan', async () => {
    const dwDraft: Draft = {
      ...draft,
      settings: {
        ...baseSettings,
        calculation: {
          reflection_percentage: 100,
          include_dw_factors: true,
          dw_annealing_enabled: true,
          dw_annealing_schedule: 'cosine',
          dw_annealing_start_sigma: 0.5,
          dw_annealing_end_sigma: 0.25,
        },
      },
    };
    renderReview({ draft: dwDraft });
    expect(await screen.findByText(/cosine σ 0\.50 Å ≈ 19\.7 Å² → 0\.25 Å ≈ 4\.9 Å²/)).toBeTruthy();
  });

  it('includes launch options and hidden-by-detail tags in the changed settings drawer', async () => {
    const changedDraft: Draft = {
      ...draft,
      settings: { ...baseSettings, pso: { ...baseSettings.pso, swarm_size: 50 } },
      launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: true },
    };
    renderReview({ draft: changedDraft, schema });
    fireEvent.click(screen.getByRole('button', { name: /View changed settings \(2\)/ }));
    const dialog = await screen.findByRole('dialog');
    expect(within(dialog).getByText('Particles per swarm')).toBeTruthy();
    expect(within(dialog).getByText('Memory warm-up')).toBeTruthy();
    expect(within(dialog).getByText('launch.memory_opt')).toBeTruthy();
    expect(within(dialog).getByText('Hidden at standard')).toBeTruthy();
    expect(within(dialog).getAllByText('Launch option')).toHaveLength(1);
  });
});
