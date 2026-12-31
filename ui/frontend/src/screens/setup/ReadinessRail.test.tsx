// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ReadinessRail } from './ReadinessRail';
import { tuningPerformanceKey } from '../../tuning';
import type { Draft, RunSnapshot, SettingsSchema, TuningResolution, ValidationResult } from '../../types';

const mocks = vi.hoisted(() => ({
  state: { value: {} as Record<string, any> },
}));

vi.mock('../../state', () => ({ useApp: () => mocks.state.value }));

const schema = {
  sections: [],
  defaults: { run: { n_GALLOP_runs: 1 }, pso: { n_swarms: 10, particle_count_mode: 'auto_throughput' } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: ['run.n_GALLOP_runs', 'pso.n_swarms'],
} as unknown as SettingsSchema;

function autoDraft(): Draft {
  return {
    source: 'upload',
    example_id: null,
    program: 'DASH',
    files: [],
    settings: {
      run: { n_GALLOP_runs: 2, n_GALLOP_iters: 100, device: 'cuda:0' },
      structure: { temperature: 0 },
      calculation: { reflection_percentage: 100 },
      optimiser: { n_LO_iters: 25, restraints: [] },
      pso: { n_swarms: 10, swarm_size: 100, particle_count_mode: 'auto_throughput' },
      backend: { triton_block_mode: 'auto', intensity_triton_blocks: 'auto', triton_block_s: 128 },
    },
    launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
    h_torsion_choice: null,
    acknowledgements: [],
    preset_id: null,
  };
}

const validation: ValidationResult = {
  ready: true,
  issues: [],
  structure: null,
  derived_name: '',
  slug: '',
  planned: {
    n_GALLOP_runs: 2,
    n_GALLOP_iters: 100,
    n_LO_iters: 25,
    device_setting: 'cuda:0',
    device: 'cuda:0',
    resolved_backend: 'fused',
    optimiser: 'Adam',
    reflections_selected: 100,
    reflections_available: 100,
    reflection_percentage: 100,
    restraints: { total: 0 },
    profile: false,
  },
  changed_fields: [],
};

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
    cache_key: 'key',
    cache_age_seconds: 10,
    fallback_reason: null,
    predicted_iteration_seconds: 2,
    predicted_iteration_scope: 'local_optimisation_phase',
    predicted_throughput: 200,
    peak_memory_bytes: 1000,
    stop_reason: 'completed',
    probe_elapsed_seconds: 3,
    probe_triton: null,
    run_triton: null,
    triton_config_matches_run: null,
    selected_measurement: null,
    measurements: { count: 0, succeeded: 0, failed: 0, candidates: [] },
  },
  triton: {
    requested_modes: { triton_block_mode: 'auto', intensity_triton_blocks: 'auto' },
    triton_block_s: 64,
    intensity_blocks: [128, 16, 128, 4],
    fast_trig: true,
    families: {},
  },
  warnings: [],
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
  iteration: 1,
  total_iterations: 10,
  elapsed_seconds: 1,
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

function stateWith(overrides: Record<string, any> = {}) {
  return {
    schema,
    draft: autoDraft(),
    workspaceId: 'ws-1',
    tuningEstimate: null,
    activeRun: null,
    ...overrides,
  };
}

function renderRail(options?: {
  step?: string;
  validation?: ValidationResult;
  state?: Record<string, any>;
  onQuickSolve?: () => void;
}) {
  mocks.state.value = stateWith(options?.state);
  return render(
    <ReadinessRail
      step={options?.step ?? 'settings'}
      validation={options?.validation ?? validation}
      validating={false}
      onNavigate={() => undefined}
      onQuickSolve={options?.onQuickSolve ?? (() => undefined)}
      quickSolving={false}
    />,
  );
}

describe('ReadinessRail', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => cleanup());

  it('shows concise plan rows and drops info noise and duplicate detail rows', () => {
    const validationWithIssues: ValidationResult = {
      ...validation,
      issues: [
        { path: 'files', severity: 'info', code: 'file_info', message: 'Informational file note.' },
        { path: 'run.n_GALLOP_runs', severity: 'warning', code: 'warning_note', message: 'A non-blocking warning.' },
      ],
    };
    renderRail({ validation: validationWithIssues });
    expect(screen.getByText('A non-blocking warning.')).toBeTruthy();
    expect(screen.queryByText('Informational file note.')).toBeNull();
    for (const label of ['Plan', 'Particles', 'Device / backend', 'Performance']) {
      expect(screen.getByText(label)).toBeTruthy();
    }
    expect(screen.queryByText('Optimiser')).toBeNull();
    expect(screen.queryByText('Reflections')).toBeNull();
    expect(screen.queryByText('Restraints')).toBeNull();
    expect(screen.queryByText('Profile χ² (DASH)')).toBeNull();
    expect(screen.getByText('Auto — pending (100 per swarm)')).toBeTruthy();
    expect(screen.getByText(/CUDA kernel blocks Auto \(measured for this structure and device\)/)).toBeTruthy();
  });

  it('uses resolved effective particles and LO time when the estimate matches the draft', () => {
    const draft = autoDraft();
    renderRail({
      state: {
        draft,
        tuningEstimate: {
          workspaceId: 'ws-1',
          draftKey: tuningPerformanceKey(draft),
          response: { resolution, warnings: [], settings_summary: {} },
        },
      },
    });
    expect(screen.getAllByText(/400 particles \(4 swarms × 100 per swarm\)/).length).toBeGreaterThan(0);
    expect(screen.getByText(/· Cache/)).toBeTruthy();
  });

  it('ignores stale resolutions in shared summaries and marks LO time stale', async () => {
    renderRail({
      state: {
        tuningEstimate: {
          workspaceId: 'ws-1',
          draftKey: '',
          response: { resolution, warnings: [], settings_summary: {} },
        },
      },
    });
    expect(screen.queryByText(/400 particles \(4 swarms × 100 per swarm\)/)).toBeNull();
    expect(screen.getByText(/Auto — pending \(100 per swarm\) · stale estimate ignored/)).toBeTruthy();
    expect(screen.getByText(/time estimate stale — re-estimate/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: /Skip review & launch/ }));
    const dialog = await screen.findByRole('dialog');
    expect(dialog.textContent).toContain('Auto — pending (100 per swarm)');
    expect(dialog.textContent).toContain('previous estimate stale, showing current settings');
    expect(dialog.textContent).not.toContain('400 particles');
  });

  it('routes issue clicks to the step that renders the offending control', () => {
    const onNavigate = vi.fn();
    const navigationValidation: ValidationResult = {
      ...validation,
      ready: false,
      issues: [
        {
          path: 'optimiser.restraint_weight_type',
          severity: 'error',
          code: 'invalid_restraint_weight',
          message: 'Invalid restraint weight type.',
        },
        {
          path: 'launch.memory_opt',
          severity: 'warning',
          code: 'memory_warmup_note',
          message: 'Memory warm-up note.',
        },
      ],
    };
    mocks.state.value = stateWith();
    render(
      <ReadinessRail
        step="settings"
        validation={navigationValidation}
        validating={false}
        onNavigate={onNavigate}
        onQuickSolve={() => undefined}
        quickSolving={false}
      />,
    );
    fireEvent.click(screen.getByText('Invalid restraint weight type.'));
    expect(onNavigate).toHaveBeenLastCalledWith('structure');
    fireEvent.click(screen.getByText('Memory warm-up note.'));
    expect(onNavigate).toHaveBeenLastCalledWith('settings');
  });

  it('uses a secondary Skip review & launch action that always confirms tuning and queue status', async () => {
    const onQuickSolve = vi.fn();
    renderRail({ state: { activeRun }, onQuickSolve });
    expect(screen.queryByRole('button', { name: /Launch current draft run/ })).toBeNull();
    const button = screen.getByRole('button', { name: /Skip review & launch/ });
    expect(button.className).toContain('btn-secondary');
    fireEvent.click(button);
    const dialog = await screen.findByRole('dialog');
    expect(dialog.textContent).toContain('Performance tuning:');
    expect(dialog.textContent).toContain('Auto');
    expect(dialog.textContent).toContain('Effective particles:');
    expect(dialog.textContent).toContain('Auto — pending (100 per swarm)');
    expect(dialog.textContent).toMatch(/a run is already active \(Active run\); this run will queue behind it/);
    fireEvent.click(screen.getByRole('button', { name: 'Launch run' }));
    await waitFor(() => expect(onQuickSolve).toHaveBeenCalledTimes(1));
  });

  it('reports host-wide cross-workspace active and queued runs in the queue confirmation', async () => {
    renderRail({ state: { activeRun: { ...activeRun, workspace_id: 'ws-2' } } });
    fireEvent.click(screen.getByRole('button', { name: /Skip review & launch/ }));
    const dialog = await screen.findByRole('dialog');
    expect(dialog.textContent).toMatch(
      /a run is already active \(Active run in another workspace\); this run will queue behind it/,
    );

    cleanup();
    renderRail({
      state: { activeRun: { ...activeRun, workspace_id: 'ws-2', status: 'queued', phase: 'queued' } },
    });
    fireEvent.click(screen.getByRole('button', { name: /Skip review & launch/ }));
    const queuedDialog = await screen.findByRole('dialog');
    expect(queuedDialog.textContent).toMatch(
      /a run is already queued \(Active run in another workspace\); this run will queue behind it/,
    );
  });

  it('reports no active run in the confirmation and hides launch on Review', async () => {
    renderRail({ state: { activeRun: null } });
    fireEvent.click(screen.getByRole('button', { name: /Skip review & launch/ }));
    const dialog = await screen.findByRole('dialog');
    expect(dialog.textContent).toMatch(/no run is currently active or queued anywhere on this host; launching now starts immediately/);
    cleanup();
    renderRail({ step: 'review' });
    expect(screen.queryByRole('button', { name: /Skip review & launch/ })).toBeNull();
  });

  it('hides launch when blocked and lists blockers', () => {
    const blocked: ValidationResult = {
      ...validation,
      ready: false,
      issues: [{ path: 'files', severity: 'error', code: 'missing_primary', message: 'Upload a data file.' }],
    };
    renderRail({ validation: blocked });
    expect(screen.getByText(/Upload a data file\./)).toBeTruthy();
    expect(screen.queryByRole('button', { name: /Skip review & launch/ })).toBeNull();
    expect(screen.getByText(/1 blocking issue remain/)).toBeTruthy();
  });
});
