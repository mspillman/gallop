// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { RouterProvider } from '../../router';
import { AppStateProvider, useApp } from '../../state';
import { SettingsStep } from './SettingsStep';
import type { Draft, Preset, SettingsSchema, SystemInfo, ValidationResult, WorkspaceOverview } from '../../types';

const mocks = vi.hoisted(() => {
  class MockApiError extends Error {
    status = 0;
    issues: any[] = [];
    extra = {};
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

function field(
  path: string,
  label: string,
  level: 'standard' | 'advanced' | 'expert',
  kind = 'int',
  extra: Record<string, any> = {},
) {
  const [section, ...rest] = path.split('.');
  return {
    path,
    section,
    key: rest.join('.'),
    label,
    description: `${label} description`,
    level,
    kind,
    default: null,
    ...extra,
  };
}

const schema = {
  sections: [
    {
      id: 'run',
      title: 'Run plan',
      description: '',
      fields: [
        field('run.n_GALLOP_runs', 'Independent runs', 'standard'),
        field('run.n_GALLOP_iters', 'Iterations per GALLOP run', 'standard'),
        field('run.seed', 'Random seed', 'standard'),
        field('run.device', 'Device', 'standard', 'device'),
        field('run.particle_division', 'Multi-GPU particle split', 'advanced', 'particle_division'),
      ],
    },
    {
      id: 'structure',
      title: 'Structure',
      description: '',
      fields: [field('structure.temperature', 'Data collection temperature', 'advanced', 'float')],
    },
    {
      id: 'calculation',
      title: 'Calculation & data',
      description: '',
      fields: [
        field('calculation.dw_annealing_enabled', 'Enable global DW annealing', 'standard', 'bool'),
        field('calculation.dw_annealing_schedule', 'DW annealing schedule', 'standard', 'enum', {
          options: ['linear', 'cosine'],
          option_labels: { linear: 'Linear', cosine: 'Cosine' },
        }),
        field('calculation.dw_annealing_start_sigma', 'DW annealing start positional error σ', 'standard', 'float', {
          unit: 'Å',
          min: 0,
          max: 2.5163,
          step: 0.01,
        }),
        field('calculation.dw_annealing_end_sigma', 'DW annealing end positional error σ', 'standard', 'float', {
          unit: 'Å',
          min: 0,
          max: 2.5163,
          step: 0.01,
        }),
      ],
    },
    {
      id: 'pso',
      title: 'Particle swarm',
      description: '',
      fields: [
        field('pso.n_swarms', 'Swarms', 'standard'),
        field('pso.swarm_size', 'Particles per swarm', 'standard'),
        field('pso.particle_count_mode', 'Particle count mode', 'advanced', 'enum', {
          options: ['manual', 'auto_throughput'],
          option_labels: { manual: 'Manual', auto_throughput: 'Auto' },
        }),
        field('pso.auto_max_particles', 'Maximum particles for auto mode', 'advanced'),
        field('pso.auto_memory_fraction', 'Memory fraction limit', 'advanced', 'float'),
        field('pso.auto_probe_seconds', 'Probe time budget', 'advanced', 'float'),
      ],
    },
    {
      id: 'optimiser',
      title: 'Local optimiser',
      description: '',
      fields: [
        field('optimiser.optim', 'Local optimiser', 'standard', 'enum', {
          options: ['Adam', 'DiffGrad', 'Yogi'],
          option_labels: { Adam: 'Adam optimiser', DiffGrad: 'DiffGrad optimiser', Yogi: 'Yogi optimiser' },
        }),
        field('optimiser.n_LO_iters', 'LO steps per iteration', 'standard'),
        field('optimiser.find_lr', 'Find learning rate', 'standard', 'bool'),
        field('optimiser.find_lr_auto_mult', 'Auto multiplication factor', 'advanced', 'bool'),
        field('optimiser.mult', 'Manual multiplication factor', 'advanced', 'float'),
        field('optimiser.learning_rate_schedule', 'LR schedule', 'advanced', 'enum', {
          options: ['1cycle', 'sqrt', 'constant'],
          option_labels: { '1cycle': '1-cycle', sqrt: 'Square root', constant: 'Constant' },
        }),
        field('optimiser.loss', 'Loss function', 'advanced', 'enum', {
          options: ['sum', 'sse'],
          option_labels: { sum: 'Sum loss', sse: 'Sum of squares loss' },
        }),
        field('optimiser.restraints', 'Restraints', 'standard', 'restraints'),
        field('optimiser.restraint_weight_type', 'Restraint weight type', 'standard', 'enum', {
          options: ['min_chisqd', 'chisqd', 'constant'],
          option_labels: { min_chisqd: 'Best-particle χ²', chisqd: 'Particle χ²', constant: 'Constant' },
        }),
        field('optimiser.torsion_shadowing', 'Torsion shadowing', 'expert', 'bool'),
        field('optimiser.shadow_iters', 'Shadow iterations', 'expert'),
        field('optimiser.Z_prime', 'Z prime', 'expert'),
      ],
    },
    {
      id: 'backend',
      title: 'Backend & compilation',
      description: '',
      fields: [
        field('backend.triton_block_mode', 'CUDA kernel block size mode', 'expert', 'enum', {
          options: ['manual', 'auto'],
          option_labels: { manual: 'Manual', auto: 'Auto' },
        }),
        field('backend.intensity_triton_blocks', 'Intensity CUDA kernel block sizes', 'expert', 'enum', {
          options: ['default', 'auto'],
          option_labels: { default: 'Tested defaults', auto: 'Auto' },
        }),
      ],
    },
  ],
  defaults: {
    run: { n_GALLOP_runs: 5, n_GALLOP_iters: 100, seed: -1, device: 'auto', particle_division: null },
    structure: { temperature: 0 },
    calculation: {
      dw_annealing_enabled: false,
      dw_annealing_schedule: 'linear',
      dw_annealing_start_sigma: 0.5,
      dw_annealing_end_sigma: 0,
    },
    pso: {
      n_swarms: 10,
      swarm_size: 1000,
      particle_count_mode: 'manual',
      auto_max_particles: 0,
      auto_memory_fraction: 0.8,
      auto_probe_seconds: 30,
    },
    optimiser: {
      optim: 'Adam',
      n_LO_iters: 25,
      find_lr: false,
      find_lr_auto_mult: true,
      mult: 0.75,
      learning_rate_schedule: '1cycle',
      loss: 'sum',
      restraints: [],
      restraint_weight_type: 'chisqd',
      torsion_shadowing: false,
      shadow_iters: 10,
      Z_prime: 1,
    },
    backend: {
      triton_block_mode: 'auto',
      intensity_triton_blocks: 'auto',
      triton_block_s: 128,
    },
  },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: [
    'run.n_GALLOP_runs',
    'run.n_GALLOP_iters',
    'run.seed',
    'run.device',
    'run.particle_division',
    'structure.temperature',
    'calculation.dw_annealing_enabled',
    'calculation.dw_annealing_schedule',
    'calculation.dw_annealing_start_sigma',
    'calculation.dw_annealing_end_sigma',
    'pso.n_swarms',
    'pso.swarm_size',
    'pso.particle_count_mode',
    'pso.auto_max_particles',
    'pso.auto_memory_fraction',
    'pso.auto_probe_seconds',
    'optimiser.optim',
    'optimiser.n_LO_iters',
    'optimiser.find_lr',
    'optimiser.find_lr_auto_mult',
    'optimiser.mult',
    'optimiser.learning_rate_schedule',
    'optimiser.loss',
    'optimiser.restraints',
    'optimiser.restraint_weight_type',
    'optimiser.torsion_shadowing',
    'optimiser.shadow_iters',
    'optimiser.Z_prime',
    'backend.triton_block_mode',
    'backend.intensity_triton_blocks',
  ],
} as unknown as SettingsSchema;

const quickPreset: Preset = {
  id: 'quick-trial',
  name: 'Quick trial',
  description: 'Short illustrative run.',
  source: 'builtin',
  settings: {
    run: { n_GALLOP_runs: 1, n_GALLOP_iters: 100, seed: -1, device: 'auto', particle_division: null },
    structure: { temperature: 0 },
    calculation: {
      dw_annealing_enabled: false,
      dw_annealing_schedule: 'linear',
      dw_annealing_start_sigma: 0.5,
      dw_annealing_end_sigma: 0,
    },
    pso: {
      n_swarms: 10,
      swarm_size: 1000,
      particle_count_mode: 'manual',
      auto_max_particles: 0,
      auto_memory_fraction: 0.8,
      auto_probe_seconds: 30,
    },
    optimiser: {
      optim: 'Adam',
      n_LO_iters: 25,
      find_lr: false,
      find_lr_auto_mult: true,
      mult: 0.75,
      learning_rate_schedule: '1cycle',
      loss: 'sum',
      restraints: [],
      restraint_weight_type: 'chisqd',
      torsion_shadowing: false,
      shadow_iters: 10,
      Z_prime: 1,
    },
    backend: {
      triton_block_mode: 'manual',
      intensity_triton_blocks: 'default',
      triton_block_s: 128,
    },
  },
  launch: { structure_name: '', profile: true, step: 2, save_trajectories: false, memory_opt: true },
  changed_count: 2,
  changed_fields: ['run.n_GALLOP_runs', 'pso.swarm_size'],
  illustrative: true,
};

function makeDraft(overrides?: (draft: Draft) => void): Draft {
  const draft: Draft = {
    source: 'upload',
    example_id: null,
    program: 'DASH',
    files: [],
    settings: {
      run: { n_GALLOP_runs: 5, n_GALLOP_iters: 100, seed: -1, device: 'auto', particle_division: null },
      structure: { temperature: 0 },
      calculation: {
        dw_annealing_enabled: false,
        dw_annealing_schedule: 'linear',
        dw_annealing_start_sigma: 0.5,
        dw_annealing_end_sigma: 0,
      },
      pso: {
        n_swarms: 3,
        swarm_size: 100,
        particle_count_mode: 'manual',
        auto_max_particles: 0,
        auto_memory_fraction: 0.8,
        auto_probe_seconds: 30,
      },
      optimiser: {
        optim: 'Adam',
        n_LO_iters: 25,
        find_lr: false,
        find_lr_auto_mult: true,
        mult: 0.75,
        learning_rate_schedule: 'array',
        loss: 'sum',
        restraints: [],
        restraint_weight_type: 'chisqd',
        torsion_shadowing: false,
        shadow_iters: 10,
        Z_prime: 1,
      },
      backend: {
        triton_block_mode: 'manual',
        intensity_triton_blocks: 'default',
        triton_block_s: 128,
      },
    },
    launch: { structure_name: 'Typed structure', profile: false, step: 1, save_trajectories: false, memory_opt: false },
    h_torsion_choice: null,
    acknowledgements: [],
    preset_id: null,
  };
  overrides?.(draft);
  return draft;
}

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
  cuda_available: false,
  device_count: 0,
  devices: [],
  default_backend: { resolved: 'cpu', device: 'cpu', notes: [] },
  runtime: { python: '3.11', platform: 'linux', torch: '2.0', gallop: '0.1' },
  triton: { available: false, version: '' },
  compile: { available: false, disabled_in_process: false },
  env_overrides: {},
  app: { name: 'GALLOP', version: '0.1', ui_version: '0.1' },
  server: { host: '127.0.0.1', port: 8765, loopback: true, bind_host: '127.0.0.1' },
  ui_limits: {},
  default_device: 'cpu',
} as unknown as SystemInfo;

const validation: ValidationResult = {
  ready: true,
  issues: [],
  structure: null,
  derived_name: 'Typed structure',
  slug: 'typed-structure',
  planned: { reflections_selected: 100, reflections_available: 100 },
  changed_fields: [],
};

let app: ReturnType<typeof useApp> | null = null;
let backHandler: () => void = () => undefined;
function Harness() {
  app = useApp();
  return <SettingsStep onNext={() => undefined} onBack={() => backHandler()} onSavePreset={() => undefined} />;
}

async function renderSettingsStep(
  options?: {
    draft?: Draft;
    presets?: Preset[];
    level?: 'standard' | 'advanced' | 'expert';
    system?: SystemInfo;
    onBack?: () => void;
  },
) {
  const draft = options?.draft ?? makeDraft();
  backHandler = options?.onBack ?? (() => undefined);
  if (options?.level) localStorage.setItem('gallop-detail-level', options.level);
  const envelope = { draft, version: 1, updated_at: '2026-05-01T00:00:00Z' };
  mocks.api.getSystem.mockResolvedValue(options?.system ?? system);
  mocks.api.getSettingsSchema.mockResolvedValue(schema);
  mocks.api.getExamples.mockResolvedValue([]);
  mocks.api.listPresets.mockResolvedValue(options?.presets ?? [quickPreset]);
  mocks.api.listWorkspaces.mockResolvedValue([workspace]);
  mocks.api.getWorkspace.mockResolvedValue(workspace);
  mocks.api.getDraft.mockResolvedValue(envelope);
  mocks.api.putDraft.mockResolvedValue(envelope);
  mocks.api.validate.mockResolvedValue(validation);
  mocks.api.listRuns.mockResolvedValue([]);
  render(
    <RouterProvider>
      <AppStateProvider>
        <Harness />
      </AppStateProvider>
    </RouterProvider>,
  );
  await screen.findByLabelText('Preset');
  await waitFor(() => expect(app?.draft).not.toBeNull());
}

function autoDraft(): Draft {
  return makeDraft((draft) => {
    draft.settings.pso.particle_count_mode = 'auto_throughput';
    draft.settings.backend.triton_block_mode = 'auto';
    draft.settings.backend.intensity_triton_blocks = 'auto';
    draft.settings.optimiser.learning_rate_schedule = '1cycle';
  });
}

const staleResolution = {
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
    predicted_iteration_seconds: 1,
    predicted_iteration_scope: 'local_optimisation_phase',
    predicted_throughput: 400,
    peak_memory_bytes: 1000,
    stop_reason: 'completed',
    probe_elapsed_seconds: 2,
    probe_triton: null,
    run_triton: null,
    triton_config_matches_run: null,
    selected_measurement: null,
    measurements: { count: 0, succeeded: 0, failed: 0, candidates: [] },
  },
  triton: {
    requested_modes: { triton_block_mode: 'auto', intensity_triton_blocks: 'auto' },
    triton_block_s: 64,
    intensity_blocks: [128, 16, 128, 8],
    fast_trig: true,
    families: {},
  },
  warnings: [],
};

describe('SettingsStep', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
    localStorage.clear();
    app = null;
  });

  afterEach(() => cleanup());

  it('orders cards by user intent and renames LO steps with plain language', async () => {
    await renderSettingsStep();
    const headings = screen.getAllByRole('heading', { level: 2 }).map((node) => node.textContent);
    expect(headings).toEqual([
      'Plan',
      'Search population',
      'Local optimisation',
      'Reflections & corrections',
      'Hardware',
      'Performance check',
    ]);
    expect(screen.getByLabelText('Local-optimisation steps per iteration')).toBeTruthy();
    expect(screen.queryByText(/Triton tuning/)).toBeNull();
    expect(screen.getAllByText(/CUDA kernel block sizes:/).length).toBeGreaterThan(0);
  });

  it('preserves the typed structure name and previews all launch-option changes when applying a preset', async () => {
    await renderSettingsStep();
    const presetSelect = screen.getByLabelText('Preset');
    fireEvent.change(presetSelect, { target: { value: 'quick-trial' } });

    expect(await screen.findByText('Launch options included')).toBeTruthy();
    expect(screen.getByText('Profile χ² optimisation')).toBeTruthy();
    expect(screen.getByText('Profile step size')).toBeTruthy();
    expect(screen.getByText('Memory warm-up')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Apply preset' }));
    await waitFor(() => expect(app?.draft?.preset_id).toBe('quick-trial'));
    expect(app?.draft?.launch.structure_name).toBe('Typed structure');
    expect(app?.draft?.launch.profile).toBe(true);
    expect(app?.draft?.launch.step).toBe(2);
    expect(app?.draft?.launch.memory_opt).toBe(true);
  });

  it('shows will-reset rows and destructive warnings for restraints, temperature and tuning modes before applying a preset', async () => {
    const draftWithData = makeDraft((draft) => {
      draft.settings.pso.particle_count_mode = 'auto_throughput';
      draft.settings.backend.triton_block_mode = 'auto';
      draft.settings.backend.intensity_triton_blocks = 'auto';
      draft.settings.structure.temperature = 298;
      draft.settings.optimiser.restraints = [{ type: 'distance', atoms: ['C1', 'C2'], target: 1.5 }];
      draft.settings.optimiser.learning_rate_schedule = '1cycle';
    });
    await renderSettingsStep({ draft: draftWithData });
    fireEvent.change(screen.getByLabelText('Preset'), { target: { value: 'quick-trial' } });

    expect(await screen.findByText('Applying this preset will reset current work')).toBeTruthy();
    expect(screen.getByText(/1 restraint in the current draft will be removed/)).toBeTruthy();
    expect(screen.getByText(/Collection temperature \(298 K\) will be reset to 0 K/)).toBeTruthy();
    expect(screen.getByText(/Performance tuning will stop using: automatic particle count/)).toBeTruthy();
    const resetBadges = screen.getAllByText('Will reset');
    expect(resetBadges.length).toBeGreaterThan(0);
    expect(screen.getByText('Data collection temperature')).toBeTruthy();
    expect(screen.getByText('Restraints')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Apply preset' }));
    await waitFor(() => expect(app?.draft?.preset_id).toBe('quick-trial'));
    expect(app?.draft?.settings.optimiser.restraints).toEqual([]);
    expect(app?.draft?.settings.structure.temperature).toBe(0);
    const toast = app?.toasts.find((item) => item.action?.label === 'Undo');
    expect(toast).toBeTruthy();
    toast?.action?.onClick();
    await waitFor(() => expect(app?.draft?.preset_id).toBeNull());
    expect(app?.draft?.settings.optimiser.restraints).toHaveLength(1);
    expect(app?.draft?.settings.structure.temperature).toBe(298);
  });

  it('shows effective manual population and exposes both swarm fields in manual mode', async () => {
    await renderSettingsStep();
    expect(screen.getByText('300 particles (3 swarms × 100 per swarm)')).toBeTruthy();
    expect(screen.getByLabelText('Swarms')).toBeTruthy();
    expect(screen.getByLabelText('Particles per swarm')).toBeTruthy();
    expect(screen.queryByText(/Not divisible/)).toBeNull();
  });

  it('uses the Standard-level master switch to set all three tuning modes and hides Swarms while Auto is on', async () => {
    await renderSettingsStep({ draft: autoDraft() });
    const master = screen.getByRole('switch', { name: /Performance tuning: Auto \(recommended\)/ });
    expect(master.getAttribute('aria-checked')).toBe('true');
    expect(screen.queryByLabelText('Swarms')).toBeNull();
    expect(screen.getByLabelText('Particles per swarm')).toBeTruthy();
    expect(screen.getByText(/Auto resolves the number of swarms automatically/)).toBeTruthy();
    expect(screen.getAllByText('Auto — pending (100 per swarm)').length).toBeGreaterThan(0);

    fireEvent.click(master);
    await waitFor(() => expect(app?.draft?.settings.pso.particle_count_mode).toBe('manual'));
    expect(app?.draft?.settings.backend.triton_block_mode).toBe('manual');
    expect(app?.draft?.settings.backend.intensity_triton_blocks).toBe('default');
    expect(await screen.findByLabelText('Swarms')).toBeTruthy();
    expect(screen.getByText('300 particles (3 swarms × 100 per swarm)')).toBeTruthy();

    fireEvent.click(screen.getByRole('switch', { name: /Performance tuning: Auto \(recommended\)/ }));
    await waitFor(() => expect(app?.draft?.settings.pso.particle_count_mode).toBe('auto_throughput'));
    expect(app?.draft?.settings.backend.triton_block_mode).toBe('auto');
    expect(app?.draft?.settings.backend.intensity_triton_blocks).toBe('auto');
  });

  it('shows Custom status for mixed overrides and lets the master switch turn all off or all auto', async () => {
    const mixed = autoDraft();
    mixed.settings.backend.triton_block_mode = 'manual';
    await renderSettingsStep({ draft: mixed });
    expect(screen.getByText('Custom')).toBeTruthy();
    expect(document.querySelector('.tuning-master-custom')?.textContent).toContain('CUDA kernel block sizes: Manual');
    expect(document.querySelector('.tuning-master-custom')?.textContent).toContain('Intensity CUDA kernel blocks: Auto');
    fireEvent.click(screen.getByRole('button', { name: 'Turn all off' }));
    await waitFor(() => expect(app?.draft?.settings.pso.particle_count_mode).toBe('manual'));
    expect(app?.draft?.settings.backend.triton_block_mode).toBe('manual');
    expect(app?.draft?.settings.backend.intensity_triton_blocks).toBe('default');
    fireEvent.click(screen.getByRole('switch', { name: /Performance tuning: Auto \(recommended\)/ }));
    await waitFor(() => expect(app?.draft?.settings.backend.triton_block_mode).toBe('auto'));
  });

  it('shows auto sub-parameters only when Auto is on in Advanced/Expert and keeps Swarms hidden in Auto', async () => {
    await renderSettingsStep({ draft: autoDraft(), level: 'advanced' });
    expect(screen.getByLabelText('Particle count mode')).toBeTruthy();
    expect(screen.getByLabelText('Maximum particles for auto mode')).toBeTruthy();
    expect(screen.getByLabelText('Memory fraction limit')).toBeTruthy();
    expect(screen.getByLabelText('Probe time budget')).toBeTruthy();
    expect(screen.queryByLabelText('Swarms')).toBeNull();

    cleanup();
    app = null;
    await renderSettingsStep({ draft: makeDraft(), level: 'advanced' });
    expect(screen.getByLabelText('Particle count mode')).toBeTruthy();
    expect(screen.queryByLabelText('Maximum particles for auto mode')).toBeNull();
    expect(screen.queryByLabelText('Probe time budget')).toBeNull();
    expect(screen.getByLabelText('Swarms')).toBeTruthy();
  });

  it('renders friendly schema option_labels in enum controls', async () => {
    await renderSettingsStep({ draft: autoDraft(), level: 'expert' });
    const particleOptions = Array.from((screen.getByLabelText('Particle count mode') as HTMLSelectElement).options).map(
      (option) => option.textContent,
    );
    expect(particleOptions).toEqual(['Manual', 'Auto']);
    const kernelOptions = Array.from(
      (screen.getByLabelText('CUDA kernel block size mode') as HTMLSelectElement).options,
    ).map((option) => option.textContent);
    expect(kernelOptions).toEqual(['Manual', 'Auto']);
    const intensityOptions = Array.from(
      (screen.getByLabelText('Intensity CUDA kernel block sizes') as HTMLSelectElement).options,
    ).map((option) => option.textContent);
    expect(intensityOptions).toEqual(['Tested defaults', 'Auto']);
    const optimiserOptions = Array.from(
      (screen.getByLabelText('Local optimiser') as HTMLSelectElement).options,
    ).map((option) => option.textContent);
    expect(optimiserOptions).toContain('Adam optimiser');
    const lossOptions = Array.from((screen.getByLabelText('Loss function') as HTMLSelectElement).options).map(
      (option) => option.textContent,
    );
    expect(lossOptions).toEqual(['Sum loss', 'Sum of squares loss']);
  });

  it('handles the internal array LR schedule safely and exposes expert fields', async () => {
    await renderSettingsStep({ level: 'expert' });
    expect(await screen.findByText('Internal learning-rate schedule in use')).toBeTruthy();
    const schedule = screen.getByLabelText('LR schedule') as HTMLSelectElement;
    expect(schedule.value).toBe('array');
    expect(Array.from(schedule.options).map((option) => option.textContent)).toContain('array (internal only)');
    expect(screen.getByText('Particle count mode')).toBeTruthy();
    expect(screen.getByText('CUDA kernel block size mode')).toBeTruthy();
    expect(screen.getByText('Torsion shadowing')).toBeTruthy();
    const headings = screen.getAllByRole('heading', { level: 2 }).map((node) => node.textContent);
    expect(headings.some((heading) => heading?.includes('Expert backend & compilation'))).toBe(true);
  });

  it('indicates changes hidden by detail level and reveals them on click', async () => {
    const draftWithHidden = makeDraft((draft) => {
      draft.settings.optimiser.learning_rate_schedule = '1cycle';
      draft.settings.optimiser.torsion_shadowing = true;
      draft.settings.backend.triton_block_mode = 'auto';
      draft.settings.backend.intensity_triton_blocks = 'auto';
    });
    await renderSettingsStep({ draft: draftWithHidden });
    const hiddenButton = screen.getByRole('button', { name: '1 hidden by detail level' });
    expect(screen.queryByText('Torsion shadowing')).toBeNull();
    fireEvent.click(hiddenButton);
    await waitFor(() => expect(screen.getByText('Torsion shadowing')).toBeTruthy());
    expect(screen.getByRole('radio', { name: 'Expert' }).getAttribute('aria-checked')).toBe('true');
  });

  it('does not count optimiser.mult as hidden or try to reveal it while find_lr_auto_mult hides it', async () => {
    const draftWithHiddenMult = makeDraft((draft) => {
      draft.settings.optimiser.learning_rate_schedule = '1cycle';
      draft.settings.optimiser.find_lr = true;
      draft.settings.optimiser.find_lr_auto_mult = true;
      draft.settings.optimiser.mult = 0.5;
      draft.settings.optimiser.torsion_shadowing = true;
      draft.settings.backend.triton_block_mode = 'auto';
      draft.settings.backend.intensity_triton_blocks = 'auto';
    });
    await renderSettingsStep({ draft: draftWithHiddenMult });
    expect(screen.queryByText('Manual multiplication factor')).toBeNull();
    const hiddenButton = screen.getByRole('button', { name: '1 hidden by detail level' });
    fireEvent.click(hiddenButton);
    await waitFor(() => expect(screen.getByText('Torsion shadowing')).toBeTruthy());
    expect(screen.queryByText('Manual multiplication factor')).toBeNull();
    expect(screen.getByText('Auto multiplication factor')).toBeTruthy();
    expect(document.activeElement?.id).toBe('field-optimiser-torsion_shadowing');
  });

  it('shows the CUDA kernel summary on Hardware and flips to Expert when Change is clicked', async () => {
    await renderSettingsStep({ draft: autoDraft() });
    const hardwareCard = screen.getByRole('heading', { name: 'Hardware' }).closest('section') as HTMLElement;
    expect(within(hardwareCard).getByText(/CUDA kernel block sizes:/)).toBeTruthy();
    expect(within(hardwareCard).getByText(/Auto \(measured for this structure and device\)/)).toBeTruthy();
    expect(within(hardwareCard).queryByText(/Triton tuning/)).toBeNull();
    fireEvent.click(within(hardwareCard).getByRole('button', { name: 'Change' }));
    await waitFor(() => expect(screen.getByText('CUDA kernel block size mode')).toBeTruthy());
    expect(screen.getByRole('radio', { name: 'Expert' }).getAttribute('aria-checked')).toBe('true');
  });

  it('resets only Local optimisation controls and preserves restraints and restraint weight type', async () => {
    const draftWithRestraints = makeDraft((draft) => {
      draft.settings.optimiser.learning_rate_schedule = '1cycle';
      draft.settings.optimiser.n_LO_iters = 40;
      draft.settings.optimiser.restraints = [{ type: 'distance', atoms: ['C1', 'C2'], target: 1.5 }];
      draft.settings.optimiser.restraint_weight_type = 'constant';
    });
    await renderSettingsStep({ draft: draftWithRestraints });
    const localCard = screen.getByRole('heading', { name: 'Local optimisation' }).closest('section') as HTMLElement;
    expect(within(localCard).getByText('1 changed')).toBeTruthy();
    fireEvent.click(within(localCard).getByRole('button', { name: 'Reset section' }));
    await waitFor(() => expect(app?.draft?.settings.optimiser.n_LO_iters).toBe(25));
    expect(app?.draft?.settings.optimiser.restraints).toEqual([
      { type: 'distance', atoms: ['C1', 'C2'], target: 1.5 },
    ]);
    expect(app?.draft?.settings.optimiser.restraint_weight_type).toBe('constant');
  });

  it('does not count cross-step fields as hidden by detail level and links structure changes to Structure', async () => {
    const onBack = vi.fn();
    const draftWithTemperature = makeDraft((draft) => {
      draft.settings.optimiser.learning_rate_schedule = '1cycle';
      draft.settings.backend.triton_block_mode = 'auto';
      draft.settings.backend.intensity_triton_blocks = 'auto';
      draft.settings.structure.temperature = 298;
    });
    await renderSettingsStep({ draft: draftWithTemperature, onBack });
    expect(screen.queryByRole('button', { name: /hidden by detail level/ })).toBeNull();
    const structureButton = screen.getByRole('button', { name: /1 structure\/restraint change/ });
    fireEvent.click(structureButton);
    expect(onBack).toHaveBeenCalledTimes(1);
  });

  it('hides Multiple GPUs on hosts with fewer than two CUDA devices and never counts its split as hidden', async () => {
    await renderSettingsStep();
    expect(screen.queryByRole('radio', { name: /Multiple GPUs/ })).toBeNull();

    cleanup();
    const oneGpuSystem = {
      ...system,
      cuda_available: true,
      device_count: 1,
      devices: [{ index: 0, name: 'Only GPU', total_memory_bytes: 8_000_000_000, capability: '8.6', available: true }],
      default_device: 'cuda:0',
    } as unknown as SystemInfo;
    await renderSettingsStep({ system: oneGpuSystem });
    expect(screen.queryByRole('radio', { name: /Multiple GPUs/ })).toBeNull();

    cleanup();
    const twoGpuSystem = {
      ...system,
      cuda_available: true,
      device_count: 2,
      devices: [
        { index: 0, name: 'GPU zero', total_memory_bytes: 8_000_000_000, capability: '8.6', available: true },
        { index: 1, name: 'GPU one', total_memory_bytes: 8_000_000_000, capability: '8.6', available: true },
      ],
      default_device: 'cuda:0',
    } as unknown as SystemInfo;
    const multiDraft = makeDraft((draft) => {
      draft.settings.optimiser.learning_rate_schedule = '1cycle';
      draft.settings.backend.triton_block_mode = 'auto';
      draft.settings.backend.intensity_triton_blocks = 'auto';
      draft.settings.run.device = 'multi';
      draft.settings.run.particle_division = [
        [0, 60],
        [1, 40],
      ];
    });
    await renderSettingsStep({ draft: multiDraft, system: twoGpuSystem });
    expect(screen.getByRole('radio', { name: /Multiple GPUs/ })).toBeTruthy();
    expect(screen.queryByRole('button', { name: /hidden by detail level/ })).toBeNull();

    cleanup();
    await renderSettingsStep({ system: twoGpuSystem });
    fireEvent.click(screen.getByRole('radio', { name: /Multiple GPUs/ }));
    await waitFor(() => expect(app?.draft?.settings.run.device).toBe('multi'));
    expect(app?.draft?.settings.run.particle_division).toEqual([
      [0, 50],
      [1, 50],
    ]);
  });

  it('renders unavailable device warnings as non-radio alerts outside the device radio group', async () => {
    const oneGpuSystem = {
      ...system,
      cuda_available: true,
      device_count: 1,
      devices: [{ index: 0, name: 'Only GPU', total_memory_bytes: 8_000_000_000, capability: '8.6', available: true }],
      default_device: 'cuda:0',
    } as unknown as SystemInfo;
    const multiDraft = makeDraft((draft) => {
      draft.settings.optimiser.learning_rate_schedule = '1cycle';
      draft.settings.backend.triton_block_mode = 'auto';
      draft.settings.backend.intensity_triton_blocks = 'auto';
      draft.settings.run.device = 'multi';
      draft.settings.run.particle_division = [[0, 100]];
    });
    await renderSettingsStep({ draft: multiDraft, system: oneGpuSystem });
    const multiAlert = screen
      .getAllByRole('alert')
      .find((node) => node.textContent?.includes('Multiple GPUs (unavailable)'));
    expect(multiAlert).toBeTruthy();
    expect(screen.queryByRole('radio', { name: /Multiple GPUs \(unavailable\)/ })).toBeNull();
    const group = screen.getByRole('radiogroup', { name: 'Device' });
    expect(within(group).queryByText(/Multiple GPUs \(unavailable\)/)).toBeNull();

    cleanup();
    app = null;
    const missingGpuDraft = makeDraft((draft) => {
      draft.settings.optimiser.learning_rate_schedule = '1cycle';
      draft.settings.backend.triton_block_mode = 'auto';
      draft.settings.backend.intensity_triton_blocks = 'auto';
      draft.settings.run.device = 'cuda:3';
    });
    await renderSettingsStep({ draft: missingGpuDraft, system: oneGpuSystem });
    const cudaAlert = screen
      .getAllByRole('alert')
      .find((node) => node.textContent?.includes('cuda:3 (unavailable)'));
    expect(cudaAlert).toBeTruthy();
    expect(screen.queryByRole('radio', { name: /cuda:3 \(unavailable\)/ })).toBeNull();
  });

  it('adds focus ids to launch toggles so hidden-by-detail reveal can focus them', async () => {
    const draftWithTrajectory = makeDraft((draft) => {
      draft.settings.optimiser.learning_rate_schedule = '1cycle';
      draft.settings.backend.triton_block_mode = 'auto';
      draft.settings.backend.intensity_triton_blocks = 'auto';
      draft.launch.save_trajectories = true;
    });
    await renderSettingsStep({ draft: draftWithTrajectory });
    fireEvent.click(screen.getByRole('button', { name: '1 hidden by detail level' }));
    await waitFor(() => expect(screen.getByRole('switch', { name: /Save trajectory animation/ })).toBeTruthy());
    await waitFor(() => expect(document.activeElement?.id).toBe('field-launch-save_trajectories'));
  });

  it('ignores stale estimates in Plan, Search population and Hardware while marking them stale', async () => {
    await renderSettingsStep({ draft: autoDraft() });
    mocks.api.estimateTuning.mockResolvedValue({
      resolution: staleResolution,
      warnings: [],
      settings_summary: {},
    });
    await act(async () => {
      await app?.estimateTuning();
    });
    await waitFor(() => expect(app?.tuningEstimate).not.toBeNull());
    act(() => {
      app?.updateDraft((next) => {
        next.settings.pso.swarm_size = 300;
      });
    });
    await waitFor(() => expect(app?.draft?.settings.pso.swarm_size).toBe(300));

    const planCard = screen.getByRole('heading', { name: 'Plan' }).closest('section') as HTMLElement;
    const searchCard = screen.getByRole('heading', { name: 'Search population' }).closest('section') as HTMLElement;
    const hardwareCard = screen.getByRole('heading', { name: 'Hardware' }).closest('section') as HTMLElement;
    expect(within(planCard).getByText('Particles: Auto — pending (300 per swarm)')).toBeTruthy();
    expect(within(planCard).getByText('Stale estimate')).toBeTruthy();
    expect(within(planCard).getByText(/LO time estimate stale — re-estimate/)).toBeTruthy();
    expect(within(planCard).queryByText(/400 particles/)).toBeNull();
    expect(within(searchCard).getByText(/Auto — pending \(300 per swarm\)/)).toBeTruthy();
    expect(within(searchCard).queryByText(/400 particles/)).toBeNull();
    expect(within(hardwareCard).getByText(/Auto \(measured for this structure and device\)/)).toBeTruthy();
    expect(within(hardwareCard).getByText('Stale estimate')).toBeTruthy();
    expect(within(hardwareCard).queryByText(/sample block 64/)).toBeNull();
  });

  it('enables and edits global Debye-Waller annealing in Reflections & corrections', async () => {
    await renderSettingsStep();
    const card = screen.getByRole('heading', { name: 'Reflections & corrections' }).closest('section') as HTMLElement;
    expect(within(card).queryByLabelText('DW annealing schedule')).toBeNull();
    fireEvent.click(within(card).getByRole('switch', { name: /Enable global DW annealing/ }));
    await waitFor(() => expect(app?.draft?.settings.calculation.dw_annealing_enabled).toBe(true));
    const schedule = (await within(card).findByLabelText('DW annealing schedule')) as HTMLSelectElement;
    expect(Array.from(schedule.options).map((option) => option.textContent)).toEqual(['Linear', 'Cosine']);
    fireEvent.change(schedule, { target: { value: 'cosine' } });
    expect(within(card).getByText(/0.50 Å ≈ 19.7 Å²/)).toBeTruthy();
    fireEvent.change(within(card).getByLabelText(/^DW annealing start positional error σ/), { target: { value: '1' } });
    fireEvent.change(within(card).getByLabelText(/^DW annealing end positional error σ/), { target: { value: '0.25' } });
    await waitFor(() => {
      expect(app?.draft?.settings.calculation.dw_annealing_schedule).toBe('cosine');
      expect(app?.draft?.settings.calculation.dw_annealing_start_sigma).toBe(1);
      expect(app?.draft?.settings.calculation.dw_annealing_end_sigma).toBe(0.25);
    });
    expect(within(card).getByText(/1.00 Å ≈ 79.0 Å²/)).toBeTruthy();
    expect(within(card).getByText(/0.25 Å ≈ 4.9 Å²/)).toBeTruthy();
    expect(within(card).getByText(/final DW factors \(end σ, default 0\)/)).toBeTruthy();
  });

  it('warns when a preset replaces equal-count restraints with different definitions', async () => {
    const draftWithTwo = makeDraft((draft) => {
      draft.settings.optimiser.learning_rate_schedule = '1cycle';
      draft.settings.optimiser.restraints = [
        { type: 'distance', atoms: ['C1', 'C2'], target: 1.5 },
        { type: 'distance', atoms: ['C2', 'C3'], target: 1.4 },
      ];
    });
    const presetWithTwo: Preset = {
      ...quickPreset,
      settings: {
        ...quickPreset.settings,
        optimiser: {
          ...quickPreset.settings.optimiser,
          restraints: [
            { type: 'distance', atoms: ['N1', 'N2'], target: 1.3 },
            { type: 'distance', atoms: ['N2', 'N3'], target: 1.35 },
          ],
        },
      },
    };
    await renderSettingsStep({ draft: draftWithTwo, presets: [presetWithTwo] });
    fireEvent.change(screen.getByLabelText('Preset'), { target: { value: presetWithTwo.id } });
    expect(await screen.findByText('Applying this preset will reset current work')).toBeTruthy();
    expect(screen.getByText(/current draft's 2 restraints will be replaced by 2 restraints/)).toBeTruthy();
  });
});
