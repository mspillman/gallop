// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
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
    },
    MockApiError,
  };
});

vi.mock('../../api', () => ({ api: mocks.api, ApiError: mocks.MockApiError }));

function field(path: string, label: string, level: 'standard' | 'advanced' | 'expert', kind = 'int', extra: Record<string, any> = {}) {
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
      fields: [field('run.n_GALLOP_runs', 'Independent runs', 'standard')],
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
        field('optimiser.learning_rate_schedule', 'LR schedule', 'advanced', 'enum', {
          options: ['1cycle', 'sqrt', 'constant'],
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
        field('backend.triton_block_mode', 'Triton block size mode', 'expert', 'enum', {
          options: ['manual', 'auto'],
        }),
        field('backend.intensity_triton_blocks', 'Intensity Triton block sizes', 'expert', 'enum', {
          options: ['default', 'auto'],
        }),
      ],
    },
  ],
  defaults: {
    run: { n_GALLOP_runs: 5 },
    pso: {
      n_swarms: 10,
      swarm_size: 1000,
      particle_count_mode: 'manual',
      auto_max_particles: 0,
      auto_memory_fraction: 0.8,
      auto_probe_seconds: 30,
    },
    optimiser: {
      learning_rate_schedule: '1cycle',
      torsion_shadowing: false,
      shadow_iters: 10,
      Z_prime: 1,
    },
    backend: { triton_block_mode: 'manual', intensity_triton_blocks: 'default' },
  },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: [
    'run.n_GALLOP_runs',
    'pso.n_swarms',
    'pso.swarm_size',
    'pso.particle_count_mode',
    'pso.auto_max_particles',
    'pso.auto_memory_fraction',
    'pso.auto_probe_seconds',
    'optimiser.learning_rate_schedule',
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
    run: { n_GALLOP_runs: 1 },
    pso: { n_swarms: 10, swarm_size: 1000 },
    optimiser: { learning_rate_schedule: '1cycle' },
  },
  launch: { structure_name: '', profile: true, step: 2, save_trajectories: false, memory_opt: true },
  changed_count: 2,
  changed_fields: ['run.n_GALLOP_runs', 'pso.swarm_size'],
  illustrative: true,
};

const draft: Draft = {
  source: 'upload',
  example_id: null,
  program: 'DASH',
  files: [],
  settings: {
    run: { n_GALLOP_runs: 5 },
    pso: { n_swarms: 3, swarm_size: 100, particle_count_mode: 'manual', auto_max_particles: 0, auto_memory_fraction: 0.8, auto_probe_seconds: 30 },
    optimiser: { learning_rate_schedule: 'array', torsion_shadowing: false, shadow_iters: 10, Z_prime: 1 },
    backend: { triton_block_mode: 'manual', intensity_triton_blocks: 'default' },
  },
  launch: { structure_name: 'Typed structure', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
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
function Harness() {
  app = useApp();
  return <SettingsStep onNext={() => undefined} onSavePreset={() => undefined} />;
}

async function renderSettingsStep() {
  const envelope = { draft, version: 1, updated_at: '2026-05-01T00:00:00Z' };
  mocks.api.getSystem.mockResolvedValue(system);
  mocks.api.getSettingsSchema.mockResolvedValue(schema);
  mocks.api.getExamples.mockResolvedValue([]);
  mocks.api.listPresets.mockResolvedValue([quickPreset]);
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
  await screen.findByText('Settings');
}

describe('SettingsStep', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
    localStorage.clear();
  });

  afterEach(() => cleanup());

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

  it('does not show a false PSO divisibility warning for 3 swarms of 100 particles', async () => {
    await renderSettingsStep();
    expect(screen.getByText(/Total particles/)).toBeTruthy();
    expect(screen.queryByText(/Not divisible/)).toBeNull();
  });

  it('handles the internal array LR schedule safely and exposes expert and tuning fields', async () => {
    localStorage.setItem('gallop-detail-level', 'expert');
    await renderSettingsStep();
    expect(await screen.findByText('Internal learning-rate schedule in use')).toBeTruthy();
    const schedule = screen.getByLabelText('LR schedule') as HTMLSelectElement;
    expect(schedule.value).toBe('array');
    expect(Array.from(schedule.options).map((option) => option.textContent)).toContain('array (internal only)');
    expect(screen.getByText('Particle count mode')).toBeTruthy();
    expect(screen.getByText('Triton block size mode')).toBeTruthy();
    expect(screen.getByText('Torsion shadowing')).toBeTruthy();
  });
});
