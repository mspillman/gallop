// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { PresetsSection } from './Presets';
import type { Draft, Preset, SettingsSchema } from '../types';

const mocks = vi.hoisted(() => ({
  api: { deletePreset: vi.fn() },
  navigate: vi.fn(),
  state: { value: {} as Record<string, any> },
}));

vi.mock('../api', () => ({ api: mocks.api, triggerDownload: vi.fn() }));
vi.mock('../router', () => ({ useRoute: () => ({ navigate: mocks.navigate }) }));
vi.mock('../state', () => ({ useApp: () => mocks.state.value }));

const defaults = {
  run: { n_GALLOP_runs: 5, n_GALLOP_iters: 100 },
  structure: { temperature: 0 },
  pso: { n_swarms: 10, swarm_size: 1000, particle_count_mode: 'manual' },
  optimiser: { optim: 'Adam', n_LO_iters: 25, restraints: [] },
  backend: { triton_block_mode: 'manual', intensity_triton_blocks: 'default', triton_block_s: 128 },
};

const schema = {
  sections: [
    {
      id: 'structure',
      title: 'Structure',
      description: '',
      fields: [
        {
          path: 'structure.temperature',
          section: 'structure',
          key: 'temperature',
          label: 'Data collection temperature',
          description: '',
          level: 'advanced',
          kind: 'float',
          default: 0,
        },
      ],
    },
    {
      id: 'pso',
      title: 'Particle swarm',
      description: '',
      fields: [
        {
          path: 'pso.particle_count_mode',
          section: 'pso',
          key: 'particle_count_mode',
          label: 'Particle count mode',
          description: '',
          level: 'advanced',
          kind: 'enum',
          options: ['manual', 'auto_throughput'],
          default: 'manual',
        },
      ],
    },
    {
      id: 'optimiser',
      title: 'Local optimiser',
      description: '',
      fields: [
        {
          path: 'optimiser.restraints',
          section: 'optimiser',
          key: 'restraints',
          label: 'Restraints',
          description: '',
          level: 'standard',
          kind: 'restraints',
          default: [],
        },
      ],
    },
    {
      id: 'backend',
      title: 'Backend',
      description: '',
      fields: [
        {
          path: 'backend.triton_block_mode',
          section: 'backend',
          key: 'triton_block_mode',
          label: 'CUDA kernel block size mode',
          description: '',
          level: 'expert',
          kind: 'enum',
          options: ['manual', 'auto'],
          default: 'manual',
        },
        {
          path: 'backend.intensity_triton_blocks',
          section: 'backend',
          key: 'intensity_triton_blocks',
          label: 'Intensity CUDA kernel block sizes',
          description: '',
          level: 'expert',
          kind: 'enum',
          options: ['default', 'auto'],
          default: 'default',
        },
      ],
    },
  ],
  defaults,
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: [],
} as unknown as SettingsSchema;

function makeDraft(): Draft {
  return {
    source: 'upload',
    example_id: null,
    program: 'DASH',
    files: [],
    settings: {
      run: { n_GALLOP_runs: 2, n_GALLOP_iters: 50 },
      structure: { temperature: 298 },
      pso: { n_swarms: 3, swarm_size: 500, particle_count_mode: 'auto_throughput' },
      optimiser: {
        optim: 'Adam',
        n_LO_iters: 25,
        restraints: [{ type: 'distance', atoms: ['C1', 'C2'], target: 1.5 }],
      },
      backend: { triton_block_mode: 'auto', intensity_triton_blocks: 'auto', triton_block_s: 128 },
    },
    launch: { structure_name: 'Current structure', profile: false, step: 1, save_trajectories: false, memory_opt: false },
    h_torsion_choice: null,
    acknowledgements: [],
    preset_id: null,
  };
}

const preset: Preset = {
  id: 'destructive-preset',
  name: 'Destructive preset',
  description: 'Replaces draft-specific data.',
  source: 'user',
  settings: {
    run: { n_GALLOP_runs: 1, n_GALLOP_iters: 20 },
    structure: { temperature: 0 },
    pso: { n_swarms: 10, swarm_size: 1000, particle_count_mode: 'manual' },
    optimiser: { optim: 'Adam', n_LO_iters: 25, restraints: [] },
    backend: { triton_block_mode: 'manual', intensity_triton_blocks: 'default', triton_block_s: 128 },
  },
  launch: { structure_name: 'Preset structure', profile: true, step: 2, save_trajectories: false, memory_opt: true },
  changed_count: 3,
  changed_fields: ['run.n_GALLOP_runs', 'structure.temperature', 'pso.particle_count_mode'],
  illustrative: false,
};

describe('Presets screen apply safety', () => {
  let currentDraft: Draft;
  let updateDraft: ReturnType<typeof vi.fn>;
  let pushToast: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    vi.clearAllMocks();
    currentDraft = makeDraft();
    updateDraft = vi.fn((mutator: (draft: Draft) => void) => {
      const next = structuredClone(currentDraft);
      mutator(next);
      currentDraft = next;
    });
    pushToast = vi.fn();
    mocks.state.value = {
      presets: [preset],
      reloadPresets: vi.fn().mockResolvedValue(undefined),
      draft: currentDraft,
      updateDraft,
      pushToast,
      schema,
    };
  });

  afterEach(() => cleanup());

  it('previews destructive changes and structure-name replacement before applying from Presets', async () => {
    render(<PresetsSection />);
    fireEvent.click(screen.getByRole('button', { name: 'Apply to draft run' }));
    const dialog = await screen.findByRole('dialog');
    expect(dialog.textContent).toContain('Apply preset · Destructive preset');
    expect(dialog.textContent).toContain('Applying this preset will reset current work');
    expect(within(dialog).getByText(/1 restraint in the current draft will be removed/)).toBeTruthy();
    expect(within(dialog).getByText(/Collection temperature \(298 K\) will be reset to 0 K/)).toBeTruthy();
    expect(within(dialog).getByText(/Performance tuning will stop using: automatic particle count/)).toBeTruthy();
    expect(
      within(dialog).getByText(/The preset will replace the current structure name “Current structure” with “Preset structure”/),
    ).toBeTruthy();
    expect(within(dialog).getByText('Launch options included')).toBeTruthy();
    expect(updateDraft).not.toHaveBeenCalled();

    fireEvent.click(within(dialog).getByRole('button', { name: 'Apply preset' }));
    await waitFor(() => expect(updateDraft).toHaveBeenCalledTimes(1));
    expect(currentDraft.preset_id).toBe('destructive-preset');
    expect(currentDraft.settings.structure.temperature).toBe(0);
    expect(currentDraft.settings.optimiser.restraints).toEqual([]);
    expect(currentDraft.settings.pso.particle_count_mode).toBe('manual');
    expect(currentDraft.launch.structure_name).toBe('Preset structure');
    expect(mocks.navigate).toHaveBeenCalledWith('/setup/settings');
    const toast = pushToast.mock.calls[0];
    expect(toast[0]).toContain('Applied preset');
    expect(toast[2].action.label).toBe('Undo');
    toast[2].action.onClick();
    expect(currentDraft.settings.optimiser.restraints).toHaveLength(1);
    expect(currentDraft.launch.structure_name).toBe('Current structure');
  });

  it('cancels without changing the draft', async () => {
    render(<PresetsSection />);
    fireEvent.click(screen.getByRole('button', { name: 'Apply to draft run' }));
    const dialog = await screen.findByRole('dialog');
    expect(updateDraft).not.toHaveBeenCalled();
    fireEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
    expect(updateDraft).not.toHaveBeenCalled();
    expect(currentDraft.settings.structure.temperature).toBe(298);
  });
});
