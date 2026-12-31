// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { SavePresetModal } from './SavePresetModal';
import type { Draft, SettingsSchema } from '../types';

const mocks = vi.hoisted(() => ({
  api: { createPreset: vi.fn() },
  state: { value: {} as Record<string, any> },
}));

vi.mock('../api', () => ({ api: mocks.api }));

vi.mock('../state', () => ({ useApp: () => mocks.state.value }));

const schema = {
  sections: [],
  defaults: {
    optimiser: { restraints: [] },
    structure: { temperature: 0 },
  },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: [],
} as unknown as SettingsSchema;

function makeDraft(options?: { restraints?: any[]; temperature?: number }): Draft {
  return {
    source: 'upload',
    example_id: null,
    program: 'DASH',
    files: [],
    settings: {
      optimiser: { restraints: options?.restraints ?? [] },
      structure: { temperature: options?.temperature ?? 0 },
    },
    launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
    h_torsion_choice: null,
    acknowledgements: [],
    preset_id: null,
  };
}

describe('SavePresetModal draft-specific data safety', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.api.createPreset.mockResolvedValue({
      id: 'user-1',
      name: 'My preset',
      description: '',
      source: 'user',
      settings: {},
      launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
      changed_count: 2,
      changed_fields: [],
      illustrative: false,
    });
  });

  afterEach(() => cleanup());

  it('warns when restraints and collection temperature are set and includes them by default', async () => {
    const draft = makeDraft({
      restraints: [{ type: 'distance', atoms: ['C1', 'C2'], target: 1.5 }],
      temperature: 298,
    });
    const updateDraft = vi.fn();
    mocks.state.value = {
      draft,
      schema,
      reloadPresets: vi.fn().mockResolvedValue(undefined),
      updateDraft,
      pushToast: vi.fn(),
    };
    render(<SavePresetModal open onClose={() => undefined} />);

    expect(screen.getByText('This draft contains draft-specific structure data')).toBeTruthy();
    expect(screen.getByText(/current draft is not changed/)).toBeTruthy();
    const restraintBox = screen.getByRole('checkbox', { name: /Include 1 restraint in the saved preset/ }) as HTMLInputElement;
    const temperatureBox = screen.getByRole('checkbox', {
      name: /Include collection temperature \(298 K\) in the saved preset/,
    }) as HTMLInputElement;
    expect(restraintBox.checked).toBe(true);
    expect(temperatureBox.checked).toBe(true);

    fireEvent.change(screen.getByLabelText('Preset name'), { target: { value: 'My preset' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save preset' }));
    await waitFor(() => expect(mocks.api.createPreset).toHaveBeenCalled());
    const payload = mocks.api.createPreset.mock.calls[0][0];
    expect(payload.settings.optimiser.restraints).toEqual([
      { type: 'distance', atoms: ['C1', 'C2'], target: 1.5 },
    ]);
    expect(payload.settings.structure.temperature).toBe(298);
    expect(updateDraft).toHaveBeenCalled();
  });

  it('lets the user exclude restraints and temperature from the submitted preset without changing the draft', async () => {
    const draft = makeDraft({
      restraints: [{ type: 'distance', atoms: ['C1', 'C2'], target: 1.5 }],
      temperature: 298,
    });
    const original = structuredClone(draft);
    mocks.state.value = {
      draft,
      schema,
      reloadPresets: vi.fn().mockResolvedValue(undefined),
      updateDraft: vi.fn(),
      pushToast: vi.fn(),
    };
    render(<SavePresetModal open onClose={() => undefined} />);

    const restraintBox = screen.getByRole('checkbox', { name: /Include 1 restraint in the saved preset/ });
    const temperatureBox = screen.getByRole('checkbox', {
      name: /Include collection temperature \(298 K\) in the saved preset/,
    });
    fireEvent.click(restraintBox);
    fireEvent.click(temperatureBox);
    expect(screen.getByText(/saved with an empty restraint list/)).toBeTruthy();
    expect(screen.getByText(/saved as 0 K/)).toBeTruthy();

    fireEvent.change(screen.getByLabelText('Preset name'), { target: { value: 'Clean preset' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save preset' }));
    await waitFor(() => expect(mocks.api.createPreset).toHaveBeenCalled());
    const payload = mocks.api.createPreset.mock.calls[0][0];
    expect(payload.settings.optimiser.restraints).toEqual([]);
    expect(payload.settings.structure.temperature).toBe(0);
    expect(draft).toEqual(original);
  });

  it('does not warn when neither restraints nor collection temperature are set', () => {
    mocks.state.value = {
      draft: makeDraft(),
      schema,
      reloadPresets: vi.fn().mockResolvedValue(undefined),
      updateDraft: vi.fn(),
      pushToast: vi.fn(),
    };
    render(<SavePresetModal open onClose={() => undefined} />);
    expect(screen.queryByText('This draft contains draft-specific structure data')).toBeNull();
    expect(screen.queryByRole('checkbox', { name: /Include/ })).toBeNull();
  });
});
