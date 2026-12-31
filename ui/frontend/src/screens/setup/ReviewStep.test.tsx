// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ReviewStep } from './ReviewStep';
import type { Draft, RunSnapshot, ValidationResult } from '../../types';

const mocks = vi.hoisted(() => ({
  api: { listRuns: vi.fn() },
  state: { value: {} as Record<string, any> },
}));

vi.mock('../../api', () => ({ api: mocks.api }));

vi.mock('../../state', () => ({ useApp: () => mocks.state.value }));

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
  settings: { structure: { ignore_H_atoms: true } },
  launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
};

const validation: ValidationResult = {
  ready: true,
  issues: [],
  structure: null,
  derived_name: '',
  slug: '',
  planned: {},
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

describe('ReviewStep acknowledgements and queue notice', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.api.listRuns.mockResolvedValue([activeRun]);
    mocks.state.value = {
      draft,
      updateDraft: vi.fn(),
      validation,
      schema: { sections: [], defaults: {}, launch_defaults: draft.launch, field_order: [] },
      system: null,
      activeRun,
    };
  });

  afterEach(() => cleanup());

  it('acknowledges all current gpx files by hash and explains automatic queueing', async () => {
    const onLaunch = vi.fn();
    let updatedAcknowledgements: string[] = [];
    mocks.state.value.updateDraft = vi.fn((mutator: (next: Draft) => void) => {
      const next = structuredClone(draft);
      mutator(next);
      updatedAcknowledgements = next.acknowledgements;
    });
    render(
      <ReviewStep
        onEdit={() => undefined}
        onBack={() => undefined}
        onLaunch={onLaunch}
        onSavePreset={() => undefined}
        launching={false}
        launchError={null}
        launchIssues={[]}
      />,
    );

    expect(await screen.findByText(/queues this run behind the active run/)).toBeTruthy();
    expect(screen.queryByText(/run concurrently/)).toBeNull();

    const checkbox = screen.getByRole('checkbox', { name: /Files: first\.gpx, second\.gpx/ });
    expect((checkbox as HTMLInputElement).checked).toBe(false);
    fireEvent.click(checkbox);
    expect(updatedAcknowledgements).toEqual(['gsas_pickle:hash-one', 'gsas_pickle:hash-two']);

    fireEvent.click(screen.getByRole('button', { name: 'Launch run' }));
    expect(onLaunch).toHaveBeenCalledTimes(1);
    expect(onLaunch).toHaveBeenCalledWith();
    await waitFor(() => expect(mocks.api.listRuns).toHaveBeenCalled());
  });
});
