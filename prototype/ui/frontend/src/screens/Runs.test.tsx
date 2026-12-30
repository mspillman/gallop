// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { RouterProvider } from '../router';
import { AppStateProvider } from '../state';
import { RunsScreen } from './Runs';
import type { Draft, RunSnapshot, SettingsSchema, SystemInfo, ValidationResult } from '../types';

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
      launchRun: vi.fn(),
      listRuns: vi.fn(),
    },
    MockApiError,
  };
});

vi.mock('../api', () => ({ api: mocks.api, ApiError: mocks.MockApiError }));

const schema = {
  sections: [
    {
      id: 'structure',
      title: 'Structure',
      description: '',
      fields: [
        {
          path: 'structure.ignore_H_atoms',
          section: 'structure',
          key: 'ignore_H_atoms',
          label: 'Exclude hydrogen atoms',
          description: 'Exclude hydrogen atoms from refinement where the Z-matrix allows.',
          level: 'standard',
          kind: 'bool',
          default: true,
        },
      ],
    },
  ],
  defaults: { structure: { ignore_H_atoms: true } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: ['structure.ignore_H_atoms'],
} as unknown as SettingsSchema;

const draft: Draft = {
  source: 'upload',
  example_id: null,
  programme: 'DASH',
  files: [],
  settings: { structure: { ignore_H_atoms: true } },
  launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
};

const readyValidation: ValidationResult = {
  ready: true,
  issues: [],
  structure: null,
  derived_name: '',
  slug: '',
  planned: {},
  changed_fields: [],
};

function makeRun(overrides: Partial<RunSnapshot> & { settings?: Record<string, any>; hashes?: Record<string, string> }): RunSnapshot {
  const { settings, hashes, ...rest } = overrides;
  const base: RunSnapshot = {
    id: 'run-1',
    workspace_id: 'ws-1',
    name: 'Run one',
    slug: 'run-one',
    status: 'completed',
    phase: 'completed',
    created_at: '2026-05-01T10:00:00Z',
    started_at: '2026-05-01T10:00:00Z',
    finished_at: '2026-05-01T10:05:00Z',
    run_index: 1,
    total_runs: 1,
    iteration: 1,
    total_iterations: 1,
    best_chisqd: 1.5,
    elapsed_seconds: 120,
    metadata: {},
    warnings: [],
    markers: [],
    artifacts: [],
    events_revision: 0,
    cancel_requested: false,
    provenance: {
      programme: 'DASH',
      structure_name: rest.name ?? 'Run one',
      input_files: [],
      request: {},
      settings: settings ?? { structure: { ignore_H_atoms: true } },
      launch: {},
      metadata: {},
      warnings: [],
      h_torsion_override: false,
    },
    series: [],
    settings_summary: {},
    input_hashes: hashes ?? { 'famotidine.sdi': 'abc' },
    programme: 'DASH',
    resolved_backend: 'cpu',
    device: 'cpu',
    seed: 1,
  };
  return { ...base, ...rest } as RunSnapshot;
}

function mockBootstrap(runs: RunSnapshot[]) {
  mocks.api.getSystem.mockResolvedValue({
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
    app: { name: 'GALLOP', version: '0.1', prototype_version: '0.1' },
    server: { host: '127.0.0.1', port: 8765, loopback: true, bind_host: '127.0.0.1' },
    prototype_limits: {},
    default_device: 'cpu',
  } as unknown as SystemInfo);
  mocks.api.getSettingsSchema.mockResolvedValue(schema);
  mocks.api.getExamples.mockResolvedValue([]);
  mocks.api.listPresets.mockResolvedValue([]);
  mocks.api.listWorkspaces.mockResolvedValue([
    { id: 'ws-1', name: 'Default', path: '/tmp/ws-1', is_default: true, created_at: '2026-05-01T00:00:00Z', uploads: [] },
  ]);
  mocks.api.getWorkspace.mockResolvedValue({
    id: 'ws-1',
    name: 'Default',
    path: '/tmp/ws-1',
    is_default: true,
    created_at: '2026-05-01T00:00:00Z',
    uploads: [],
  });
  mocks.api.getDraft.mockResolvedValue({ draft, version: 1, updated_at: '2026-05-01T00:00:00Z' });
  mocks.api.validate.mockResolvedValue(readyValidation);
  mocks.api.listRuns.mockResolvedValue(runs);
}

async function renderRuns(runs: RunSnapshot[]) {
  mockBootstrap(runs);
  render(
    <RouterProvider>
      <AppStateProvider>
        <RunsScreen />
      </AppStateProvider>
    </RouterProvider>,
  );
  await screen.findByRole('heading', { name: 'Run history' });
}

function runLinkNames(): string[] {
  const table = screen.getByRole('table');
  return Array.from(table.querySelectorAll('tbody tr td:nth-child(2) a')).map(
    (link) => link.textContent?.trim() ?? '',
  );
}

describe('Runs history', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.history.replaceState(null, '', '/runs');
  });

  afterEach(() => cleanup());

  it('searches run settings and provenance as well as names and ids', async () => {
    await renderRuns([
      makeRun({
        id: 'run-h-included',
        name: 'Hydrogens included run',
        settings: { structure: { ignore_H_atoms: false } },
      }),
      makeRun({
        id: 'run-h-excluded',
        name: 'Hydrogens excluded run',
        settings: { structure: { ignore_H_atoms: true } },
      }),
    ]);

    fireEvent.change(screen.getByLabelText('Search run history'), { target: { value: 'ignore_H_atoms false' } });

    await waitFor(() => expect(runLinkNames()).toEqual(['Hydrogens included run']));
  });

  it('keeps compare and bulk-delete controls visible in a disabled state until runs are selected', async () => {
    await renderRuns([
      makeRun({ id: 'run-a', name: 'Alpha' }),
      makeRun({ id: 'run-b', name: 'Beta' }),
      makeRun({ id: 'run-c', name: 'Gamma' }),
    ]);

    const compareButton = await screen.findByRole('button', { name: 'Select items to compare' });
    expect((compareButton as HTMLButtonElement).disabled).toBe(true);
    const deleteButton = screen.getByRole('button', { name: /Delete selected/ });
    expect((deleteButton as HTMLButtonElement).disabled).toBe(true);

    fireEvent.click(screen.getByLabelText('Select all filtered runs'));
    expect(screen.getByRole('button', { name: 'Compare 3 runs' })).toBeTruthy();
    expect((screen.getByRole('button', { name: /Delete selected/ }) as HTMLButtonElement).disabled).toBe(false);
  });

  it('sorts by best chi-squared with a visible direction indicator', async () => {
    await renderRuns([
      makeRun({ id: 'run-a', name: 'Alpha', best_chisqd: 4.2, created_at: '2026-05-01T10:00:00Z' }),
      makeRun({ id: 'run-b', name: 'Beta', best_chisqd: 1.1, created_at: '2026-05-02T10:00:00Z' }),
      makeRun({ id: 'run-c', name: 'Gamma', best_chisqd: 2.3, created_at: '2026-05-03T10:00:00Z' }),
    ]);

    expect(runLinkNames()).toEqual(['Gamma', 'Beta', 'Alpha']);
    fireEvent.click(screen.getByRole('button', { name: /Best χ²/ }));

    expect(screen.getByRole('columnheader', { name: /Best χ²/ }).getAttribute('aria-sort')).toBe('ascending');
    expect(runLinkNames()).toEqual(['Beta', 'Gamma', 'Alpha']);

    fireEvent.click(screen.getByRole('button', { name: /Best χ²/ }));
    expect(screen.getByRole('columnheader', { name: /Best χ²/ }).getAttribute('aria-sort')).toBe('descending');
    expect(runLinkNames()).toEqual(['Alpha', 'Gamma', 'Beta']);
  });

  it('paginates history with 10, 25, 50 and all-runs controls', async () => {
    const runs = Array.from({ length: 12 }, (_, index) =>
      makeRun({
        id: `run-${index + 1}`,
        name: `Run ${String(index + 1).padStart(2, '0')}`,
        created_at: `2026-05-${String(index + 1).padStart(2, '0')}T10:00:00Z`,
      }),
    );
    await renderRuns(runs);

    expect(runLinkNames()).toHaveLength(12);
    const sizeSelect = screen.getByLabelText('Rows per page');
    expect(Array.from(sizeSelect.querySelectorAll('option')).map((option) => option.textContent)).toEqual([
      '10',
      '25',
      '50',
      'All runs',
    ]);

    fireEvent.change(sizeSelect, { target: { value: '10' } });
    await waitFor(() => expect(runLinkNames()).toHaveLength(10));
    expect(screen.getByText('Page 1 of 2')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: /Next/ }));
    await waitFor(() => expect(runLinkNames()).toHaveLength(2));
    expect(screen.getByText('Page 2 of 2')).toBeTruthy();

    fireEvent.change(sizeSelect, { target: { value: 'all' } });
    await waitFor(() => expect(runLinkNames()).toHaveLength(12));
    expect(screen.getByText('Showing all 12 runs')).toBeTruthy();
  });
});
