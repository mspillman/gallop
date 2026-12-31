// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { RouterProvider } from '../router';
import { CompareScreen } from './Compare';
import type { CompareResponse, RunSnapshot } from '../types';

const mocks = vi.hoisted(() => {
  class MockApiError extends Error {
    status = 0;
    issues: any[] = [];
    extra = {};
  }
  return {
    api: {
      listRuns: vi.fn(),
      compareRuns: vi.fn(),
      getStructure: vi.fn(),
    },
    state: { value: {} as Record<string, any> },
    MockApiError,
  };
});

vi.mock('../api', () => ({
  api: mocks.api,
  ApiError: mocks.MockApiError,
  triggerDownload: vi.fn(),
  downloadJson: vi.fn(),
}));
vi.mock('../state', () => ({ useApp: () => mocks.state.value }));
vi.mock('../components/Charts', () => ({ LineChart: () => <div /> }));
vi.mock('../components/StructureViewer', () => ({ StructureViewer: () => <div /> }));

function makeRun(id: string, name: string): RunSnapshot {
  return {
    id,
    workspace_id: 'ws-1',
    name,
    slug: id,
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
      program: 'DASH',
      structure_name: name,
      input_files: [],
      request: {},
      settings: {},
      launch: {},
      metadata: {},
      warnings: [],
      h_torsion_override: false,
    },
    series: [],
    settings_summary: {},
    input_hashes: {},
    program: 'DASH',
    resolved_backend: 'cpu',
    device: 'cpu',
    seed: 1,
  } as unknown as RunSnapshot;
}

const runs = ['a', 'b', 'c', 'd', 'e'].map((id) => makeRun(`run-${id}`, `Run ${id.toUpperCase()}`));

function compareResponse(ids: string[]): CompareResponse {
  return {
    runs: ids.map((id) => runs.find((run) => run.id === id)!),
    metrics: ids.map(() => ({
      status: 'completed',
      best_chisqd: 1.5,
      best_chisqd_with_h: 2,
      profile_chisqd: null,
      profile_ratio: null,
      elapsed_seconds: 120,
      iterations_completed: 1,
      total_particles: 100,
      program: 'DASH',
      resolved_backend: 'cpu',
      device: 'cpu',
      seed: 1,
      selected_lr: null,
      created_at: '2026-05-01T10:00:00Z',
    })),
    settings_diff: [],
    compatible_inputs: true,
  };
}

async function renderCompare(path: string) {
  mocks.state.value = { workspaceId: 'ws-1', theme: 'light' };
  mocks.api.listRuns.mockResolvedValue(runs);
  mocks.api.compareRuns.mockImplementation(async (ids: string[]) => compareResponse(ids));
  mocks.api.getStructure.mockRejectedValue(new Error('no structure'));
  window.history.replaceState(null, '', path);
  render(
    <RouterProvider>
      <CompareScreen />
    </RouterProvider>,
  );
}

describe('Compare run limit', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
  });

  afterEach(() => cleanup());

  it('enforces the 2–4 run limit when adding runs', async () => {
    await renderCompare('/compare?ids=run-a,run-b');
    await waitFor(() => expect(mocks.api.compareRuns).toHaveBeenCalledWith(['run-a', 'run-b']));

    const select = screen.getByLabelText('Add run to comparison') as HTMLSelectElement;
    fireEvent.change(select, { target: { value: 'run-c' } });
    await waitFor(() => expect(mocks.api.compareRuns).toHaveBeenCalledWith(['run-a', 'run-b', 'run-c']));

    fireEvent.change(select, { target: { value: 'run-d' } });
    await waitFor(() => expect(mocks.api.compareRuns).toHaveBeenCalledWith(['run-a', 'run-b', 'run-c', 'run-d']));

    await waitFor(() => expect((screen.getByLabelText('Add run to comparison') as HTMLSelectElement).disabled).toBe(true));
    expect(screen.getByText('Maximum 4 runs selected')).toBeTruthy();
    expect(mocks.api.compareRuns).toHaveBeenCalledTimes(3);
  });

  it('shows a clear error instead of requesting more than four runs from a URL', async () => {
    await renderCompare('/compare?ids=run-a,run-b,run-c,run-d,run-e');
    expect(await screen.findByText(/Compare supports between 2 and 4 runs/)).toBeTruthy();
    expect(mocks.api.compareRuns).not.toHaveBeenCalled();
  });
});
