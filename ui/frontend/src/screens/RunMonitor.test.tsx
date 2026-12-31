// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { RouterProvider } from '../router';
import { RunMonitorScreen } from './RunMonitor';
import type { Draft, DraftEnvelope, RunSnapshot } from '../types';

const mocks = vi.hoisted(() => {
  class MockApiError extends Error {
    status = 0;
    issues: any[] = [];
    extra = {};
  }
  return {
    api: {
      getRun: vi.fn(),
      getLog: vi.fn(),
      duplicateRun: vi.fn(),
      putDraft: vi.fn(),
      rerun: vi.fn(),
      cancelRun: vi.fn(),
      artifactUrl: vi.fn((runId: string, key: string) => `/api/v1/runs/${runId}/artifacts/${key}`),
      eventsUrl: vi.fn((runId: string) => `/api/v1/runs/${runId}/events?after=0`),
      getProfileSeries: vi.fn(),
      getSwarmSeries: vi.fn(),
      getSwarmSeriesFull: vi.fn(),
    },
    state: {
      value: {} as Record<string, any>,
    },
    MockApiError,
  };
});

vi.mock('../api', () => ({ api: mocks.api, ApiError: mocks.MockApiError, triggerDownload: vi.fn() }));
vi.mock('../state', () => ({ useApp: () => mocks.state.value }));
vi.mock('../components/Charts', () => ({
  LearningRateChart: () => <div />,
  LineChart: () => <div />,
}));
vi.mock('../components/LivePlots', () => ({ LivePlots: () => <div /> }));
vi.mock('../components/IterationsTable', () => ({ IterationsTable: () => <div /> }));

const draft: Draft = {
  source: 'upload',
  example_id: null,
  program: 'DASH',
  files: [],
  settings: {
    pso: { swarm_size: 1000 },
    calculation: { reflection_percentage: 100 },
    structure: { ignore_H_atoms: true },
  },
  launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
};

const oomRun = {
  id: 'run-oom',
  workspace_id: 'ws-old',
  name: 'OOM run',
  slug: 'oom-run',
  status: 'failed',
  phase: 'running',
  created_at: '2026-05-01T10:00:00Z',
  started_at: '2026-05-01T10:00:00Z',
  finished_at: '2026-05-01T10:01:00Z',
  run_index: 1,
  total_runs: 1,
  iteration: 1,
  total_iterations: 1,
  elapsed_seconds: 60,
  metadata: {},
  warnings: [],
  markers: [],
  artifacts: [],
  error: {
    code: 'oom',
    message: 'GPU out of memory',
    phase: 'running',
    recovery: ['Reduce particles or reflections.'],
    raw: 'torch.OutOfMemoryError',
  },
  events_revision: 0,
  cancel_requested: false,
  provenance: {
    program: 'DASH',
    structure_name: 'OOM run',
    input_files: [],
    request: {},
    settings: draft.settings,
    launch: draft.launch,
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

describe('RunMonitor OOM duplicate with reduced load', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
    mocks.state.value = {
      workspaceId: 'ws-old',
      setWorkspaceId: vi.fn(),
      applyDraft: vi.fn().mockResolvedValue(undefined),
      updateDraft: vi.fn(),
      pushToast: vi.fn(),
      refreshActiveRun: vi.fn().mockResolvedValue(undefined),
      theme: 'light',
    };
    mocks.api.getRun.mockResolvedValue(oomRun);
    mocks.api.getLog.mockRejectedValue(new Error('no log'));
    mocks.api.duplicateRun.mockResolvedValue({
      workspace_id: 'ws-other',
      draft: { draft, version: 4, updated_at: '2026-05-02T00:00:00Z' },
    });
    mocks.api.putDraft.mockImplementation(async (_workspaceId: string, submitted: Draft, version: number) => ({
      draft: submitted,
      version: version + 1,
      updated_at: '2026-05-02T00:00:00Z',
    }));
  });

  afterEach(() => cleanup());

  it('persists reductions to the target workspace even when duplicating across workspaces', async () => {
    window.history.replaceState(null, '', '/runs/run-oom');
    render(
      <RouterProvider>
        <RunMonitorScreen runId="run-oom" />
      </RouterProvider>,
    );

    const button = await screen.findByRole('button', { name: 'Duplicate with reduced load' });
    fireEvent.click(button);

    await waitFor(() => expect(mocks.api.putDraft).toHaveBeenCalled());
    const [targetWorkspace, submitted, expectedVersion] = mocks.api.putDraft.mock.calls[0] as [string, Draft, number];
    expect(targetWorkspace).toBe('ws-other');
    expect(expectedVersion).toBe(4);
    expect(submitted.settings.pso.swarm_size).toBe(500);
    expect(submitted.settings.calculation.reflection_percentage).toBe(50);
    expect(submitted.launch.memory_opt).toBe(true);
    expect(mocks.state.value.setWorkspaceId).toHaveBeenCalledWith('ws-other');
    expect(mocks.state.value.applyDraft).not.toHaveBeenCalled();
    await waitFor(() => expect(window.location.pathname).toBe('/setup/settings'));
  });
});
