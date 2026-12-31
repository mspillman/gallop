// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import { RouterProvider } from '../router';
import { AppStateProvider } from '../state';
import { ResultsScreen } from './Results';
import type { Draft, ProfileSeries, RunSnapshot, SettingsSchema, SystemInfo, ValidationResult, WorkspaceOverview } from '../types';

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
      getRun: vi.fn(),
      getProfileSeries: vi.fn(),
    },
    MockApiError,
  };
});

vi.mock('../api', () => ({ api: mocks.api, ApiError: mocks.MockApiError, triggerDownload: vi.fn() }));

vi.mock('../components/Charts', () => ({
  alignProfileSeries: (data: ProfileSeries) =>
    data.x.map((x, index) => ({
      x,
      observed: data.observed[index],
      calculated: data.calculated[index],
      residual: data.residual[index],
    })),
  LearningRateChart: () => <div />,
  LineChart: () => <div />,
  PatternPreviewChart: () => <div />,
  ProfileChart: () => <div data-testid="profile-chart" />,
  SwarmPlot: () => <div />,
  summariseSwarms: () => [],
}));

vi.mock('../components/StructureViewer', () => ({
  StructureViewer: () => <div data-testid="structure-viewer" />,
}));

const schema = {
  sections: [],
  defaults: { structure: { ignore_H_atoms: true } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: [],
} as unknown as SettingsSchema;

const draft: Draft = {
  source: 'upload',
  example_id: null,
  program: 'GSAS-II',
  files: [],
  settings: { structure: { ignore_H_atoms: true } },
  launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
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
  derived_name: '',
  slug: '',
  planned: {},
  changed_fields: [],
};

const gsasRun = {
  id: 'run-gsas',
  workspace_id: 'ws-1',
  name: 'GSAS-II run',
  slug: 'gsas-run',
  status: 'completed',
  phase: 'completed',
  created_at: '2026-05-01T10:00:00Z',
  started_at: '2026-05-01T10:00:00Z',
  finished_at: '2026-05-01T10:05:00Z',
  run_index: 1,
  total_runs: 1,
  iteration: 1,
  total_iterations: 1,
  best_chisqd: 1.2,
  elapsed_seconds: 60,
  metadata: {},
  warnings: [],
  markers: [],
  artifacts: [],
  events_revision: 0,
  cancel_requested: false,
  provenance: {
    program: 'GSAS-II',
    structure_name: 'GSAS-II run',
    input_files: [],
    request: {},
    settings: { structure: { ignore_H_atoms: true } },
    launch: {},
    metadata: {},
    warnings: [],
    h_torsion_override: false,
  },
  series: [
    {
      index: 0,
      run_index: 1,
      iteration: 1,
      best_chisqd: 1.2,
      mean_chisqd: 2,
      elapsed_seconds: 60,
      markers: [],
      marker_labels: [],
      best_so_far: 1.2,
    },
  ],
  best_iteration_index: 0,
  settings_summary: {},
  input_hashes: {},
  program: 'GSAS-II',
  resolved_backend: 'cpu',
  device: 'cpu',
  seed: 1,
} as unknown as RunSnapshot;

const gsasProfile: ProfileSeries = {
  iteration_index: 0,
  program: 'GSAS-II',
  x: [10, 11],
  observed: [100, 95],
  calculated: [98, 96],
  residual: [0.4, -0.3],
  downsampled: false,
  stride: 1,
  x_label: '2θ (°)',
  stats: {},
};

describe('Results GSAS-II profile', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
    Object.assign(mocks.api, {
      getSystem: vi.fn().mockResolvedValue(system),
      getSettingsSchema: vi.fn().mockResolvedValue(schema),
      getExamples: vi.fn().mockResolvedValue([]),
      listPresets: vi.fn().mockResolvedValue([]),
      listWorkspaces: vi.fn().mockResolvedValue([workspace]),
      getWorkspace: vi.fn().mockResolvedValue(workspace),
      getDraft: vi.fn().mockResolvedValue({ draft, version: 1, updated_at: '2026-05-01T00:00:00Z' }),
      putDraft: vi.fn(),
      validate: vi.fn().mockResolvedValue(validation),
      listRuns: vi.fn().mockResolvedValue([]),
      getRun: vi.fn().mockResolvedValue(gsasRun),
      getProfileSeries: vi.fn().mockResolvedValue(gsasProfile),
    });
  });

  afterEach(() => cleanup());

  it('fetches and plots the static GSAS-II profile instead of staying on a skeleton', async () => {
    window.history.replaceState(null, '', '/results/run-gsas?tab=profile');
    render(
      <RouterProvider>
        <AppStateProvider>
          <ResultsScreen runId="run-gsas" />
        </AppStateProvider>
      </RouterProvider>,
    );

    await waitFor(() => expect(mocks.api.getProfileSeries).toHaveBeenCalledWith('run-gsas', 0));
    expect(await screen.findByText('Profile extracted from the input .gpx')).toBeTruthy();
    expect(screen.getByTestId('profile-chart')).toBeTruthy();
    expect(screen.queryByText(/No profile could be extracted/)).toBeNull();
    expect(screen.queryByText(/Profile data unavailable/)).toBeNull();
  });
});
