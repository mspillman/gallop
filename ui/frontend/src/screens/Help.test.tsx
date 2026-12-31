// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { RouterProvider } from '../router';
import { AppStateProvider } from '../state';
import { HelpScreen } from './Help';
import type { Draft, SettingsSchema, SystemInfo, ValidationResult, WorkspaceOverview } from '../types';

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

vi.mock('../api', () => ({ api: mocks.api, ApiError: mocks.MockApiError }));

const schema = {
  sections: [],
  defaults: { structure: { ignore_H_atoms: true } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: [],
} as unknown as SettingsSchema;

const draft: Draft = {
  source: 'upload',
  example_id: null,
  program: 'DASH',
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

async function renderHelp(path: string) {
  mocks.api.getSystem.mockResolvedValue(system);
  mocks.api.getSettingsSchema.mockResolvedValue(schema);
  mocks.api.getExamples.mockResolvedValue([]);
  mocks.api.listPresets.mockResolvedValue([]);
  mocks.api.listWorkspaces.mockResolvedValue([workspace]);
  mocks.api.getWorkspace.mockResolvedValue(workspace);
  mocks.api.getDraft.mockResolvedValue({ draft, version: 1, updated_at: '2026-05-01T00:00:00Z' });
  mocks.api.validate.mockResolvedValue(validation);
  mocks.api.listRuns.mockResolvedValue([]);
  window.history.replaceState(null, '', path);
  render(
    <RouterProvider>
      <AppStateProvider>
        <HelpScreen />
      </AppStateProvider>
    </RouterProvider>,
  );
  await screen.findByRole('heading', { name: 'Help & docs' });
}

describe('Help documentation invariants', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
  });

  afterEach(() => cleanup());

  it('documents the reachable quickstart, shortcuts, worker process and static asset path', async () => {
    await renderHelp('/help/quickstart');
    expect(screen.getByText(/Use in Setup/)).toBeTruthy();
    expect(screen.getByText(/Solve with defaults/)).toBeTruthy();
    expect(screen.getAllByText(/gallop\/ui\/static/).length).toBeGreaterThan(0);
    expect(screen.getByText(/src\/gallop\/ui\/static/)).toBeTruthy();
    expect(screen.getByText(/separate spawned worker process/)).toBeTruthy();
    expect(screen.getByText(/from any Setup step when it is ready/)).toBeTruthy();
    expect(screen.queryByText(/Use the Solve with defaults example/)).toBeNull();
    expect(screen.queryByText(/supervised server process/)).toBeNull();
  });

  it('distinguishes DASH profile chi-squared from static GSAS-II profiles and documents loss formulas', async () => {
    await renderHelp('/help/results');
    expect(screen.getByText(/GSAS-II static profile/)).toBeTruthy();
    expect(screen.getAllByText(/DASH-only/).length).toBeGreaterThan(0);
    expect(screen.getByText(/weighted restraint penalty/)).toBeTruthy();
    expect(screen.getByText(/removes one redundant rotational DoF/)).toBeTruthy();
    expect(screen.getAllByText(/array/).length).toBeGreaterThan(0);
    expect(screen.queryByText(/existing app/i)).toBeNull();
  });

  it('documents current restraint selectors, OOM recovery, interrupted runs and the workspace layout', async () => {
    await renderHelp('/help/restraints');
    expect(screen.getByText(/generated automatically/)).toBeTruthy();
    expect(screen.queryByText(/not exposed in this editor/)).toBeNull();

    cleanup();
    await renderHelp('/help/troubleshooting');
    expect(
      screen.getByText(
        /particle count switched to Manual at up to half of the previous effective population where it can be reduced/,
      ),
    ).toBeTruthy();
    expect(screen.getByText(/1-particle population cannot be halved further/)).toBeTruthy();
    expect(screen.getByText(/without raising values already below the floor/)).toBeTruthy();
    expect(screen.getByText(/Auto cannot re-select the same or a larger count/)).toBeTruthy();
    expect(screen.getByText(/writes a final log and manifest/)).toBeTruthy();
    expect(screen.getByText(/workspaces\/<workspace-id>\//)).toBeTruthy();
  });

  it('does not claim unreachable library or settings-export features in About', async () => {
    await renderHelp('/help/diagnostics');
    const about = await screen.findByText(/Implemented:/);
    expect(about.textContent).toContain('preset export/apply');
    expect(about.textContent).toContain('settings import');
    expect(about.textContent).toContain('standalone library browser are not exposed');
    expect(about.textContent).not.toContain('presets and settings import/export');
  });

  it('documents performance tuning, master switch, effective particles, estimate/recompute and preset safety', async () => {
    await renderHelp('/help/results');
    expect(screen.getByText('Performance tuning: particles and CUDA kernel blocks')).toBeTruthy();
    expect(screen.getByText(/Performance tuning: Auto/)).toBeTruthy();
    expect(screen.getByText(/Auto particle count/)).toBeTruthy();
    expect(screen.getByText(/Effective particles/)).toBeTruthy();
    expect(screen.getByText(/Device limits and fallback/)).toBeTruthy();
    expect(screen.getByText(/Performance check \(Estimate and Recompute\)/)).toBeTruthy();
    expect(screen.getByText(/Cache and provenance/)).toBeTruthy();
    expect(screen.getByText(/does not add internal local-step chunking/)).toBeTruthy();
    expect(screen.getAllByText(/tuning_cache/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/single CUDA device/).length).toBeGreaterThan(0);
    expect(screen.getByText(/particles evaluated per/)).toBeTruthy();
    expect(screen.getAllByText(/Recompute ignoring cache/).length).toBeGreaterThan(0);
    expect(screen.getByText(/CUDA kernel block tuning may additionally probe and cache on first use/)).toBeTruthy();
    expect(screen.queryByText(/probe time budget, 30 s by default/)).toBeNull();
    expect(screen.getByText(/only one estimate probe runs at a time/i)).toBeTruthy();
    expect(screen.getByText(/while a run is active or queued anywhere on this host/)).toBeTruthy();
    expect(screen.getAllByText(/Auto — pending/).length).toBeGreaterThan(0);
    expect(document.body.textContent).toContain(
      'Auto — not resolved (run ended before tuning completed)',
    );
    expect(document.body.textContent).toContain('Particle probing uses a best-effort');
    expect(document.body.textContent).toContain('checked between probe steps and candidates');
    expect(document.body.textContent).toContain('Stop waiting');
    expect(document.body.textContent).toContain(
      'clamped to a positive auto_max_particles cap when one is set',
    );
    expect(document.body.textContent).toContain('per-family budgets (candidate timeout, per-family time budget');
    expect(screen.getByText('Presets and draft-specific data')).toBeTruthy();
    expect(screen.getByText(/exclude either or/)).toBeTruthy();
    expect(screen.getByText(/Structure name is excluded by/)).toBeTruthy();
    expect(screen.getByText(/will be reset/)).toBeTruthy();

    cleanup();
    await renderHelp('/help/troubleshooting');
    expect(screen.getByText('Performance tuning fallback')).toBeTruthy();
    expect(screen.getByText(/falls back without failing the run/)).toBeTruthy();
    expect(screen.getByText(/configured population/)).toBeTruthy();
    expect(document.body.textContent).toContain(
      'clamped to a positive auto_max_particles cap when set',
    );
  });
});
