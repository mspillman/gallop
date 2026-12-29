// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, waitFor } from '@testing-library/react';
import { AppStateProvider, draftHasContent, useApp } from './state';
import type {
  Draft,
  DraftEnvelope,
  SettingsSchema,
  SystemInfo,
  ValidationResult,
  WorkspaceOverview,
} from './types';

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
      loadExample: vi.fn(),
      launchRun: vi.fn(),
      listRuns: vi.fn(),
    },
    MockApiError,
  };
});

vi.mock('./api', () => ({ api: mocks.api, ApiError: mocks.MockApiError }));

const schema = {
  sections: [],
  defaults: { run: { n_GALLOP_runs: 5 }, pso: { n_swarms: 10 } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: ['run.n_GALLOP_runs', 'pso.n_swarms'],
} as unknown as SettingsSchema;

const defaultDraft = (): Draft => ({
  source: 'upload',
  example_id: null,
  programme: 'DASH',
  files: [],
  settings: { run: { n_GALLOP_runs: 5 }, pso: { n_swarms: 10 } },
  launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
});

const exampleDraft = (): Draft => ({
  ...defaultDraft(),
  source: 'example',
  example_id: 'famotidine-form-b',
  files: [
    {
      file_id: 'f1',
      original_name: 'famotidine.sdi',
      role: 'primary',
      size: 1024,
      sha256: 'abc',
      kind: 'dash_sdi',
      source: 'example',
    },
  ],
  launch: { ...defaultDraft().launch, structure_name: 'Famotidine form B' },
});

const readyValidation = (): ValidationResult => ({
  ready: true,
  issues: [],
  structure: null,
  derived_name: 'Famotidine form B',
  slug: 'famotidine-form-b',
  planned: {},
  changed_fields: [],
});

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
  app: { name: 'GALLOP', version: '0.1', prototype_version: '0.1' },
  server: { host: '127.0.0.1', port: 8765, loopback: true, bind_host: '127.0.0.1' },
  prototype_limits: {},
  default_device: 'cpu',
} as unknown as SystemInfo;

let app: ReturnType<typeof useApp> | null = null;
function Harness() {
  app = useApp();
  return null;
}

async function mountWith(draft: Draft) {
  const envelope: DraftEnvelope = { draft, version: 1, updated_at: '2026-05-01T00:00:00Z' };
  mocks.api.getSystem.mockResolvedValue(system);
  mocks.api.getSettingsSchema.mockResolvedValue(schema);
  mocks.api.getExamples.mockResolvedValue([]);
  mocks.api.listPresets.mockResolvedValue([]);
  mocks.api.listWorkspaces.mockResolvedValue([workspace]);
  mocks.api.getWorkspace.mockResolvedValue(workspace);
  mocks.api.getDraft.mockResolvedValue(envelope);
  mocks.api.validate.mockResolvedValue(readyValidation());
  mocks.api.listRuns.mockResolvedValue([]);
  app = null;
  render(
    <AppStateProvider>
      <Harness />
    </AppStateProvider>,
  );
  await waitFor(() => expect(app?.bootstrapping).toBe(false));
  return app!;
}

describe('draftHasContent', () => {
  it('treats a reset draft as empty', () => {
    expect(draftHasContent(defaultDraft(), schema)).toBe(false);
  });

  it('detects uploaded or example files', () => {
    expect(draftHasContent(exampleDraft(), schema)).toBe(true);
  });

  it('detects an example selection without files', () => {
    expect(draftHasContent({ ...defaultDraft(), example_id: 'famotidine-form-b' }, schema)).toBe(true);
  });

  it('detects non-default settings and launch options', () => {
    const changedSettings = defaultDraft();
    changedSettings.settings.run.n_GALLOP_runs = 9;
    expect(draftHasContent(changedSettings, schema)).toBe(true);

    const changedLaunch = defaultDraft();
    changedLaunch.launch.profile = true;
    expect(draftHasContent(changedLaunch, schema)).toBe(true);
  });
});

describe('quickSolve', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('loads an example and launches it without visiting Setup', async () => {
    const draft = await mountWith(defaultDraft());
    const example = exampleDraft();
    mocks.api.loadExample.mockResolvedValue({ draft: example, version: 2, updated_at: '2026-05-01T00:00:00Z' });
    mocks.api.launchRun.mockResolvedValue({ run_id: 'run-1', status: 'queued', queued: false });

    const runId = await draft.quickSolve('famotidine-form-b');

    expect(runId).toBe('run-1');
    expect(mocks.api.loadExample).toHaveBeenCalledWith('ws-1', 'famotidine-form-b');
    expect(mocks.api.launchRun).toHaveBeenCalledWith('ws-1', false, example);
    expect(mocks.api.listRuns).toHaveBeenCalled();
  });

  it('refuses to launch when validation reports a blocker', async () => {
    const draft = await mountWith(defaultDraft());
    mocks.api.validate.mockResolvedValue({
      ...readyValidation(),
      ready: false,
      issues: [{ path: 'files', severity: 'error', code: 'missing_files', message: 'Missing data files.' }],
    });

    await expect(draft.quickSolve()).rejects.toThrow(/not ready to launch/);
    expect(mocks.api.launchRun).not.toHaveBeenCalled();
  });
});

describe('resetDraft', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('replaces the draft with library defaults', async () => {
    const loaded = exampleDraft();
    const draft = await mountWith(loaded);
    const fresh = defaultDraft();
    mocks.api.putDraft.mockResolvedValue({ draft: fresh, version: 3, updated_at: '2026-05-01T00:00:00Z' });

    await draft.resetDraft();

    const [, submitted] = mocks.api.putDraft.mock.calls[0];
    expect((submitted as Draft).files).toEqual([]);
    expect((submitted as Draft).settings).toEqual(schema.defaults);
    expect((submitted as Draft).example_id).toBeNull();
    await waitFor(() => expect(app?.draft?.files).toEqual([]));
  });
});
