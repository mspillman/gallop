// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render, waitFor } from '@testing-library/react';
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
  program: 'DASH',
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
  app: { name: 'GALLOP', version: '0.1', ui_version: '0.1' },
  server: { host: '127.0.0.1', port: 8765, loopback: true, bind_host: '127.0.0.1' },
  ui_limits: {},
  default_device: 'cpu',
} as unknown as SystemInfo;

afterEach(() => {
  cleanup();
});

beforeEach(() => {
  Object.values(mocks.api).forEach((mock) => mock.mockReset());
});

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

  it('treats a content-bound GSAS-II acknowledgement as draft content', () => {
    const acknowledged = { ...defaultDraft(), acknowledgements: ['gsas_pickle:gpx-hash'] };
    expect(draftHasContent(acknowledged, schema)).toBe(true);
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
    expect(mocks.api.launchRun).toHaveBeenCalledWith('ws-1', example);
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

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe('workspace and validation guards', () => {
  afterEach(() => {
    vi.clearAllMocks();
  });

  it('ignores a late response from a superseded workspace switch', async () => {
    const state = await mountWith(defaultDraft());
    const ws2 = { ...workspace, id: 'ws-2', name: 'Second', path: '/tmp/ws-2' } as WorkspaceOverview;
    const ws2Draft = { ...exampleDraft(), launch: { ...exampleDraft().launch, structure_name: 'Workspace two draft' } };
    const ws1Reloaded = { ...exampleDraft(), launch: { ...exampleDraft().launch, structure_name: 'Workspace one returned' } };
    const ws2Workspace = deferred<WorkspaceOverview>();
    const ws2DraftResult = deferred<DraftEnvelope>();
    const ws1Workspace = deferred<WorkspaceOverview>();
    const ws1Draft = deferred<DraftEnvelope>();
    mocks.api.putDraft.mockResolvedValue({ draft: exampleDraft(), version: 2, updated_at: '2026-05-01T00:00:00Z' });
    mocks.api.getWorkspace.mockImplementation((id: string) => {
      if (id === 'ws-2') return ws2Workspace.promise;
      if (id === 'ws-1') return ws1Workspace.promise;
      return Promise.resolve(workspace);
    });
    mocks.api.getDraft.mockImplementation((id: string) => {
      if (id === 'ws-2') return ws2DraftResult.promise;
      if (id === 'ws-1') return ws1Draft.promise;
      return Promise.resolve({ draft: defaultDraft(), version: 1, updated_at: '2026-05-01T00:00:00Z' });
    });

    act(() => state.setWorkspaceId('ws-2'));
    await waitFor(() => expect(mocks.api.getWorkspace).toHaveBeenCalledWith('ws-2'));

    // Return to workspace 1 before the workspace 2 request resolves.
    act(() => state.setWorkspaceId('ws-1'));
    await waitFor(() =>
      expect(mocks.api.getWorkspace.mock.calls.filter(([id]) => id === 'ws-1')).toHaveLength(2),
    );

    await act(async () => {
      ws1Workspace.resolve({ ...workspace, name: 'Default returned' });
      ws1Draft.resolve({ draft: ws1Reloaded, version: 7, updated_at: '2026-05-01T00:00:00Z' });
      await Promise.resolve();
    });
    await waitFor(() => expect(app?.workspace?.name).toBe('Default returned'));
    expect(app?.draft?.launch.structure_name).toBe('Workspace one returned');

    await act(async () => {
      ws2Workspace.resolve(ws2);
      ws2DraftResult.resolve({ draft: ws2Draft, version: 3, updated_at: '2026-05-01T00:00:00Z' });
      await Promise.resolve();
    });

    expect(app?.workspace?.id).toBe('ws-1');
    expect(app?.draft?.launch.structure_name).toBe('Workspace one returned');
    expect(app?.version).toBe(7);
  });

  it('ignores an in-flight validation result after the draft is edited', async () => {
    const state = await mountWith(defaultDraft());
    const staleValidation = deferred<ValidationResult>();
    mocks.api.validate.mockImplementationOnce(() => staleValidation.promise);

    await act(async () => {
      void state.refreshValidation();
    });
    expect(mocks.api.validate).toHaveBeenCalledTimes(2);

    act(() => {
      state.updateDraft((next) => {
        next.settings.run.n_GALLOP_runs = 7;
      });
    });

    await act(async () => {
      staleValidation.resolve({
        ...readyValidation(),
        ready: false,
        issues: [{ path: 'files', severity: 'error', code: 'stale_validation', message: 'Stale result' }],
      });
      await Promise.resolve();
    });

    expect(app?.validation?.issues.some((issue) => issue.code === 'stale_validation')).toBe(false);
    expect(app?.validation?.ready).toBe(true);
  });

  it('revalidates the reloaded remote draft after a conflict reload', async () => {
    const state = await mountWith(defaultDraft());
    const remoteDraft = {
      ...exampleDraft(),
      launch: { ...exampleDraft().launch, structure_name: 'Remote draft' },
    };
    const remoteEnvelope: DraftEnvelope = {
      draft: remoteDraft,
      version: 5,
      updated_at: '2026-05-02T00:00:00Z',
    };
    const conflictError = new mocks.MockApiError('Draft changed remotely') as InstanceType<
      typeof mocks.MockApiError
    > & { status: number; extra: Record<string, any> };
    conflictError.status = 409;
    conflictError.extra = { current: remoteEnvelope };
    mocks.api.putDraft.mockRejectedValueOnce(conflictError);

    await act(async () => {
      await state.flushSave();
    });
    await waitFor(() => expect(app?.conflict?.version).toBe(5));

    const remoteValidation = { ...readyValidation(), derived_name: 'Remote draft' };
    mocks.api.validate.mockResolvedValueOnce(remoteValidation);
    act(() => app!.resolveConflictReload());

    await waitFor(() => expect(app?.draft?.launch.structure_name).toBe('Remote draft'));
    expect(app?.version).toBe(5);
    await waitFor(() =>
      expect(mocks.api.validate).toHaveBeenCalledWith('ws-1', expect.objectContaining({ launch: expect.objectContaining({ structure_name: 'Remote draft' }) })),
    );
    await waitFor(() => expect(app?.validation?.derived_name).toBe('Remote draft'));
  });
});
