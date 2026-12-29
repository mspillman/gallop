// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { RouterProvider } from '../router';
import { AppStateProvider } from '../state';
import { StartScreen } from './Start';
import type { Draft, ExampleSummary, SettingsSchema, SystemInfo, ValidationResult } from '../types';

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

vi.mock('../api', () => ({ api: mocks.api, ApiError: mocks.MockApiError }));

const schema = {
  sections: [],
  defaults: { run: { n_GALLOP_runs: 5 } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: ['run.n_GALLOP_runs'],
} as unknown as SettingsSchema;

const example: ExampleSummary = {
  id: 'famotidine-form-b',
  name: 'Famotidine form B',
  description: 'Fast DASH benchmark.',
  programme: 'DASH',
  files: [{ filename: 'famotidine.sdi', role: 'primary', size: 1024, sha256: 'abc' }],
  zmatrices: ['famotidine.zmatrix'],
  fragments: [],
  total_dof: 12,
  total_atoms: 30,
};

const draftWithFiles: Draft = {
  source: 'example',
  example_id: 'famotidine-form-b',
  programme: 'DASH',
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
  settings: { run: { n_GALLOP_runs: 5 } },
  launch: { structure_name: 'Famotidine form B', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
};

const readyValidation: ValidationResult = {
  ready: true,
  issues: [],
  structure: null,
  derived_name: 'Famotidine form B',
  slug: 'famotidine-form-b',
  planned: {},
  changed_fields: [],
};

function mockBootstrap(draft: Draft) {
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
  mocks.api.getExamples.mockResolvedValue([example]);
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
  mocks.api.listRuns.mockResolvedValue([]);
}

async function renderStart(draft: Draft) {
  mockBootstrap(draft);
  render(
    <RouterProvider>
      <AppStateProvider>
        <StartScreen />
      </AppStateProvider>
    </RouterProvider>,
  );
  await screen.findByText('Famotidine form B');
}

describe('Start example actions', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.history.replaceState(null, '', '/');
  });

  afterEach(() => cleanup());

  it('guards loading an example over a non-empty draft', async () => {
    await renderStart(draftWithFiles);
    fireEvent.click(await screen.findByRole('button', { name: /Solve with defaults/ }));

    expect(await screen.findByRole('dialog')).toBeTruthy();
    expect(mocks.api.loadExample).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: /Load & solve/ }));
    await waitFor(() => expect(mocks.api.loadExample).toHaveBeenCalledWith('ws-1', 'famotidine-form-b'));
  });

  it('solves an example directly when the draft is untouched', async () => {
    await renderStart({
      source: 'upload',
      example_id: null,
      programme: 'DASH',
      files: [],
      settings: { run: { n_GALLOP_runs: 5 } },
      launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
      h_torsion_choice: null,
      acknowledgements: [],
      preset_id: null,
    });
    fireEvent.click(await screen.findByRole('button', { name: /Solve with defaults/ }));

    await waitFor(() => expect(mocks.api.loadExample).toHaveBeenCalledWith('ws-1', 'famotidine-form-b'));
    expect(screen.queryByRole('dialog')).toBeNull();
  });
});
