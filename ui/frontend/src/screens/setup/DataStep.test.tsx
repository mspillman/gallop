// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { AppStateProvider, useApp } from '../../state';
import { DataStep } from './DataStep';
import type { Draft, DraftEnvelope, SettingsSchema, SystemInfo, ValidationResult, WorkspaceOverview } from '../../types';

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
      uploadFile: vi.fn(),
    },
    MockApiError,
  };
});

vi.mock('../../api', () => ({ api: mocks.api, ApiError: mocks.MockApiError }));

const schema = {
  sections: [],
  defaults: { run: { n_GALLOP_runs: 5 } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: ['run.n_GALLOP_runs'],
} as unknown as SettingsSchema;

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
  settings: { run: { n_GALLOP_runs: 5 } },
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
  ready: false,
  issues: [],
  structure: null,
  derived_name: '',
  slug: '',
  planned: {},
  changed_fields: [],
};

let app: ReturnType<typeof useApp> | null = null;
function Harness() {
  app = useApp();
  return <DataStep onNext={() => undefined} />;
}

async function renderDataStep() {
  const envelope: DraftEnvelope = { draft, version: 1, updated_at: '2026-05-01T00:00:00Z' };
  mocks.api.getSystem.mockResolvedValue(system);
  mocks.api.getSettingsSchema.mockResolvedValue(schema);
  mocks.api.getExamples.mockResolvedValue([]);
  mocks.api.listPresets.mockResolvedValue([]);
  mocks.api.listWorkspaces.mockResolvedValue([workspace]);
  mocks.api.getWorkspace.mockResolvedValue(workspace);
  mocks.api.getDraft.mockResolvedValue(envelope);
  mocks.api.putDraft.mockResolvedValue(envelope);
  mocks.api.validate.mockResolvedValue(validation);
  mocks.api.listRuns.mockResolvedValue([]);
  mocks.api.uploadFile.mockResolvedValue({
    file: {
      file_id: 'zm-new',
      original_name: 'duplicate.zmatrix',
      role: 'zmatrix',
      size: 10,
      sha256: 'zmhash',
      kind: 'zmatrix',
      source: 'upload',
    },
    warnings: ['Auto-renamed duplicate atom labels in `duplicate.zmatrix` to keep labels unique: C1 → C1_2.'],
  });
  render(
    <AppStateProvider>
      <Harness />
    </AppStateProvider>,
  );
  await screen.findByText(/I trust these \.gpx sources/);
}

describe('DataStep GSAS-II acknowledgement', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
  });

  afterEach(() => cleanup());

  it('acknowledges every gpx file by its content hash and labels the upload controls', async () => {
    await renderDataStep();
    expect(screen.getByLabelText('Upload GSAS-II files')).toBeTruthy();
    expect(screen.getByRole('button', { name: /Drop or select GSAS-II files/ })).toBeTruthy();

    const checkbox = screen.getByRole('checkbox', { name: /I trust these \.gpx sources/ }) as HTMLInputElement;
    expect(checkbox.checked).toBe(false);
    expect(screen.getByText(/first\.gpx, second\.gpx/)).toBeTruthy();

    fireEvent.click(checkbox);
    await waitFor(() =>
      expect(app?.draft?.acknowledgements).toEqual(['gsas_pickle:hash-one', 'gsas_pickle:hash-two']),
    );
    expect(checkbox.checked).toBe(true);

    fireEvent.click(checkbox);
    await waitFor(() => expect(app?.draft?.acknowledgements).toEqual([]));
  });

  it('shows auto-rename warnings from uploaded Z-matrix files', async () => {
    await renderDataStep();
    const input = document.getElementById('file-upload-input') as HTMLInputElement;
    const file = new File(['duplicate'], 'duplicate.zmatrix', { type: 'application/octet-stream' });
    fireEvent.change(input, { target: { files: [file] } });
    await waitFor(() => expect(screen.getByText('Atom labels auto-renamed')).toBeTruthy());
    expect(screen.getByText(/Auto-renamed duplicate atom labels/)).toBeTruthy();
  });
});
