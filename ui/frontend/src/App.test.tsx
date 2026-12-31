// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { RouterProvider } from './router';
import { AppStateProvider } from './state';
import { App } from './App';
import type { Draft, Preset, SettingsSchema, SystemInfo, ValidationResult } from './types';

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

vi.mock('./api', () => ({ api: mocks.api, ApiError: mocks.MockApiError }));

const schema = {
  sections: [],
  defaults: { run: { n_GALLOP_runs: 5 } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: ['run.n_GALLOP_runs'],
} as unknown as SettingsSchema;

const draft: Draft = {
  source: 'upload',
  example_id: null,
  program: 'DASH',
  files: [],
  settings: { run: { n_GALLOP_runs: 5 } },
  launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
};

const freshDraft: Draft = {
  ...draft,
  files: [],
  settings: { run: { n_GALLOP_runs: 5 } },
  preset_id: null,
};

const preset: Preset = {
  id: 'quick-check',
  name: 'Quick check',
  description: 'Short illustrative run.',
  source: 'user',
  settings: { run: { n_GALLOP_runs: 2 } },
  launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  changed_count: 1,
  changed_fields: ['run.n_GALLOP_runs'],
  illustrative: true,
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

function mockBootstrap() {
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
    app: { name: 'GALLOP', version: '0.1', ui_version: '0.1' },
    server: { host: '127.0.0.1', port: 8765, loopback: true, bind_host: '127.0.0.1' },
    ui_limits: {},
    default_device: 'cpu',
  } as unknown as SystemInfo);
  mocks.api.getSettingsSchema.mockResolvedValue(schema);
  mocks.api.getExamples.mockResolvedValue([]);
  mocks.api.listPresets.mockResolvedValue([preset]);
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
  mocks.api.putDraft.mockResolvedValue({ draft: freshDraft, version: 2, updated_at: '2026-05-01T00:00:00Z' });
}

async function renderApp(path: string) {
  mockBootstrap();
  window.history.replaceState(null, '', path);
  render(
    <RouterProvider>
      <AppStateProvider>
        <App />
      </AppStateProvider>
    </RouterProvider>,
  );
}

describe('App navigation and draft run actions', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => cleanup());

  it('shows GALLOP without the old workbench subtitle and exposes Presets', async () => {
    await renderApp('/presets');

    expect((await screen.findAllByRole('heading', { name: 'Presets' })).length).toBeGreaterThan(0);
    expect(screen.queryByText(/structure workbench/i)).toBeNull();
    expect(screen.getByRole('link', { name: /Presets/i })).toBeTruthy();
    expect(await screen.findByText('Quick check')).toBeTruthy();
    expect(screen.getByRole('button', { name: /Apply to draft run/i })).toBeTruthy();
  });

  it('clears the draft run from Setup after confirmation', async () => {
    await renderApp('/setup/data');

    fireEvent.click(await screen.findByRole('button', { name: 'Clear draft run' }));
    expect(await screen.findByRole('dialog')).toBeTruthy();
    const confirmButtons = screen.getAllByRole('button', { name: 'Clear draft run' });
    fireEvent.click(confirmButtons[confirmButtons.length - 1]);

    await waitFor(() => expect(mocks.api.putDraft).toHaveBeenCalled());
    const [, submitted] = mocks.api.putDraft.mock.calls[0];
    expect((submitted as Draft).files).toEqual([]);
    expect((submitted as Draft).preset_id).toBeNull();
    expect(window.location.pathname).toBe('/setup/data');
  });
});

describe('workspace modal and shortcut guards', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => cleanup());

  it('keeps focus in the workspace name field while typing across App re-renders', async () => {
    await renderApp('/');
    fireEvent.click(await screen.findByRole('button', { name: 'Create a new workspace' }));
    const input = (await screen.findByLabelText('Workspace name')) as HTMLInputElement;
    await waitFor(() => expect(document.activeElement).toBe(input));

    fireEvent.change(input, { target: { value: 'Test' } });
    expect(input.value).toBe('Test');
    expect(document.activeElement).toBe(input);
  });

  it('ignores Setup launch shortcuts while typing or when a dialog is open', async () => {
    mocks.api.launchRun.mockResolvedValue({ run_id: 'run-1', status: 'queued', queued: false });
    await renderApp('/setup/structure');
    const input = await screen.findByLabelText('Structure name');

    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });
    expect(mocks.api.launchRun).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Save preset' }));
    const dialog = await screen.findByRole('dialog');
    fireEvent.keyDown(dialog, { key: 'Enter', ctrlKey: true });
    expect(mocks.api.launchRun).not.toHaveBeenCalled();

    fireEvent.keyDown(document, { key: 'Escape' });
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
    fireEvent.keyDown(document.body, { key: 'Enter', ctrlKey: true });
    await waitFor(() => expect(mocks.api.launchRun).toHaveBeenCalledWith('ws-1', draft));
  });

  it('does not redirect removed library routes', async () => {
    await renderApp('/library/settings');
    expect(await screen.findByRole('heading', { name: 'Page not found' })).toBeTruthy();
    expect(window.location.pathname).toBe('/library/settings');
  });
});
