// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { AppStateProvider, useApp } from '../../state';
import { StructureStep } from './StructureStep';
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
      duplicateZmatrix: vi.fn(),
      breakRing: vi.fn(),
      restoreZmatrix: vi.fn(),
    },
    MockApiError,
  };
});

vi.mock('../../api', () => ({ api: mocks.api, ApiError: mocks.MockApiError }));

const schema = {
  sections: [],
  defaults: { structure: { temperature: 0, ignore_H_atoms: true } },
  launch_defaults: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  field_order: [],
} as unknown as SettingsSchema;

const draft: Draft = {
  source: 'upload',
  example_id: null,
  program: 'DASH',
  files: [
    {
      file_id: 'zm-1',
      original_name: 'fragment.zmatrix',
      role: 'zmatrix',
      size: 100,
      sha256: 'zmhash',
      kind: 'zmatrix',
      source: 'upload',
    },
  ],
  settings: { structure: { temperature: 0, ignore_H_atoms: true } },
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
  structure: {
    name: 'Structure',
    slug: 'structure',
    program: 'DASH',
    source: 'dash',
    fragments: [
      { filename: 'fragment.zmatrix', file_id: 'zm-1', atoms: 10, dof: 5, h_atom_torsion_defs: false },
    ],
    total_dof: 5,
    total_external_dof: 5,
    total_internal_dof: 0,
    atom_labels: [],
    profile_available: true,
    effective_ignore_h_atoms: true,
    h_torsion_conflict: false,
  },
  derived_name: 'Structure',
  slug: 'structure',
  planned: { restraints: { total: 0, weight_type: 'chisqd' } },
  changed_fields: [],
};

let app: ReturnType<typeof useApp> | null = null;
function Harness() {
  app = useApp();
  return <StructureStep onNext={() => undefined} />;
}

async function renderStep() {
  const envelope: DraftEnvelope = { draft, version: 1, updated_at: '2026-05-01T00:00:00Z' };
  mocks.api.getSystem.mockResolvedValue(system);
  mocks.api.getSettingsSchema.mockResolvedValue(schema);
  mocks.api.getExamples.mockResolvedValue([]);
  mocks.api.listPresets.mockResolvedValue([]);
  mocks.api.listWorkspaces.mockResolvedValue([workspace]);
  mocks.api.getWorkspace.mockResolvedValue(workspace);
  mocks.api.getDraft.mockResolvedValue(envelope);
  mocks.api.putDraft.mockImplementation(async (_ws: string, submitted: Draft, version: number) => ({
    draft: submitted,
    version: version + 1,
    updated_at: '2026-05-01T00:00:00Z',
  }));
  mocks.api.validate.mockResolvedValue(validation);
  mocks.api.listRuns.mockResolvedValue([]);
  render(
    <AppStateProvider>
      <Harness />
    </AppStateProvider>,
  );
  await screen.findByRole('button', { name: 'Duplicate' });
}

describe('StructureStep duplicate Z-matrix', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.values(mocks.api).forEach((mock) => mock.mockReset());
  });

  afterEach(() => cleanup());

  it('flushes pending draft saves before duplicating the Z-matrix', async () => {
    await renderStep();
    act(() => {
      app!.updateDraft((next) => {
        next.launch.structure_name = 'Unsaved structure name';
      });
    });
    mocks.api.duplicateZmatrix.mockResolvedValue({
      draft: { ...draft, launch: { ...draft.launch, structure_name: 'Unsaved structure name' } },
      version: 3,
      updated_at: '2026-05-01T00:00:01Z',
    });

    fireEvent.click(screen.getByRole('button', { name: 'Duplicate' }));

    await waitFor(() => expect(mocks.api.duplicateZmatrix).toHaveBeenCalledWith('ws-1', 'zm-1'));
    expect(mocks.api.putDraft).toHaveBeenCalledWith(
      'ws-1',
      expect.objectContaining({ launch: expect.objectContaining({ structure_name: 'Unsaved structure name' }) }),
      1,
    );
    expect(mocks.api.putDraft.mock.invocationCallOrder[0]).toBeLessThan(
      mocks.api.duplicateZmatrix.mock.invocationCallOrder[0],
    );
  });
});
