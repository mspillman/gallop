// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ReviewStep } from './ReviewStep';
import { tuningDraftKey } from '../../tuning';
import type { Draft, RunSnapshot, TuningEstimateResponse, ValidationResult } from '../../types';

const mocks = vi.hoisted(() => ({
  api: { listRuns: vi.fn() },
  state: { value: {} as Record<string, any> },
}));

vi.mock('../../api', () => ({ api: mocks.api }));

vi.mock('../../state', () => ({ useApp: () => mocks.state.value }));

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
  settings: { structure: { ignore_H_atoms: true } },
  launch: { structure_name: '', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
};

const validation: ValidationResult = {
  ready: true,
  issues: [],
  structure: null,
  derived_name: '',
  slug: '',
  planned: {},
  changed_fields: [],
};

const activeRun = {
  id: 'run-active',
  workspace_id: 'ws-1',
  name: 'Active run',
  slug: 'active-run',
  status: 'running',
  phase: 'running',
  created_at: '2026-05-01T10:00:00Z',
  run_index: 1,
  total_runs: 1,
  iteration: 2,
  total_iterations: 10,
  elapsed_seconds: 10,
  metadata: {},
  warnings: [],
  markers: [],
  artifacts: [],
  events_revision: 0,
  cancel_requested: false,
  provenance: { input_files: [], request: {}, settings: {}, launch: {}, metadata: {}, warnings: [], h_torsion_override: false },
  series: [],
  settings_summary: {},
  input_hashes: {},
} as unknown as RunSnapshot;

describe('ReviewStep acknowledgements and queue notice', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.api.listRuns.mockResolvedValue([activeRun]);
    mocks.state.value = {
      draft,
      updateDraft: vi.fn(),
      validation,
      schema: { sections: [], defaults: {}, launch_defaults: draft.launch, field_order: [] },
      system: null,
      activeRun,
      workspaceId: 'ws-1',
      tuningEstimate: null,
      tuningEstimateLoading: false,
      tuningEstimateError: null,
      tuningEstimateIssues: [],
      estimateTuning: vi.fn(),
    };
  });

  afterEach(() => cleanup());

  it('acknowledges all current gpx files by hash and explains automatic queueing', async () => {
    const onLaunch = vi.fn();
    let updatedAcknowledgements: string[] = [];
    mocks.state.value.updateDraft = vi.fn((mutator: (next: Draft) => void) => {
      const next = structuredClone(draft);
      mutator(next);
      updatedAcknowledgements = next.acknowledgements;
    });
    render(
      <ReviewStep
        onEdit={() => undefined}
        onBack={() => undefined}
        onLaunch={onLaunch}
        onSavePreset={() => undefined}
        launching={false}
        launchError={null}
        launchIssues={[]}
      />,
    );

    expect(await screen.findByText(/queues this run behind the active run/)).toBeTruthy();
    expect(screen.queryByText(/run concurrently/)).toBeNull();

    const checkbox = screen.getByRole('checkbox', { name: /Files: first\.gpx, second\.gpx/ });
    expect((checkbox as HTMLInputElement).checked).toBe(false);
    fireEvent.click(checkbox);
    expect(updatedAcknowledgements).toEqual(['gsas_pickle:hash-one', 'gsas_pickle:hash-two']);

    fireEvent.click(screen.getByRole('button', { name: 'Launch run' }));
    expect(onLaunch).toHaveBeenCalledTimes(1);
    expect(onLaunch).toHaveBeenCalledWith();
    await waitFor(() => expect(mocks.api.listRuns).toHaveBeenCalled());
  });

  it('states that automatic tuning resolves during preparation when no current estimate exists', async () => {
    const autoDraft: Draft = {
      ...draft,
      settings: {
        pso: { n_swarms: 2, swarm_size: 100, particle_count_mode: 'auto_throughput' },
        backend: { triton_block_mode: 'auto', intensity_triton_blocks: 'auto' },
      },
    };
    mocks.state.value = {
      ...mocks.state.value,
      draft: autoDraft,
      validation: { ...validation, structure: null },
      workspaceId: 'ws-1',
      tuningEstimate: null,
      estimateTuning: vi.fn(),
    };
    render(
      <ReviewStep
        onEdit={() => undefined}
        onBack={() => undefined}
        onLaunch={() => undefined}
        onSavePreset={() => undefined}
        launching={false}
        launchError={null}
        launchIssues={[]}
      />,
    );

    expect(await screen.findByText('Tuning & auto-resolution')).toBeTruthy();
    expect(screen.getByText(/Automatic modes resolve before timed iterations during run preparation/)).toBeTruthy();
    expect(screen.getByText(/No estimate has been computed for the current draft/)).toBeTruthy();
    expect(screen.getAllByText(/Auto \(throughput probe\)/).length).toBeGreaterThan(0);
  });

  it('shows resolved values and source when a current preflight estimate is available', async () => {
    const autoDraft: Draft = {
      ...draft,
      settings: {
        pso: { n_swarms: 2, swarm_size: 100, particle_count_mode: 'auto_throughput' },
        backend: { triton_block_mode: 'auto', intensity_triton_blocks: 'auto' },
      },
    };
    const response: TuningEstimateResponse = {
      resolution: {
        requested_modes: {
          particle_count_mode: 'auto_throughput',
          triton_block_mode: 'auto',
          intensity_triton_blocks: 'auto',
        },
        cache_dir_present: true,
        cache_dir: '/tmp/ws-1/tuning_cache',
        tuning_performed: true,
        particle: {
          requested_mode: 'auto_throughput',
          requested_n_swarms: 2,
          requested_swarm_size: 100,
          requested_particles: 200,
          selected_n_swarms: 4,
          selected_swarm_size: 100,
          selected_particles: 400,
          source: 'cache',
          cache_key: 'learned-key',
          cache_age_seconds: 60,
          fallback_reason: null,
          predicted_iteration_seconds: 2.5,
          predicted_throughput: 160,
          peak_memory_bytes: 1000,
          selected_measurement: null,
          measurements: { count: 0, succeeded: 0, failed: 0, candidates: [] },
        },
        triton: {
          requested_modes: { triton_block_mode: 'auto', intensity_triton_blocks: 'auto' },
          triton_block_s: 64,
          intensity_blocks: [128, 16, 128, 8],
          fast_trig: true,
          families: {
            geometry: {
              kernel: 'geometry',
              block_sizes: { triton_block_s: 64 },
              source: 'cache',
              requested_mode: 'auto',
              cache_key: 'triton-key',
              cache_age_seconds: 30,
              fallback_reason: null,
              selected_candidate: 64,
              selected_step_seconds: 0.2,
              predicted_step_seconds: 0.2,
              predicted_iteration_seconds: 1.0,
              predicted_throughput: 500,
              measurements: { count: 0, succeeded: 0, failed: 0, candidates: [] },
            },
          },
        },
        warnings: [],
      },
      warnings: [],
      settings_summary: {},
    };
    mocks.state.value = {
      ...mocks.state.value,
      draft: autoDraft,
      workspaceId: 'ws-1',
      tuningEstimate: { workspaceId: 'ws-1', draftKey: tuningDraftKey(autoDraft), response },
    };
    render(
      <ReviewStep
        onEdit={() => undefined}
        onBack={() => undefined}
        onLaunch={() => undefined}
        onSavePreset={() => undefined}
        launching={false}
        launchError={null}
        launchIssues={[]}
      />,
    );

    expect(await screen.findByText('400 total · 100 per swarm × 4 swarms')).toBeTruthy();
    expect(screen.getAllByText('Cache').length).toBeGreaterThan(0);
    expect(screen.getByText(/triton_block_s=64/)).toBeTruthy();
    expect(screen.getByText(/Manual particle and Triton values always win/)).toBeTruthy();
  });
});
