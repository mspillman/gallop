// @vitest-environment node
import { describe, expect, it } from 'vitest';
import type { RunSnapshot, TuningResolution } from './types';
import {
  applyTuningResolvedEvent,
  applyTuningToSettingsSummary,
  formatParticleResolution,
  isCurrentTuningEstimate,
  parseTuningResolution,
  readSnapshotTuning,
  tuningDraftKey,
  tuningHasFallback,
} from './tuning';

const resolution: TuningResolution = {
  requested_modes: {
    particle_count_mode: 'auto_throughput',
    triton_block_mode: 'auto',
    intensity_triton_blocks: 'auto',
  },
  cache_dir_present: true,
  cache_dir: '/tmp/ws/tuning_cache',
  tuning_performed: true,
  particle: {
    requested_mode: 'auto_throughput',
    requested_n_swarms: 1,
    requested_swarm_size: 50,
    requested_particles: 50,
    selected_n_swarms: 4,
    selected_swarm_size: 50,
    selected_particles: 200,
    source: 'cache',
    cache_key: 'abc123',
    cache_age_seconds: 120,
    fallback_reason: null,
    predicted_iteration_seconds: 1.5,
    predicted_throughput: 133,
    peak_memory_bytes: 2048,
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
        source: 'fallback',
        requested_mode: 'auto',
        cache_key: null,
        cache_age_seconds: null,
        fallback_reason: 'CPU fallback',
        selected_candidate: null,
        selected_step_seconds: null,
        predicted_step_seconds: null,
        predicted_iteration_seconds: null,
        predicted_throughput: null,
        measurements: { count: 0, succeeded: 0, failed: 0, candidates: [] },
      },
    },
  },
  warnings: ['Triton block auto-tuning fell back to tested defaults'],
};

describe('tuning helpers', () => {
  it('formats requested versus selected particle resolution with fixed per-swarm size', () => {
    expect(formatParticleResolution(resolution.particle)).toBe(
      '50 total · 50 per swarm × 1 swarm → 200 total · 50 per swarm × 4 swarms',
    );
    expect(
      formatParticleResolution({
        requested_n_swarms: 10,
        requested_swarm_size: 1000,
        requested_particles: 10000,
        selected_n_swarms: 20,
        selected_swarm_size: 1000,
        selected_particles: 20000,
      }),
    ).toBe(
      '10,000 total · 1,000 per swarm × 10 swarms → 20,000 total · 1,000 per swarm × 20 swarms',
    );
    expect(
      formatParticleResolution({
        requested_n_swarms: 4,
        requested_swarm_size: 50,
        requested_particles: 200,
        selected_n_swarms: 4,
        selected_swarm_size: 50,
        selected_particles: 200,
      }),
    ).toBe('200 total · 50 per swarm × 4 swarms');
  });

  it('matches stored estimates to workspace and draft keys', () => {
    const draft = { settings: { pso: { particle_count_mode: 'manual' } } } as any;
    const record = { workspaceId: 'ws-1', draftKey: tuningDraftKey(draft), response: { resolution } as any };
    expect(isCurrentTuningEstimate(record, 'ws-1', draft)).toBe(true);
    expect(isCurrentTuningEstimate(record, 'ws-2', draft)).toBe(false);
    expect(isCurrentTuningEstimate(record, 'ws-1', { ...draft, settings: {} })).toBe(false);
  });

  it('applies resolved values to the settings summary and detects fallbacks', () => {
    const summary = applyTuningToSettingsSummary(
      { triton_block_s: 128, swarms: 1, total_particles: 50, swarm_size: 50 },
      resolution,
    );
    expect(summary.swarms).toBe(4);
    expect(summary.resolved_swarms).toBe(4);
    expect(summary.requested_swarms).toBe(1);
    expect(summary.swarm_size).toBe(50);
    expect(summary.resolved_swarm_size).toBe(50);
    expect(summary.total_particles).toBe(200);
    expect(summary.requested_total_particles).toBe(50);
    expect(summary.particle_source).toBe('cache');
    expect(summary.requested_triton_block_s).toBe(128);
    expect(summary.triton_block_s).toBe(64);
    expect(summary.resolved_triton_block_s).toBe(64);
    expect(tuningHasFallback(resolution)).toBe(true);
  });

  it('reads snapshot metadata and applies tuning.resolved event payloads', () => {
    const snapshot = {
      id: 'run-1',
      workspace_id: 'ws-1',
      name: 'Run',
      slug: 'run',
      status: 'preparing',
      phase: 'tuning',
      created_at: '2026-05-01T00:00:00Z',
      run_index: 0,
      total_runs: 1,
      iteration: 0,
      total_iterations: 1,
      elapsed_seconds: 0,
      metadata: {},
      warnings: [],
      markers: [],
      artifacts: [],
      events_revision: 0,
      cancel_requested: false,
      provenance: {
        input_files: [],
        request: {},
        settings: {},
        launch: {},
        metadata: {},
        warnings: [],
        h_torsion_override: false,
      },
      series: [],
      settings_summary: { total_particles: 50, triton_block_s: 128 },
      input_hashes: {},
    } as RunSnapshot;
    expect(readSnapshotTuning(snapshot)).toBeNull();
    const next = applyTuningResolvedEvent(snapshot, {
      type: 'tuning.resolved',
      data: { tuning: resolution, warnings: resolution.warnings },
    });
    expect(readSnapshotTuning(next)?.particle.selected_particles).toBe(200);
    expect(next.metadata.tuning).toBeTruthy();
    expect(next.settings_summary.total_particles).toBe(200);
    expect(next.warnings).toEqual(resolution.warnings);
    expect(parseTuningResolution(next.metadata.tuning)).not.toBeNull();
  });
});
