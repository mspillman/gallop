// @vitest-environment node
import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError } from './api';
import type { Draft, TuningEstimateResponse } from './types';

const draft: Draft = {
  source: 'upload',
  example_id: null,
  program: 'DASH',
  files: [],
  settings: { pso: { particle_count_mode: 'auto_throughput' } },
  launch: { structure_name: 'Test', profile: false, step: 1, save_trajectories: false, memory_opt: false },
  h_torsion_choice: null,
  acknowledgements: [],
  preset_id: null,
};

const response: TuningEstimateResponse = {
  resolution: {
    requested_modes: {
      particle_count_mode: 'auto_throughput',
      triton_block_mode: 'manual',
      intensity_triton_blocks: 'default',
    },
    cache_dir_present: true,
    cache_dir: '/tmp/ws/tuning_cache',
    tuning_performed: true,
    particle: {
      requested_mode: 'auto_throughput',
      source: 'probe',
      n_swarms: 4,
      swarm_size: 50,
      total_particles: 200,
      cache_key: null,
      cache_age_seconds: null,
      fallback_reason: null,
      predicted_iteration_seconds: 1.2,
      predicted_iteration_scope: 'local_optimisation_phase',
      predicted_throughput: 166.7,
      peak_memory_bytes: 1024,
      stop_reason: 'completed',
      probe_elapsed_seconds: 1.1,
      probe_triton: null,
      run_triton: { triton_block_s: 128, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
      triton_config_matches_run: null,
      selected_measurement: null,
      measurements: { count: 0, succeeded: 0, failed: 0, candidates: [] },
    },
    triton: {
      requested_modes: { triton_block_mode: 'manual', intensity_triton_blocks: 'default' },
      triton_block_s: 128,
      intensity_blocks: [128, 16, 128, 8],
      fast_trig: true,
      families: {},
    },
    warnings: [],
  },
  warnings: [],
  settings_summary: { total_particles: 200 },
};

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('api.estimateTuning', () => {
  it('posts draft and force_refresh to the workspace estimate endpoint', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(response), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
    vi.stubGlobal('fetch', fetchMock);

    const result = await api.estimateTuning('ws 1', draft, true);

    expect(result.resolution.particle.total_particles).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [path, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(path).toBe('/api/v1/workspaces/ws%201/tuning/estimate');
    expect(init.method).toBe('POST');
    expect(JSON.parse(String(init.body))).toEqual({ draft, force_refresh: true });
  });

  it('maps structured 422 tuning errors with issues', async () => {
    const payload = {
      message: 'Draft has blocking issues. Resolve them before estimating tuning.',
      issues: [
        {
          path: 'pso.particle_count_mode',
          severity: 'error',
          code: 'particle_tuning_unsupported',
          message: 'Automatic particle-count tuning requires a single CUDA device.',
          action: 'Use Manual particle count mode.',
        },
      ],
    };
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(payload), {
          status: 422,
          headers: { 'Content-Type': 'application/json' },
        }),
      ),
    );

    let caught: unknown;
    try {
      await api.estimateTuning('default', draft, false);
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(ApiError);
    expect(caught).toMatchObject({
      name: 'ApiError',
      status: 422,
      message: payload.message,
      issues: payload.issues,
    });
    expect((caught as ApiError).issues[0].code).toBe('particle_tuning_unsupported');
  });
});
