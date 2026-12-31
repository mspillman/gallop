// @vitest-environment node
import { describe, expect, it } from 'vitest';
import type { Draft, RunSnapshot, TuningResolution } from './types';
import {
  TUNING_LABELS,
  applyTuningResolvedEvent,
  applyTuningToSettingsSummary,
  effectiveKernelSummary,
  effectiveParticleSummary,
  effectiveParticleSummaryFromSnapshot,
  estimatedLocalOptimisationTotalSeconds,
  formatKernelConfig,
  formatKernelConfigMismatch,
  formatParticleResolution,
  formatSampleDispersion,
  formatStopReason,
  formatThroughput,
  isCurrentTuningEstimate,
  parseTuningResolution,
  probeBudgetDescription,
  readSnapshotTuning,
  selectTuningEstimate,
  snapshotTuningPerformed,
  tuningMasterState,
  tuningMasterUpdates,
  tuningPerformanceKey,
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
    source: 'cache',
    n_swarms: 4,
    swarm_size: 50,
    total_particles: 200,
    cache_key: 'abc123',
    cache_age_seconds: 120,
    fallback_reason: null,
    predicted_iteration_seconds: 1.5,
    predicted_iteration_scope: 'local_optimisation_phase',
    predicted_throughput: 133,
    peak_memory_bytes: 2048,
    stop_reason: 'plateau',
    probe_elapsed_seconds: 4.2,
    probe_triton: { triton_block_s: 64, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
    run_triton: { triton_block_s: 64, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
    triton_config_matches_run: true,
    selected_measurement: {
      candidate: 200,
      throughput: 133,
      step_time_seconds: 0.06,
      predicted_iteration_seconds: 1.5,
      peak_memory_bytes: 2048,
      sample_count: 15,
      step_time_mad_seconds: 0.002,
      step_time_range_seconds: 0.01,
      succeeded: true,
      failure_reason: null,
    },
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
  probe_budgets: {
    particle_probe_seconds: 30,
    cuda_kernel_candidate_timeout_seconds: 20,
    cuda_kernel_family_probe_time_budget_seconds: 120,
    cuda_kernel_probe_warmup: 2,
    cuda_kernel_probe_repeats: 5,
  },
  warnings: ['CUDA kernel block auto-tuning fell back to tested defaults'],
};

function makeDraft(overrides?: (draft: Draft) => void): Draft {
  const draft: Draft = {
    source: 'upload',
    example_id: null,
    program: 'DASH',
    files: [
      {
        file_id: 'f1',
        original_name: 'data.sdi',
        role: 'primary',
        size: 10,
        sha256: 'hash-a',
        kind: 'dash_sdi',
        source: 'upload',
      },
    ],
    settings: {
      run: { n_GALLOP_runs: 2, n_GALLOP_iters: 100, seed: -1, device: 'auto', particle_division: null },
      structure: { ignore_H_atoms: true, temperature: 0 },
      calculation: { reflection_percentage: 100, percentage_cutoff: 20, include_dw_factors: true, include_PO: false, PO_axis: [0, 0, 1] },
      optimiser: {
        optim: 'Adam',
        n_LO_iters: 25,
        find_lr: true,
        find_lr_auto_mult: true,
        mult: 0.75,
        lr: 0.05,
        learning_rate_schedule: '1cycle',
        n_cooldown: 100,
        loss: 'sum',
        torsion_shadowing: false,
        Z_prime: 1,
        shadow_iters: 10,
        restraint_weight_type: 'chisqd',
        restraints: [],
      },
      pso: {
        n_swarms: 10,
        swarm_size: 1000,
        particle_count_mode: 'auto_throughput',
        auto_max_particles: 0,
        auto_memory_fraction: 0.8,
        auto_probe_seconds: 30,
      },
      backend: {
        backend: 'auto',
        geometry_backend: null,
        intensities_backend: null,
        triton_block_s: 128,
        triton_block_mode: 'auto',
        intensity_triton_blocks: 'auto',
        allow_compile: true,
        compile_mode: 'default',
      },
    },
    launch: { structure_name: 'My structure', profile: false, step: 1, save_trajectories: false, memory_opt: false },
    h_torsion_choice: null,
    acknowledgements: [],
    preset_id: null,
  };
  overrides?.(draft);
  return draft;
}

describe('tuning formatting helpers', () => {
  it('formats effective particle population only, with no requested-to-selected arrows', () => {
    expect(formatParticleResolution(resolution.particle)).toBe('200 particles (4 swarms × 50 per swarm)');
    expect(
      formatParticleResolution({ total_particles: 12000, swarm_size: 1000, n_swarms: 12 }),
    ).toBe('12,000 particles (12 swarms × 1,000 per swarm)');
    expect(formatParticleResolution({ total_particles: 50, swarm_size: 50, n_swarms: 1 })).toBe(
      '50 particles (1 swarm × 50 per swarm)',
    );
  });

  it('labels throughput and timing metrics as local-optimiser-step quantities', () => {
    expect(formatThroughput(800)).toBe('800 particles/s per local step');
    expect(TUNING_LABELS.throughput).toBe('Throughput (per local step)');
    expect(TUNING_LABELS.estimatedLoIteration).toContain('local-optimisation');
    expect(estimatedLocalOptimisationTotalSeconds(1.5, 200)).toBeCloseTo(300);
    expect(estimatedLocalOptimisationTotalSeconds(null, 200)).toBeNull();
  });

  it('formats stop reasons, sample dispersion, kernel configs and probe/run mismatch', () => {
    expect(formatStopReason('completed')).toBe('Completed candidate sweep');
    expect(formatStopReason('time_budget')).toBe('Stopped at probe time budget');
    expect(formatSampleDispersion(resolution.particle.selected_measurement)).toBe(
      '15 samples · MAD 2 ms · range 10 ms',
    );
    expect(formatKernelConfig(resolution.particle.probe_triton)).toBe(
      'block 64 · intensity 128, 16, 128, 8 · fast trig on',
    );
    expect(formatKernelConfigMismatch(resolution.particle)).toBeNull();
    const mismatch = {
      ...resolution.particle,
      triton_config_matches_run: false,
      run_triton: { triton_block_s: 128, intensity_blocks: [128, 16, 128, 8], fast_trig: true },
    };
    expect(formatKernelConfigMismatch(mismatch)).toContain('different');
  });

  it('builds shared effective particle summaries for manual, auto-pending and resolved states', () => {
    const manualSettings = makeDraft((d) => {
      d.settings.pso.n_swarms = 3;
      d.settings.pso.swarm_size = 100;
      d.settings.pso.particle_count_mode = 'manual';
    }).settings;
    const manual = effectiveParticleSummary(manualSettings, null);
    expect(manual.auto).toBe(false);
    expect(manual.text).toBe('300 particles (3 swarms × 100 per swarm)');
    expect(manual.totalParticles).toBe(300);

    const autoSettings = makeDraft().settings;
    const pending = effectiveParticleSummary(autoSettings, null);
    expect(pending.auto).toBe(true);
    expect(pending.resolved).toBe(false);
    expect(pending.totalParticles).toBeNull();
    expect(pending.text).toBe('Auto — pending (1,000 per swarm)');

    const resolved = effectiveParticleSummary(autoSettings, resolution);
    expect(resolved.resolved).toBe(true);
    expect(resolved.stale).toBe(false);
    expect(resolved.text).toBe('200 particles (4 swarms × 50 per swarm)');
    expect(resolved.sourceLabel).toBe('Cache');

    const staleAuto = effectiveParticleSummary(autoSettings, resolution, { stale: true });
    expect(staleAuto.resolved).toBe(false);
    expect(staleAuto.stale).toBe(true);
    expect(staleAuto.totalParticles).toBeNull();
    expect(staleAuto.text).toBe('Auto — pending (1,000 per swarm)');

    const staleManualSettings = makeDraft((d) => {
      d.settings.pso.n_swarms = 3;
      d.settings.pso.swarm_size = 100;
      d.settings.pso.particle_count_mode = 'manual';
    }).settings;
    const staleManual = effectiveParticleSummary(staleManualSettings, resolution, { stale: true });
    expect(staleManual.resolved).toBe(false);
    expect(staleManual.stale).toBe(true);
    expect(staleManual.text).toBe('300 particles (3 swarms × 100 per swarm)');
  });

  it('builds shared effective CUDA kernel summaries and master switch states', () => {
    const autoSettings = makeDraft().settings;
    expect(tuningMasterState(autoSettings)).toBe('auto');
    expect(effectiveKernelSummary(autoSettings, null).text).toBe(
      'Auto (measured for this structure and device) · intensity blocks Auto (measured)',
    );
    const resolvedKernel = effectiveKernelSummary(autoSettings, resolution);
    expect(resolvedKernel.text).toBe('sample block 64 · intensity blocks 128, 16, 128, 8');
    expect(resolvedKernel.resolved).toBe(true);
    expect(resolvedKernel.stale).toBe(false);
    const staleKernel = effectiveKernelSummary(autoSettings, resolution, { stale: true });
    expect(staleKernel.resolved).toBe(false);
    expect(staleKernel.stale).toBe(true);
    expect(staleKernel.text).toBe(
      'Auto (measured for this structure and device) · intensity blocks Auto (measured)',
    );
    const off = makeDraft((d) => {
      for (const change of tuningMasterUpdates(false)) {
        const [section, key] = change.path.split('.');
        d.settings[section][key] = change.value;
      }
    }).settings;
    expect(tuningMasterState(off)).toBe('manual');
    expect(effectiveKernelSummary(off, null).text).toBe(
      'Manual block 128 · intensity blocks Tested fixed defaults',
    );
    const mixed = makeDraft((d) => {
      d.settings.pso.particle_count_mode = 'auto_throughput';
      d.settings.backend.triton_block_mode = 'manual';
      d.settings.backend.intensity_triton_blocks = 'default';
    }).settings;
    expect(tuningMasterState(mixed)).toBe('custom');
  });
});

describe('estimate staleness and parsing', () => {
  it('keys staleness on performance-relevant settings and ignores harmless fields', () => {
    const base = makeDraft();
    const baseKey = tuningPerformanceKey(base);
    expect(tuningDraftKey(base)).toBe(baseKey);

    const harmless = makeDraft((d) => {
      d.launch.structure_name = 'Renamed structure';
      d.settings.run.seed = 123;
      d.settings.run.n_GALLOP_runs = 9;
      d.settings.run.n_GALLOP_iters = 5;
      d.settings.structure.temperature = 300;
      d.launch.save_trajectories = true;
      d.launch.memory_opt = true;
    });
    expect(tuningPerformanceKey(harmless)).toBe(baseKey);

    const changes: ((d: Draft) => void)[] = [
      (d) => {
        d.settings.pso.swarm_size = 500;
      },
      (d) => {
        d.settings.pso.particle_count_mode = 'manual';
      },
      (d) => {
        d.settings.backend.triton_block_mode = 'manual';
      },
      (d) => {
        d.settings.backend.intensity_triton_blocks = 'default';
      },
      (d) => {
        d.settings.backend.triton_block_s = 64;
      },
      (d) => {
        d.settings.run.device = 'cuda:0';
      },
      (d) => {
        d.settings.calculation.reflection_percentage = 50;
      },
      (d) => {
        d.settings.optimiser.loss = 'sse';
      },
      (d) => {
        d.settings.optimiser.n_LO_iters = 40;
      },
      (d) => {
        d.settings.optimiser.restraints = [{ type: 'distance' }];
      },
      (d) => {
        d.launch.profile = true;
      },
      (d) => {
        d.files[0].sha256 = 'hash-b';
      },
    ];
    for (const change of changes) {
      expect(tuningPerformanceKey(makeDraft(change))).not.toBe(baseKey);
    }
  });

  it('matches stored estimates by workspace and performance key and keeps stale results selectable', () => {
    const draft = makeDraft();
    const record = { workspaceId: 'ws-1', draftKey: tuningPerformanceKey(draft), response: { resolution } as any };
    expect(isCurrentTuningEstimate(record, 'ws-1', draft)).toBe(true);
    expect(isCurrentTuningEstimate(record, 'ws-2', draft)).toBe(false);
    const harmless = makeDraft((d) => {
      d.launch.structure_name = 'Other name';
      d.settings.run.seed = 9;
    });
    expect(isCurrentTuningEstimate(record, 'ws-1', harmless)).toBe(true);
    const staleDraft = makeDraft((d) => {
      d.settings.pso.swarm_size = 500;
    });
    expect(isCurrentTuningEstimate(record, 'ws-1', staleDraft)).toBe(false);
    const selected = selectTuningEstimate(record, 'ws-1', staleDraft);
    expect(selected.stale).toBe(true);
    expect(selected.current).toBe(false);
    expect(selected.response?.resolution.particle.total_particles).toBe(200);
    const selectedHarmless = selectTuningEstimate(record, 'ws-1', harmless);
    expect(selectedHarmless.stale).toBe(false);
    expect(selectedHarmless.current).toBe(true);
  });

  it('parses the effective resolution contract and tolerates legacy stored payloads', () => {
    const parsed = parseTuningResolution(resolution);
    expect(parsed?.particle.total_particles).toBe(200);
    expect(parsed?.particle.stop_reason).toBe('plateau');
    expect(parsed?.particle.triton_config_matches_run).toBe(true);
    expect(parsed?.particle.selected_measurement?.sample_count).toBe(15);

    const legacy = {
      requested_modes: {
        particle_count_mode: 'auto_throughput',
        triton_block_mode: 'auto',
        intensity_triton_blocks: 'auto',
      },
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
        cache_key: 'abc',
        cache_age_seconds: 10,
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
        families: {},
      },
      warnings: [],
    };
    const legacyParsed = parseTuningResolution(legacy);
    expect(legacyParsed?.particle.n_swarms).toBe(4);
    expect(legacyParsed?.particle.swarm_size).toBe(50);
    expect(legacyParsed?.particle.total_particles).toBe(200);
    expect(parseTuningResolution({ particle: {}, triton: {}, requested_modes: {} })).toBeNull();
  });

  it('applies effective values to the settings summary without particle duplicates', () => {
    const summary = applyTuningToSettingsSummary(
      {
        triton_block_s: 128,
        swarms: 1,
        total_particles: 50,
        swarm_size: 50,
        requested_swarms: 1,
        resolved_swarms: 1,
        requested_total_particles: 50,
        resolved_total_particles: 50,
      },
      resolution,
    );
    expect(summary.swarms).toBe(4);
    expect(summary.swarm_size).toBe(50);
    expect(summary.total_particles).toBe(200);
    expect(summary.particle_source).toBe('cache');
    expect(summary.requested_swarms).toBeUndefined();
    expect(summary.resolved_swarms).toBeUndefined();
    expect(summary.requested_total_particles).toBeUndefined();
    expect(summary.resolved_total_particles).toBeUndefined();
    expect(summary.requested_triton_block_s).toBe(128);
    expect(summary.triton_block_s).toBe(64);
    expect(summary.resolved_triton_block_s).toBe(64);
    expect(summary.intensity_blocks).toEqual([128, 16, 128, 8]);
    expect(summary.tuning_performed).toBe(true);
    expect(tuningHasFallback(resolution)).toBe(true);
  });

  it('reads snapshot metadata, applies tuning.resolved events and detects tuning work', () => {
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
      settings_summary: {
        particle_count_mode: 'manual',
        triton_block_mode: 'manual',
        intensity_triton_blocks: 'default',
        total_particles: 50,
        triton_block_s: 128,
      },
      input_hashes: {},
    } as RunSnapshot;
    expect(readSnapshotTuning(snapshot)).toBeNull();
    expect(snapshotTuningPerformed(snapshot, null)).toBe(false);
    const next = applyTuningResolvedEvent(snapshot, {
      type: 'tuning.resolved',
      data: { tuning: resolution, warnings: resolution.warnings },
    });
    expect(readSnapshotTuning(next)?.particle.total_particles).toBe(200);
    expect(next.metadata.tuning).toBeTruthy();
    expect(next.settings_summary.total_particles).toBe(200);
    expect(next.settings_summary.requested_total_particles).toBeUndefined();
    expect(next.warnings).toEqual(resolution.warnings);
    expect(snapshotTuningPerformed(next, readSnapshotTuning(next))).toBe(true);
    expect(effectiveParticleSummaryFromSnapshot(next, readSnapshotTuning(next)).text).toBe(
      '200 particles (4 swarms × 50 per swarm)',
    );

    const manualSnapshot = {
      ...snapshot,
      settings_summary: {
        particle_count_mode: 'manual',
        triton_block_mode: 'manual',
        intensity_triton_blocks: 'default',
        swarms: 1,
        swarm_size: 50,
        total_particles: 50,
        particle_source: 'manual',
      },
    } as RunSnapshot;
    expect(snapshotTuningPerformed(manualSnapshot, null)).toBe(false);
    expect(effectiveParticleSummaryFromSnapshot(manualSnapshot, null).text).toBe(
      '50 particles (1 swarm × 50 per swarm)',
    );

    const preResolutionAuto = {
      ...snapshot,
      metadata: {},
      settings_summary: {
        particle_count_mode: 'auto_throughput',
        triton_block_mode: 'auto',
        intensity_triton_blocks: 'auto',
        swarms: 10,
        swarm_size: 1000,
        total_particles: 10000,
      },
    } as RunSnapshot;
    expect(effectiveParticleSummaryFromSnapshot(preResolutionAuto, null)).toMatchObject({
      auto: true,
      resolved: false,
      totalParticles: null,
      text: 'Auto — resolving…',
    });

    for (const status of ['failed', 'cancelled', 'interrupted'] as const) {
      const terminalAuto = { ...preResolutionAuto, status } as RunSnapshot;
      expect(effectiveParticleSummaryFromSnapshot(terminalAuto, null)).toMatchObject({
        auto: true,
        resolved: false,
        totalParticles: null,
        text: 'Auto — not resolved (run ended before tuning completed)',
      });
    }
  });

  it('describes particle and CUDA kernel probe budgets separately using the backend response shape', () => {
    const settings = makeDraft().settings;
    const text = probeBudgetDescription(settings, null);
    expect(text).toContain('auto_probe_seconds');
    expect(text).toContain('30s');
    expect(text).toContain('best-effort');
    expect(text).toContain('checked between probe steps and candidates');
    expect(text).toContain('CUDA kernel block tuning');
    expect(text).not.toMatch(/takes up to/i);

    const backendResponse = {
      resolution: {
        ...resolution,
        probe_budgets: {
          particle_probe_seconds: 45,
          cuda_kernel_candidate_timeout_seconds: 20,
          cuda_kernel_family_probe_time_budget_seconds: 120,
          cuda_kernel_probe_warmup: 2,
          cuda_kernel_probe_repeats: 5,
        },
      },
      warnings: [],
      settings_summary: {},
    };
    const withBudgets = probeBudgetDescription(settings, backendResponse);
    expect(withBudgets).toContain('currently 45s');
    expect(withBudgets).toContain('2m 00s per kernel family');
    expect(parseTuningResolution(backendResponse.resolution)?.probe_budgets).toEqual(
      backendResponse.resolution.probe_budgets,
    );
  });
});
