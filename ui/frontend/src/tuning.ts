/**
 * Shared tuning helpers for preflight estimates, run snapshots and monitor provenance.
 *
 * The browser UI never measures hardware itself: these helpers only format and
 * reconcile the strict-JSON resolution payloads returned by the backend estimate
 * endpoint and recorded in run metadata.
 */
import type {
  Draft,
  Issue,
  RunSnapshot,
  TuningEstimateResponse,
  TuningKernelConfig,
  TuningMeasurement,
  TuningParticleSummary,
  TuningProbeBudgets,
  TuningResolution,
  TuningSource,
} from './types';
import { formatBytes, formatCompact, formatDuration, formatNumber, isTerminalStatus } from './utils';

/** Store the workspace/draft identity alongside a preflight estimate response. */
export interface StoredTuningEstimate {
  workspaceId: string;
  draftKey: string;
  response: TuningEstimateResponse;
}

/** Issue codes emitted by validation for tuning-mode fallbacks. */
export const TUNING_ISSUE_CODES = ['particle_tuning_unsupported', 'triton_auto_fallback'];

/** User-facing metric labels shared by the Performance check panel and monitor. */
export const TUNING_LABELS = {
  masterSwitch: 'Performance tuning: Auto (recommended)',
  throughput: 'Throughput (per local step)',
  estimatedLoIteration: 'Estimated local-optimisation time per iteration',
  totalLoTime: 'Total estimated local-optimisation time',
  peakMemory: 'Peak memory',
  stopReason: 'Stopping reason',
  sampleDispersion: 'Samples / dispersion',
  cache: 'Cache',
  source: 'Source',
} as const;

const SOURCE_LABELS: Record<string, string> = {
  default: 'Default',
  manual: 'Manual',
  cache: 'Cache',
  probe: 'Fresh probe',
  fallback: 'Fallback',
};

/** Return a human-readable label for a tuning provenance source. */
export function tuningSourceLabel(source: string | null | undefined): string {
  if (!source) return 'Unknown';
  return SOURCE_LABELS[source] ?? source;
}

/** Map a tuning source to a badge tone, making fallbacks persistently warning-coloured. */
export function tuningSourceTone(source: string | null | undefined): 'neutral' | 'primary' | 'success' | 'warning' | 'danger' {
  switch (source) {
    case 'probe':
      return 'success';
    case 'cache':
      return 'primary';
    case 'manual':
      return 'neutral';
    case 'fallback':
      return 'warning';
    default:
      return 'neutral';
  }
}

/** Return the friendly particle-count mode label used in summaries. */
export function particleModeLabel(mode: string | null | undefined): string {
  if (mode === 'auto_throughput') return 'Auto';
  if (mode === 'manual') return 'Manual';
  return mode || '—';
}

/** Return the friendly CUDA kernel sample-block mode label used in summaries. */
export function tritonBlockModeLabel(mode: string | null | undefined): string {
  if (mode === 'auto') return 'Auto';
  if (mode === 'manual') return 'Manual';
  return mode || '—';
}

/** Return the friendly intensity CUDA kernel block mode label used in summaries. */
export function intensityBlocksModeLabel(mode: string | null | undefined): string {
  if (mode === 'auto') return 'Auto';
  if (mode === 'default') return 'Tested defaults';
  if (mode === 'manual') return 'Manual';
  return mode || '—';
}

/** Return whether the requested particle mode enables automatic population tuning. */
export function isAutoParticleMode(mode: string | null | undefined): boolean {
  return mode === 'auto_throughput';
}

/** Return whether either CUDA kernel block mode enables automatic block tuning. */
export function isAutoTritonRequested(
  blockMode: string | null | undefined,
  intensityMode: string | null | undefined,
): boolean {
  return blockMode === 'auto' || intensityMode === 'auto';
}

/** Return whether an issue belongs to tuning-mode validation rather than generic settings. */
export function isTuningIssue(issue: Issue): boolean {
  return TUNING_ISSUE_CODES.includes(issue.code);
}

/** Read the three tuning modes requested by a settings document. */
export function requestedTuningModes(settings: Record<string, any> | null | undefined): {
  particle: string;
  tritonBlock: string;
  intensityBlocks: string;
} {
  const pso = settings?.pso ?? {};
  const backend = settings?.backend ?? {};
  return {
    particle: String(pso.particle_count_mode ?? 'manual'),
    tritonBlock: String(backend.triton_block_mode ?? 'auto'),
    intensityBlocks: String(backend.intensity_triton_blocks ?? 'auto'),
  };
}

/** Return the combined state of the three tuning modes: all auto, all manual, or custom. */
export function tuningMasterState(settings: Record<string, any> | null | undefined): 'auto' | 'manual' | 'custom' {
  const modes = requestedTuningModes(settings);
  const allAuto =
    modes.particle === 'auto_throughput' && modes.tritonBlock === 'auto' && modes.intensityBlocks === 'auto';
  const allManual =
    modes.particle === 'manual' && modes.tritonBlock === 'manual' && modes.intensityBlocks === 'default';
  if (allAuto) return 'auto';
  if (allManual) return 'manual';
  return 'custom';
}

/** Return the settings updates applied by the Standard-level Performance tuning master switch. */
export function tuningMasterUpdates(enabled: boolean): { path: string; value: string }[] {
  return [
    { path: 'pso.particle_count_mode', value: enabled ? 'auto_throughput' : 'manual' },
    { path: 'backend.triton_block_mode', value: enabled ? 'auto' : 'manual' },
    { path: 'backend.intensity_triton_blocks', value: enabled ? 'auto' : 'default' },
  ];
}

/** Return a concise label for the master switch state. */
export function tuningMasterStateLabel(state: 'auto' | 'manual' | 'custom'): string {
  if (state === 'auto') return 'Auto';
  if (state === 'manual') return 'Manual';
  return 'Custom';
}

/** Format per-local-optimiser-step particle throughput. */
export function formatThroughput(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—';
  return `${formatNumber(value, 0)} particles/s per local step`;
}

/** Format a measured local step or estimated local-optimisation duration in seconds. */
export function formatTuningSeconds(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—';
  return formatDuration(value);
}

/** Format a sub-second dispersion value (MAD or range) without losing resolution. */
export function formatTuningDispersion(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—';
  if (value < 0.1) return `${Math.max(0, Math.round(value * 1000))} ms`;
  return formatDuration(value);
}

/** Format an optional cache age in seconds. */
export function formatCacheAge(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return '—';
  return formatDuration(seconds);
}

/** Format a peak memory measurement in bytes. */
export function formatPeakMemory(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return '—';
  return formatBytes(bytes);
}

/** Format the probe stop reason recorded by particle auto tuning. */
export function formatStopReason(reason: string | null | undefined): string {
  if (!reason) return '—';
  const labels: Record<string, string> = {
    completed: 'Completed candidate sweep',
    plateau: 'Stopped at throughput plateau',
    memory_budget: 'Stopped at memory budget',
    out_of_memory: 'Stopped after out-of-memory candidate',
    time_budget: 'Stopped at probe time budget',
    insufficient_samples: 'Stopped: insufficient timed samples',
    candidate_error: 'Stopped: candidate error',
  };
  return labels[reason] ?? reason.replace(/_/g, ' ');
}

/** Format the sample count and measured step-time dispersion for one measurement. */
export function formatSampleDispersion(measurement: TuningMeasurement | null | undefined): string {
  if (!measurement) return '—';
  const parts: string[] = [];
  if (measurement.sample_count != null) {
    parts.push(`${measurement.sample_count} sample${measurement.sample_count === 1 ? '' : 's'}`);
  }
  if (measurement.step_time_mad_seconds != null) {
    parts.push(`MAD ${formatTuningDispersion(measurement.step_time_mad_seconds)}`);
  }
  if (measurement.step_time_range_seconds != null) {
    parts.push(`range ${formatTuningDispersion(measurement.step_time_range_seconds)}`);
  }
  return parts.length ? parts.join(' · ') : '—';
}

/** Format a CUDA kernel block configuration (probe or run). */
export function formatKernelConfig(config: TuningKernelConfig | null | undefined): string {
  if (!config) return '—';
  const parts: string[] = [];
  if (config.triton_block_s != null) parts.push(`block ${config.triton_block_s}`);
  if (config.intensity_blocks != null) {
    parts.push(`intensity ${config.intensity_blocks.length ? config.intensity_blocks.join(', ') : '—'}`);
  }
  if (config.fast_trig != null) parts.push(`fast trig ${config.fast_trig ? 'on' : 'off'}`);
  return parts.length ? parts.join(' · ') : '—';
}

/** Return whether the particle probe and the actual run used different CUDA kernel blocks. */
export function tritonConfigMismatch(particle: TuningParticleSummary | null | undefined): boolean {
  return Boolean(particle && particle.triton_config_matches_run === false);
}

/** Return a warning sentence when probe and run CUDA kernel blocks differ, otherwise null. */
export function formatKernelConfigMismatch(particle: TuningParticleSummary | null | undefined): string | null {
  if (!particle || particle.triton_config_matches_run !== false) return null;
  return (
    `The particle probe measured ${formatKernelConfig(particle.probe_triton)}, while the run uses ` +
    `${formatKernelConfig(particle.run_triton)} (different CUDA kernel block configurations). ` +
    'Predicted timings were measured with the probe configuration.'
  );
}

/** Compute total estimated local-optimisation time from per-iteration and iteration count. */
export function estimatedLocalOptimisationTotalSeconds(
  predictedIterationSeconds: number | null | undefined,
  totalIterations: number | null | undefined,
): number | null {
  if (predictedIterationSeconds == null || !Number.isFinite(predictedIterationSeconds)) return null;
  if (totalIterations == null || !Number.isFinite(totalIterations) || totalIterations <= 0) return null;
  return predictedIterationSeconds * totalIterations;
}

/** Return whether a candidate measurement is the selected particle population. */
export function isSelectedParticleCandidate(
  measurement: TuningMeasurement,
  selectedParticles: number,
  selectedMeasurementCandidate: number | null | undefined,
): boolean {
  if (selectedMeasurementCandidate != null) return measurement.candidate === selectedMeasurementCandidate;
  return measurement.succeeded && measurement.candidate === selectedParticles;
}

/** Return whether a resolution carries fallback provenance or warnings requiring persistent styling. */
export function tuningHasFallback(resolution: TuningResolution | null | undefined): boolean {
  if (!resolution) return false;
  if (resolution.warnings.length > 0) return true;
  if (resolution.particle.source === 'fallback' || resolution.particle.fallback_reason) return true;
  return Object.values(resolution.triton.families ?? {}).some(
    (family) => family.source === 'fallback' || Boolean(family.fallback_reason),
  );
}

/** Return the requested-mode summary from a snapshot settings summary and tuning metadata. */
export function snapshotRequestedModes(
  snapshot: RunSnapshot,
  resolution: TuningResolution | null,
): { particle: string; tritonBlock: string; intensityBlocks: string } {
  const summary = snapshot.settings_summary ?? {};
  return {
    particle: resolution?.requested_modes.particle_count_mode ?? summary.particle_count_mode ?? 'manual',
    tritonBlock: resolution?.requested_modes.triton_block_mode ?? summary.triton_block_mode ?? 'auto',
    intensityBlocks:
      resolution?.requested_modes.intensity_triton_blocks ?? summary.intensity_triton_blocks ?? 'auto',
  };
}

/** Return whether a snapshot's tuning modes required any tuning work (probe, cache or fallback). */
export function snapshotTuningPerformed(
  snapshot: RunSnapshot,
  resolution: TuningResolution | null,
): boolean {
  if (resolution) {
    if (resolution.tuning_performed) return true;
    return (
      isAutoParticleMode(resolution.requested_modes.particle_count_mode) ||
      isAutoTritonRequested(
        resolution.requested_modes.triton_block_mode,
        resolution.requested_modes.intensity_triton_blocks,
      ) ||
      tuningHasFallback(resolution)
    );
  }
  const summary = snapshot.settings_summary ?? {};
  if (summary.tuning_performed === true) return true;
  const hasModeInfo =
    'particle_count_mode' in summary ||
    'triton_block_mode' in summary ||
    'intensity_triton_blocks' in summary;
  if (!hasModeInfo) return false;
  const modes = snapshotRequestedModes(snapshot, null);
  return isAutoParticleMode(modes.particle) || isAutoTritonRequested(modes.tritonBlock, modes.intensityBlocks);
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value ?? null);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record).sort();
  return `{${keys.map((key) => `${JSON.stringify(key)}:${stableStringify(record[key])}`).join(',')}}`;
}

function pickKeys(source: Record<string, any> | null | undefined): Record<string, any> {
  const result: Record<string, any> = {};
  if (!source || typeof source !== 'object') return result;
  for (const key of Object.keys(source).sort()) result[key] = source[key];
  return result;
}

/**
 * Build the staleness key for tuning estimates from performance-relevant draft inputs.
 *
 * Device/backend/kernel, particle/Swarm, reflections/profile/loss/local-optimiser
 * settings, restraints and the parsed input files affect probe results. Harmless
 * fields such as structure name, seed, run/iteration counts and collection
 * temperature are deliberately ignored so editing them does not discard a
 * reusable estimate.
 */
export function tuningPerformanceKey(draft: Draft | null | undefined): string {
  if (!draft) return '';
  const settings = draft.settings ?? {};
  const files = (draft.files ?? [])
    .map((file) => ({ role: file.role, sha256: file.sha256, original_name: file.original_name }))
    .sort((left, right) => `${left.role}:${left.sha256}:${left.original_name}`.localeCompare(`${right.role}:${right.sha256}:${right.original_name}`));
  const relevant = {
    program: draft.program ?? null,
    files,
    h_torsion_choice: draft.h_torsion_choice ?? null,
    run: {
      device: settings.run?.device ?? null,
      particle_division: settings.run?.particle_division ?? null,
    },
    structure: {
      ignore_H_atoms: settings.structure?.ignore_H_atoms ?? null,
    },
    calculation: pickKeys(settings.calculation),
    optimiser: pickKeys(settings.optimiser),
    pso: pickKeys(settings.pso),
    backend: pickKeys(settings.backend),
    launch: {
      profile: draft.launch?.profile ?? false,
      step: draft.launch?.step ?? 1,
    },
  };
  return stableStringify(relevant);
}

/** Build the key used to detect whether a stored estimate still matches the draft. */
export function tuningDraftKey(draft: Draft | null | undefined): string {
  return tuningPerformanceKey(draft);
}

/** Return whether an estimate record matches the current workspace and performance key. */
export function isCurrentTuningEstimate(
  record: StoredTuningEstimate | null | undefined,
  workspaceId: string | null | undefined,
  draft: Draft | null | undefined,
): record is StoredTuningEstimate {
  if (!record || !workspaceId) return false;
  return record.workspaceId === workspaceId && record.draftKey === tuningPerformanceKey(draft);
}

function isRecord(value: unknown): value is Record<string, any> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function optionalFiniteNumber(value: unknown): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  return value;
}

function optionalString(value: unknown): string | null {
  return typeof value === 'string' && value ? value : null;
}

function parseKernelConfig(value: unknown): TuningKernelConfig | null {
  if (!isRecord(value)) return null;
  return {
    triton_block_s: optionalFiniteNumber(value.triton_block_s),
    intensity_blocks: Array.isArray(value.intensity_blocks)
      ? value.intensity_blocks
          .map((item: unknown) => Number(item))
          .filter((item: number) => Number.isFinite(item))
      : null,
    fast_trig: typeof value.fast_trig === 'boolean' ? value.fast_trig : null,
  };
}

function parseMeasurement(value: unknown): TuningMeasurement | null {
  if (!isRecord(value)) return null;
  const candidate = Number(value.candidate);
  if (!Number.isFinite(candidate)) return null;
  return {
    candidate,
    throughput: optionalFiniteNumber(value.throughput),
    step_time_seconds: optionalFiniteNumber(value.step_time_seconds),
    predicted_iteration_seconds: optionalFiniteNumber(value.predicted_iteration_seconds),
    peak_memory_bytes: optionalFiniteNumber(value.peak_memory_bytes),
    sample_count: optionalFiniteNumber(value.sample_count),
    step_time_mad_seconds: optionalFiniteNumber(value.step_time_mad_seconds),
    step_time_range_seconds: optionalFiniteNumber(value.step_time_range_seconds),
    succeeded: Boolean(value.succeeded),
    failure_reason: optionalString(value.failure_reason),
  };
}

function parseMeasurements(value: unknown): TuningParticleSummary['measurements'] {
  if (!isRecord(value)) return { count: 0, succeeded: 0, failed: 0, candidates: [] };
  return {
    count: Number(value.count ?? 0),
    succeeded: Number(value.succeeded ?? 0),
    failed: Number(value.failed ?? 0),
    candidates: Array.isArray(value.candidates)
      ? value.candidates
          .map((item: unknown) => parseMeasurement(item))
          .filter((item: TuningMeasurement | null): item is TuningMeasurement => item != null)
      : [],
  };
}

function parseProbeBudgets(value: unknown): TuningProbeBudgets | null {
  if (!isRecord(value)) return null;
  return {
    particle_probe_seconds: optionalFiniteNumber(value.particle_probe_seconds),
    cuda_kernel_candidate_timeout_seconds: optionalFiniteNumber(value.cuda_kernel_candidate_timeout_seconds),
    cuda_kernel_family_probe_time_budget_seconds: optionalFiniteNumber(
      value.cuda_kernel_family_probe_time_budget_seconds,
    ),
    cuda_kernel_probe_warmup: optionalFiniteNumber(value.cuda_kernel_probe_warmup),
    cuda_kernel_probe_repeats: optionalFiniteNumber(value.cuda_kernel_probe_repeats),
  };
}

/** Validate that a snapshot metadata payload looks like a tuning resolution object. */
export function parseTuningResolution(value: unknown): TuningResolution | null {
  if (!isRecord(value)) return null;
  if (!isRecord(value.particle) || !isRecord(value.triton) || !isRecord(value.requested_modes)) return null;
  const rawParticle = value.particle;
  const swarmSizeRaw = rawParticle.swarm_size ?? rawParticle.selected_swarm_size;
  const nSwarmsRaw = rawParticle.n_swarms ?? rawParticle.selected_n_swarms;
  const totalRaw = rawParticle.total_particles ?? rawParticle.selected_particles;
  const swarmSize = Number(swarmSizeRaw);
  let nSwarms = Number(nSwarmsRaw);
  let totalParticles = Number(totalRaw);
  if (!Number.isFinite(totalParticles) && Number.isFinite(swarmSize) && Number.isFinite(nSwarms)) {
    totalParticles = swarmSize * nSwarms;
  }
  if (!Number.isFinite(nSwarms) && Number.isFinite(swarmSize) && swarmSize > 0 && Number.isFinite(totalParticles)) {
    nSwarms = totalParticles / swarmSize;
  }
  if (!Number.isFinite(totalParticles) || !Number.isFinite(swarmSize) || !Number.isFinite(nSwarms)) return null;
  const tritonBlock = optionalFiniteNumber(value.triton.triton_block_s);
  if (tritonBlock == null) return null;
  const tritonRequestedModes = isRecord(value.triton.requested_modes) ? value.triton.requested_modes : {};
  const requestedModesSource = value.requested_modes;
  const probeBudgets = parseProbeBudgets(value.probe_budgets);
  const normalized: TuningResolution = {
    requested_modes: {
      particle_count_mode: String(
        requestedModesSource.particle_count_mode ?? rawParticle.requested_mode ?? 'manual',
      ),
      triton_block_mode: String(
        requestedModesSource.triton_block_mode ?? tritonRequestedModes.triton_block_mode ?? 'auto',
      ),
      intensity_triton_blocks: String(
        requestedModesSource.intensity_triton_blocks ?? tritonRequestedModes.intensity_triton_blocks ?? 'auto',
      ),
    },
    cache_dir_present: Boolean(value.cache_dir_present),
    cache_dir: typeof value.cache_dir === 'string' ? value.cache_dir : null,
    tuning_performed: Boolean(value.tuning_performed),
    particle: {
      requested_mode: String(
        rawParticle.requested_mode ?? requestedModesSource.particle_count_mode ?? 'manual',
      ),
      source: String(rawParticle.source ?? 'manual') as TuningSource,
      n_swarms: Math.round(nSwarms),
      swarm_size: Math.round(swarmSize),
      total_particles: Math.round(totalParticles),
      cache_key: optionalString(rawParticle.cache_key),
      cache_age_seconds: optionalFiniteNumber(rawParticle.cache_age_seconds),
      fallback_reason: optionalString(rawParticle.fallback_reason),
      predicted_iteration_seconds: optionalFiniteNumber(rawParticle.predicted_iteration_seconds),
      predicted_iteration_scope: optionalString(rawParticle.predicted_iteration_scope),
      predicted_throughput: optionalFiniteNumber(rawParticle.predicted_throughput),
      peak_memory_bytes: optionalFiniteNumber(rawParticle.peak_memory_bytes),
      stop_reason: optionalString(rawParticle.stop_reason),
      probe_elapsed_seconds: optionalFiniteNumber(rawParticle.probe_elapsed_seconds),
      probe_triton: parseKernelConfig(rawParticle.probe_triton),
      run_triton: parseKernelConfig(rawParticle.run_triton),
      triton_config_matches_run:
        typeof rawParticle.triton_config_matches_run === 'boolean'
          ? rawParticle.triton_config_matches_run
          : null,
      selected_measurement: parseMeasurement(rawParticle.selected_measurement),
      measurements: parseMeasurements(rawParticle.measurements),
    },
    triton: {
      requested_modes: {
        triton_block_mode: String(
          tritonRequestedModes.triton_block_mode ??
            requestedModesSource.triton_block_mode ??
            'auto',
        ),
        intensity_triton_blocks: String(
          tritonRequestedModes.intensity_triton_blocks ??
            requestedModesSource.intensity_triton_blocks ??
            'auto',
        ),
      },
      triton_block_s: tritonBlock,
      intensity_blocks: Array.isArray(value.triton.intensity_blocks)
        ? value.triton.intensity_blocks
            .map((item: unknown) => Number(item))
            .filter((item: number) => Number.isFinite(item))
        : [],
      fast_trig: Boolean(value.triton.fast_trig),
      families: isRecord(value.triton.families)
        ? (value.triton.families as TuningResolution['triton']['families'])
        : {},
    },
    ...(probeBudgets ? { probe_budgets: probeBudgets } : {}),
    warnings: Array.isArray(value.warnings) ? value.warnings.map((item: unknown) => String(item)) : [],
  };
  return normalized;
}

/** Read tuning provenance recorded in snapshot metadata or provenance metadata. */
export function readSnapshotTuning(snapshot: RunSnapshot | null | undefined): TuningResolution | null {
  if (!snapshot) return null;
  return (
    parseTuningResolution(snapshot.metadata?.tuning) ??
    parseTuningResolution(snapshot.provenance?.metadata?.tuning)
  );
}

/** Apply resolved effective tuning values to a snapshot settings summary, mirroring the backend. */
export function applyTuningToSettingsSummary(
  summary: Record<string, any>,
  resolution: TuningResolution | null | undefined,
): Record<string, any> {
  if (!resolution) return summary;
  const next: Record<string, any> = { ...summary };
  const modes = resolution.requested_modes;
  next.particle_count_mode = modes.particle_count_mode;
  next.triton_block_mode = modes.triton_block_mode;
  next.intensity_triton_blocks = modes.intensity_triton_blocks;
  const particle = resolution.particle;
  // Effective values only: no requested/resolved particle duplicates.
  delete next.requested_swarms;
  delete next.resolved_swarms;
  delete next.requested_swarm_size;
  delete next.resolved_swarm_size;
  delete next.requested_total_particles;
  delete next.resolved_total_particles;
  next.swarms = particle.n_swarms;
  next.swarm_size = particle.swarm_size;
  next.total_particles = particle.total_particles;
  next.particle_source = particle.source;
  if (typeof next.triton_block_s === 'number' && next.requested_triton_block_s === undefined) {
    next.requested_triton_block_s = next.triton_block_s;
  }
  next.triton_block_s = resolution.triton.triton_block_s;
  next.resolved_triton_block_s = resolution.triton.triton_block_s;
  next.intensity_blocks = [...resolution.triton.intensity_blocks];
  next.triton_fast_trig = resolution.triton.fast_trig;
  next.tuning_performed = resolution.tuning_performed;
  return next;
}

/** Apply a live `tuning.resolved` SSE payload to the current snapshot for immediate feedback. */
export function applyTuningResolvedEvent(snapshot: RunSnapshot, payload: unknown): RunSnapshot {
  const raw = isRecord(payload) && isRecord(payload.data) ? payload.data : payload;
  if (!isRecord(raw)) return snapshot;
  const resolution = parseTuningResolution(raw.tuning);
  const warnings = Array.isArray(raw.warnings)
    ? raw.warnings.map((item) => String(item))
    : resolution?.warnings ?? [];
  if (!resolution && warnings.length === 0) return snapshot;
  const metadata = { ...(snapshot.metadata ?? {}), ...(resolution ? { tuning: resolution } : {}) };
  const provenance = {
    ...snapshot.provenance,
    metadata: { ...(snapshot.provenance?.metadata ?? {}), ...(resolution ? { tuning: resolution } : {}) },
  };
  const nextWarnings = [...(snapshot.warnings ?? [])];
  for (const warning of warnings) {
    if (!nextWarnings.includes(warning)) nextWarnings.push(warning);
  }
  provenance.warnings = nextWarnings;
  return {
    ...snapshot,
    metadata,
    provenance,
    warnings: nextWarnings,
    settings_summary: resolution
      ? applyTuningToSettingsSummary(snapshot.settings_summary ?? {}, resolution)
      : snapshot.settings_summary,
  };
}

/** Format an effective particle population as total particles and swarm layout. */
export function formatEffectiveParticlePopulation(
  totalParticles: number,
  swarmSize: number,
  nSwarms: number,
): string {
  const swarmLabel = nSwarms === 1 ? 'swarm' : 'swarms';
  return `${formatCompact(totalParticles)} particles (${formatCompact(nSwarms)} ${swarmLabel} × ${formatCompact(swarmSize)} per swarm)`;
}

/** Legacy alias: format an effective population with total, swarm count and particles per swarm. */
export function formatParticlePopulation(
  totalParticles: number,
  swarmSize: number,
  nSwarms: number,
): string {
  return formatEffectiveParticlePopulation(totalParticles, swarmSize, nSwarms);
}

/** Format the effective particle resolution (total particles with n swarms × swarm_size). */
export function formatParticleResolution(particle: {
  total_particles: number;
  swarm_size: number;
  n_swarms: number;
}): string {
  return formatEffectiveParticlePopulation(particle.total_particles, particle.swarm_size, particle.n_swarms);
}

/** Shared effective particle summary used by Plan, rail, Review and Settings. */
export interface EffectiveParticleSummary {
  mode: string;
  auto: boolean;
  resolved: boolean;
  stale: boolean;
  nSwarms: number | null;
  swarmSize: number | null;
  totalParticles: number | null;
  source: TuningSource | null;
  text: string;
  sourceLabel: string | null;
}

/**
 * Build the effective particle population summary from settings and an optional resolution.
 *
 * A stale resolution is never presented as the effective population: shared summaries
 * fall back to the current Manual counts or an “Auto — pending” placeholder, while the
 * Performance check panel keeps the stale estimate visible with explicit stale labelling.
 */
export function effectiveParticleSummary(
  settings: Record<string, any> | null | undefined,
  resolution?: TuningResolution | null,
  options?: { stale?: boolean },
): EffectiveParticleSummary {
  const modes = requestedTuningModes(settings);
  const auto = isAutoParticleMode(modes.particle);
  const staleResolution = Boolean(options?.stale && resolution);
  const usableResolution = staleResolution ? null : resolution;
  if (usableResolution) {
    const particle = usableResolution.particle;
    return {
      mode: modes.particle,
      auto,
      resolved: true,
      stale: false,
      nSwarms: particle.n_swarms,
      swarmSize: particle.swarm_size,
      totalParticles: particle.total_particles,
      source: particle.source,
      text: formatParticleResolution(particle),
      sourceLabel: tuningSourceLabel(particle.source),
    };
  }
  const swarmSizeRaw = Number(settings?.pso?.swarm_size ?? 0);
  const swarmSize = Number.isFinite(swarmSizeRaw) && swarmSizeRaw > 0 ? swarmSizeRaw : null;
  if (auto) {
    return {
      mode: modes.particle,
      auto,
      resolved: false,
      stale: staleResolution,
      nSwarms: null,
      swarmSize,
      totalParticles: null,
      source: null,
      text:
        swarmSize != null
          ? `Auto — pending (${formatCompact(swarmSize)} per swarm)`
          : 'Auto — pending (swarm count chosen at preparation)',
      sourceLabel: null,
    };
  }
  const nSwarmsRaw = Number(settings?.pso?.n_swarms ?? 0);
  const nSwarms = Number.isFinite(nSwarmsRaw) ? nSwarmsRaw : 0;
  const total = swarmSize != null ? swarmSize * nSwarms : 0;
  return {
    mode: modes.particle,
    auto,
    resolved: false,
    stale: staleResolution,
    nSwarms,
    swarmSize,
    totalParticles: total,
    source: 'manual',
    text:
      swarmSize != null && nSwarms > 0
        ? formatEffectiveParticlePopulation(total, swarmSize, nSwarms)
        : '—',
    sourceLabel: 'Manual',
  };
}

/** Build the effective particle summary from a run snapshot and its tuning resolution. */
export function effectiveParticleSummaryFromSnapshot(
  snapshot: RunSnapshot | null | undefined,
  resolution: TuningResolution | null = null,
): EffectiveParticleSummary {
  if (!snapshot) {
    return {
      mode: 'manual',
      auto: false,
      resolved: false,
      stale: false,
      nSwarms: null,
      swarmSize: null,
      totalParticles: null,
      source: null,
      text: '—',
      sourceLabel: null,
    };
  }
  const modes = snapshotRequestedModes(snapshot, resolution);
  const auto = isAutoParticleMode(modes.particle);
  if (resolution) {
    const particle = resolution.particle;
    return {
      mode: modes.particle,
      auto,
      resolved: true,
      stale: false,
      nSwarms: particle.n_swarms,
      swarmSize: particle.swarm_size,
      totalParticles: particle.total_particles,
      source: particle.source,
      text: formatParticleResolution(particle),
      sourceLabel: tuningSourceLabel(particle.source),
    };
  }
  const summary = snapshot.settings_summary ?? {};
  const swarmSize = optionalFiniteNumber(summary.swarm_size);
  const nSwarms = optionalFiniteNumber(summary.swarms);
  const total = optionalFiniteNumber(summary.total_particles);
  if (auto && !summary.particle_source) {
    const terminal = isTerminalStatus(snapshot.status);
    return {
      mode: modes.particle,
      auto,
      resolved: false,
      stale: false,
      nSwarms: null,
      swarmSize,
      totalParticles: null,
      source: null,
      text: terminal
        ? 'Auto — not resolved (run ended before tuning completed)'
        : 'Auto — resolving…',
      sourceLabel: null,
    };
  }
  if (swarmSize != null && nSwarms != null && total != null) {
    const source = typeof summary.particle_source === 'string' ? (summary.particle_source as TuningSource) : null;
    return {
      mode: modes.particle,
      auto,
      resolved: Boolean(summary.particle_source),
      stale: false,
      nSwarms,
      swarmSize,
      totalParticles: total,
      source,
      text: formatEffectiveParticlePopulation(total, swarmSize, nSwarms),
      sourceLabel: source ? tuningSourceLabel(source) : auto ? null : 'Manual',
    };
  }
  return effectiveParticleSummary(
    {
      pso: { n_swarms: nSwarms ?? 0, swarm_size: swarmSize ?? 0, particle_count_mode: modes.particle },
    },
    null,
  );
}

/** Shared effective CUDA kernel block summary used across screens. */
export interface EffectiveKernelSummary {
  blockMode: string;
  intensityMode: string;
  auto: boolean;
  resolved: boolean;
  stale: boolean;
  text: string;
  resolvedText: string | null;
}

/**
 * Build the effective CUDA kernel block summary from settings and an optional resolution.
 *
 * Stale resolutions are ignored here just like particle summaries: the current
 * configured Auto/Manual text is returned with `stale: true` so callers can mark
 * that an estimate exists but is not effective.
 */
export function effectiveKernelSummary(
  settings: Record<string, any> | null | undefined,
  resolution?: TuningResolution | null,
  options?: { stale?: boolean },
): EffectiveKernelSummary {
  const modes = requestedTuningModes(settings);
  const auto = isAutoTritonRequested(modes.tritonBlock, modes.intensityBlocks);
  const stale = Boolean(options?.stale && resolution);
  const configuredBlock = settings?.backend?.triton_block_s;
  if (resolution && !stale) {
    const triton = resolution.triton;
    const intensity = triton.intensity_blocks.length ? triton.intensity_blocks.join(', ') : '—';
    const resolvedText = `sample block ${triton.triton_block_s} · intensity blocks ${intensity}`;
    return {
      blockMode: modes.tritonBlock,
      intensityMode: modes.intensityBlocks,
      auto,
      resolved: true,
      stale: false,
      text: resolvedText,
      resolvedText,
    };
  }
  const blockPart =
    modes.tritonBlock === 'auto'
      ? 'Auto (measured for this structure and device)'
      : `Manual block ${configuredBlock ?? '—'}`;
  const intensityPart =
    modes.intensityBlocks === 'auto' ? 'Auto (measured)' : 'Tested fixed defaults';
  return {
    blockMode: modes.tritonBlock,
    intensityMode: modes.intensityBlocks,
    auto,
    resolved: false,
    stale,
    text: `${blockPart} · intensity blocks ${intensityPart}`,
    resolvedText: null,
  };
}

function finiteBudgetValue(value: unknown): number | null {
  const number = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(number) && number > 0 ? number : null;
}

function readProbeBudget(response: TuningEstimateResponse | null | undefined, keys: string[]): number | null {
  if (!response) return null;
  const topLevel = response as unknown as Record<string, unknown>;
  const containers: Record<string, unknown>[] = [];
  if (isRecord(topLevel.resolution) && isRecord(topLevel.resolution.probe_budgets)) {
    containers.push(topLevel.resolution.probe_budgets);
  }
  // Tolerate a flattened top-level probe_budgets container if a server emits one.
  if (isRecord(topLevel.probe_budgets)) containers.push(topLevel.probe_budgets);
  for (const container of containers) {
    for (const key of keys) {
      const value = finiteBudgetValue(container[key]);
      if (value != null) return value;
    }
  }
  return null;
}

/**
 * Describe what bounds the Performance check probe without promising a total wall time.
 *
 * Particle probing uses a best-effort `pso.auto_probe_seconds` budget checked between
 * steps and candidates rather than preempting a prepare, compile or single timed step.
 * CUDA kernel block tuning uses separate per-family policies and may probe/cache on
 * first use, so the panel must not claim the whole estimate finishes within the
 * particle budget.
 */
export function probeBudgetDescription(
  settings: Record<string, any> | null | undefined,
  response?: TuningEstimateResponse | null,
): string {
  const configuredParticle = finiteBudgetValue(settings?.pso?.auto_probe_seconds);
  const responseParticle = readProbeBudget(response, ['particle_probe_seconds']);
  const particleBudget = responseParticle ?? configuredParticle ?? 30;
  const cudaFamilyBudget = readProbeBudget(response, ['cuda_kernel_family_probe_time_budget_seconds']);
  const particleClause = `Particle probing uses a best-effort auto_probe_seconds budget (currently ${formatDuration(particleBudget)}), checked between probe steps and candidates rather than preempting a prepare, compile or single timed step.`;
  const cudaClause =
    cudaFamilyBudget != null
      ? `CUDA kernel block tuning may additionally probe and cache on first use with separate per-family budgets (up to ${formatDuration(cudaFamilyBudget)} per kernel family).`
      : 'CUDA kernel block tuning may additionally probe and cache on first use with separate per-family budgets.';
  return `${particleClause} ${cudaClause}`;
}

/** Return the current or stale estimate response for a draft, preferring a matching key. */
export function selectTuningEstimate(
  record: StoredTuningEstimate | null | undefined,
  workspaceId: string | null | undefined,
  draft: Draft | null | undefined,
): { response: TuningEstimateResponse | null; stale: boolean; current: boolean } {
  if (!record || !workspaceId || record.workspaceId !== workspaceId) {
    return { response: null, stale: false, current: false };
  }
  const current = isCurrentTuningEstimate(record, workspaceId, draft);
  return { response: record.response, stale: !current, current };
}
