/**
 * Shared tuning helpers for preflight estimates, run snapshots and monitor provenance.
 *
 * The browser UI never measures hardware itself: these helpers only format and
 * reconcile the strict-JSON resolution payloads returned by the backend estimate
 * endpoint and recorded in run metadata.
 */
import type {
  Draft,
  RunSnapshot,
  TuningEstimateResponse,
  TuningMeasurement,
  TuningResolution,
  TuningSource,
} from './types';
import { formatBytes, formatCompact, formatDuration, formatNumber } from './utils';

/** Store the workspace/draft identity alongside a preflight estimate response. */
export interface StoredTuningEstimate {
  workspaceId: string;
  draftKey: string;
  response: TuningEstimateResponse;
}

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

/** Return the requested particle-count mode label used in setup summaries. */
export function particleModeLabel(mode: string | null | undefined): string {
  if (mode === 'auto_throughput') return 'Auto (throughput probe)';
  if (mode === 'manual') return 'Manual';
  return mode || '—';
}

/** Return the requested sample-block mode label used in setup summaries. */
export function tritonBlockModeLabel(mode: string | null | undefined): string {
  if (mode === 'auto') return 'Auto (per-family probe)';
  if (mode === 'manual') return 'Manual';
  return mode || '—';
}

/** Return the requested intensity-block mode label used in setup summaries. */
export function intensityBlocksModeLabel(mode: string | null | undefined): string {
  if (mode === 'auto') return 'Auto (per-family probe)';
  if (mode === 'default') return 'Tested defaults';
  return mode || '—';
}

/** Return whether the requested particle mode enables automatic population tuning. */
export function isAutoParticleMode(mode: string | null | undefined): boolean {
  return mode === 'auto_throughput';
}

/** Return whether either Triton block mode enables automatic block tuning. */
export function isAutoTritonRequested(
  blockMode: string | null | undefined,
  intensityMode: string | null | undefined,
): boolean {
  return blockMode === 'auto' || intensityMode === 'auto';
}

/** Format particles per second for selected measurements, or an em dash when unmodelled. */
export function formatThroughput(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—';
  return `${formatNumber(value, 0)} particles/s`;
}

/** Format a measured step or full-iteration duration in seconds. */
export function formatTuningSeconds(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—';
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

/** Build a stable key for the draft payload sent to the estimate endpoint. */
export function tuningDraftKey(draft: Draft | null | undefined): string {
  if (!draft) return '';
  return JSON.stringify(draft);
}

/** Return whether an estimate record matches the current workspace and draft. */
export function isCurrentTuningEstimate(
  record: StoredTuningEstimate | null | undefined,
  workspaceId: string | null | undefined,
  draft: Draft | null | undefined,
): record is StoredTuningEstimate {
  if (!record || !workspaceId) return false;
  return record.workspaceId === workspaceId && record.draftKey === tuningDraftKey(draft);
}

function isRecord(value: unknown): value is Record<string, any> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

/** Validate that a snapshot metadata payload looks like a tuning resolution object. */
export function parseTuningResolution(value: unknown): TuningResolution | null {
  if (!isRecord(value)) return null;
  if (!isRecord(value.particle) || !isRecord(value.triton) || !isRecord(value.requested_modes)) return null;
  if (typeof value.particle.selected_particles !== 'number') return null;
  if (typeof value.triton.triton_block_s !== 'number') return null;
  const normalized: TuningResolution = {
    requested_modes: {
      particle_count_mode: String(value.requested_modes.particle_count_mode ?? 'manual'),
      triton_block_mode: String(value.requested_modes.triton_block_mode ?? 'auto'),
      intensity_triton_blocks: String(value.requested_modes.intensity_triton_blocks ?? 'auto'),
    },
    cache_dir_present: Boolean(value.cache_dir_present),
    cache_dir: typeof value.cache_dir === 'string' ? value.cache_dir : null,
    tuning_performed: Boolean(value.tuning_performed),
    particle: {
      requested_mode: String(value.particle.requested_mode ?? value.requested_modes.particle_count_mode ?? 'manual'),
      requested_n_swarms: Number(value.particle.requested_n_swarms ?? 0),
      requested_swarm_size: Number(value.particle.requested_swarm_size ?? 0),
      requested_particles: Number(value.particle.requested_particles ?? 0),
      selected_n_swarms: Number(value.particle.selected_n_swarms ?? 0),
      selected_swarm_size: Number(value.particle.selected_swarm_size ?? 0),
      selected_particles: Number(value.particle.selected_particles),
      source: String(value.particle.source ?? 'manual') as TuningSource,
      cache_key: typeof value.particle.cache_key === 'string' ? value.particle.cache_key : null,
      cache_age_seconds:
        typeof value.particle.cache_age_seconds === 'number' ? value.particle.cache_age_seconds : null,
      fallback_reason: typeof value.particle.fallback_reason === 'string' ? value.particle.fallback_reason : null,
      predicted_iteration_seconds:
        typeof value.particle.predicted_iteration_seconds === 'number'
          ? value.particle.predicted_iteration_seconds
          : null,
      predicted_throughput:
        typeof value.particle.predicted_throughput === 'number' ? value.particle.predicted_throughput : null,
      peak_memory_bytes:
        typeof value.particle.peak_memory_bytes === 'number' ? value.particle.peak_memory_bytes : null,
      selected_measurement: isRecord(value.particle.selected_measurement)
        ? (value.particle.selected_measurement as TuningMeasurement)
        : null,
      measurements: isRecord(value.particle.measurements)
        ? {
            count: Number(value.particle.measurements.count ?? 0),
            succeeded: Number(value.particle.measurements.succeeded ?? 0),
            failed: Number(value.particle.measurements.failed ?? 0),
            candidates: Array.isArray(value.particle.measurements.candidates)
              ? (value.particle.measurements.candidates as TuningMeasurement[])
              : [],
          }
        : { count: 0, succeeded: 0, failed: 0, candidates: [] },
    },
    triton: {
      requested_modes: {
        triton_block_mode: String(
          value.triton.requested_modes?.triton_block_mode ??
            value.requested_modes.triton_block_mode ??
            'auto',
        ),
        intensity_triton_blocks: String(
          value.triton.requested_modes?.intensity_triton_blocks ??
            value.requested_modes.intensity_triton_blocks ??
            'auto',
        ),
      },
      triton_block_s: Number(value.triton.triton_block_s),
      intensity_blocks: Array.isArray(value.triton.intensity_blocks)
        ? value.triton.intensity_blocks.map((item: unknown) => Number(item))
        : [],
      fast_trig: Boolean(value.triton.fast_trig),
      families: isRecord(value.triton.families)
        ? (value.triton.families as TuningResolution['triton']['families'])
        : {},
    },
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

/** Apply resolved concrete tuning values to a snapshot settings summary, mirroring the backend. */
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
  next.requested_swarms = particle.requested_n_swarms;
  next.requested_swarm_size = particle.requested_swarm_size;
  next.requested_total_particles = particle.requested_particles;
  next.swarms = particle.selected_n_swarms;
  next.resolved_swarms = particle.selected_n_swarms;
  next.swarm_size = particle.selected_swarm_size;
  next.resolved_swarm_size = particle.selected_swarm_size;
  next.total_particles = particle.selected_particles;
  next.resolved_total_particles = particle.selected_particles;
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
export function applyTuningResolvedEvent(
  snapshot: RunSnapshot,
  payload: unknown,
): RunSnapshot {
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

/** Format one population layout as total, particles per swarm and swarm count. */
export function formatParticlePopulation(
  totalParticles: number,
  swarmSize: number,
  nSwarms: number,
): string {
  const swarmLabel = nSwarms === 1 ? 'swarm' : 'swarms';
  return `${formatCompact(totalParticles)} total · ${formatCompact(swarmSize)} per swarm × ${formatCompact(nSwarms)} ${swarmLabel}`;
}

/** Format requested versus selected particle totals with fixed per-swarm size and resolved swarms. */
export function formatParticleResolution(particle: {
  requested_particles: number;
  requested_swarm_size: number;
  requested_n_swarms: number;
  selected_particles: number;
  selected_swarm_size: number;
  selected_n_swarms: number;
}): string {
  const requested = formatParticlePopulation(
    particle.requested_particles,
    particle.requested_swarm_size,
    particle.requested_n_swarms,
  );
  const selected = formatParticlePopulation(
    particle.selected_particles,
    particle.selected_swarm_size,
    particle.selected_n_swarms,
  );
  if (requested === selected) return selected;
  return `${requested} → ${selected}`;
}
