import { memo, useCallback, useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import { api, ApiError, triggerDownload } from '../api';
import { useApp } from '../state';
import { useRoute, Link } from '../router';
import {
  Badge,
  Banner,
  Button,
  Card,
  EmptyState,
  Modal,
  ProgressBar,
  Skeleton,
  StatTile,
  StatusPill,
  Tabs,
  Toggle,
} from '../components/ui';
import { Icon } from '../components/Icon';
import { LearningRateChart, LineChart } from '../components/Charts';
import { LivePlots } from '../components/LivePlots';
import { IterationsTable } from '../components/IterationsTable';
import type { LocalProgress, ResourceStats, RunSnapshot, TuningResolution } from '../types';
import {
  TUNING_LABELS,
  applyTuningResolvedEvent,
  effectiveParticleSummaryFromSnapshot,
  formatCacheAge,
  formatKernelConfig,
  formatKernelConfigMismatch,
  formatParticleResolution,
  formatPeakMemory,
  formatSampleDispersion,
  formatStopReason,
  formatThroughput,
  formatTuningSeconds,
  intensityBlocksModeLabel,
  isAutoParticleMode,
  particleModeLabel,
  readSnapshotTuning,
  snapshotRequestedModes,
  snapshotTuningPerformed,
  tritonBlockModeLabel,
  tuningHasFallback,
  tuningSourceLabel,
  tuningSourceTone,
} from '../tuning';
import {
  ACTIVE_STATUSES,
  applyOutOfMemoryReductions,
  classNames,
  deepClone,
  formatBytes,
  formatChi,
  formatCompact,
  formatDateTime,
  formatDuration,
  formatNumber,
  isActiveStatus,
  isTerminalStatus,
  markerLabel,
} from '../utils';

interface LogLine {
  id: number;
  timestamp: string;
  level: string;
  message: string;
}

type ParsedLogLine = Omit<LogLine, 'id'>;

const TERMINAL = new Set(['run.completed', 'run.failed', 'run.cancelled', 'run.interrupted']);
const MAX_LOG_LINES = 500;
const SNAPSHOT_REFRESH_COALESCE_MS = 300;

function parseLogText(text: string, limit = MAX_LOG_LINES): ParsedLogLine[] {
  const raw = text.split('\n').filter((line) => line.trim());
  const lines = raw.length > limit ? raw.slice(raw.length - limit) : raw;
  return lines.map((line) => {
    const match = line.match(/^\[(.*?)\]\s+(\w+)\s+(.*)$/);
    if (match) return { timestamp: match[1], level: match[2].toLowerCase(), message: match[3] };
    return { timestamp: '', level: 'info', message: line };
  });
}

function finiteNumber(value: unknown): number | null {
  if (value == null || value === '') return null;
  const number = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(number) ? number : null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

/** Accept both the SSE envelope ({type, data, timestamp}) and a flat payload. */
function parseLocalProgress(payload: unknown): LocalProgress | null {
  if (!isRecord(payload)) return null;
  const raw = isRecord(payload.data) ? payload.data : payload;
  const localIteration = finiteNumber(raw.local_iteration ?? raw.iteration);
  const localTotal = finiteNumber(raw.local_total_iterations ?? raw.total_iterations);
  if (localIteration == null || localTotal == null || localTotal <= 0) return null;
  return {
    phase: typeof raw.phase === 'string' ? raw.phase : '',
    run_index: finiteNumber(raw.run_index) ?? 0,
    local_iteration: localIteration,
    local_total_iterations: localTotal,
    min_chisqd: finiteNumber(raw.min_chisqd),
    elapsed_seconds: finiteNumber(raw.elapsed_seconds),
    updated_at:
      typeof raw.updated_at === 'string'
        ? raw.updated_at
        : typeof payload.timestamp === 'string'
          ? payload.timestamp
          : null,
  };
}

function localProgressTime(progress: LocalProgress | null): number {
  if (!progress?.updated_at) return Number.NaN;
  const time = Date.parse(progress.updated_at);
  return Number.isFinite(time) ? time : Number.NaN;
}

/** Snapshot refreshes can lag live SSE samples; adopt only a non-older sample. */
function preferLocalProgress(next: LocalProgress, current: LocalProgress | null): boolean {
  if (!current) return true;
  const nextTime = localProgressTime(next);
  const currentTime = localProgressTime(current);
  if (Number.isNaN(nextTime)) return false;
  if (Number.isNaN(currentTime)) return true;
  if (nextTime !== currentTime) return nextTime > currentTime;
  return next.local_iteration >= current.local_iteration;
}

function LiveLocalProgress({
  initial,
  runStatus,
  isActive,
  latestRef,
  sinkRef,
}: {
  initial: LocalProgress | null;
  runStatus: RunSnapshot['status'];
  isActive: boolean;
  latestRef: RefObject<LocalProgress | null>;
  sinkRef: RefObject<((progress: LocalProgress) => void) | null>;
}) {
  const [progress, setProgress] = useState<LocalProgress | null>(initial);
  const currentRef = useRef<LocalProgress | null>(initial);

  useEffect(() => {
    const applyLive = (next: LocalProgress) => {
      currentRef.current = next;
      setProgress(next);
    };
    sinkRef.current = applyLive;
    const pending = latestRef.current;
    if (pending) applyLive(pending);
    return () => {
      if (sinkRef.current === applyLive) sinkRef.current = null;
    };
  }, [latestRef, sinkRef]);

  useEffect(() => {
    const next = initial ?? null;
    if (!next) return;
    if (preferLocalProgress(next, currentRef.current)) {
      currentRef.current = next;
      setProgress(next);
    }
  }, [initial]);

  if (!isActive) return null;
  if (!progress) {
    if (runStatus === 'running' || runStatus === 'learning_rate') {
      return (
        <div className="local-progress-panel local-progress-idle">
          <div className="local-progress-head">
            <span className="fact-label">
              {runStatus === 'learning_rate' ? 'Learning-rate trial progress' : 'Local-step progress'}
            </span>
          </div>
          <p className="field-hint">
            {runStatus === 'learning_rate'
              ? 'Waiting for the first learning-rate trial update…'
              : 'Waiting for the first local-optimisation step update…'}
          </p>
        </div>
      );
    }
    return null;
  }
  const total = Math.max(1, progress.local_total_iterations);
  const iteration = Math.max(0, Math.min(total, progress.local_iteration));
  const fraction = iteration / total;
  const phaseLabel = progress.phase.toLowerCase();
  const learningRate =
    phaseLabel.includes('learning') || (!phaseLabel && runStatus === 'learning_rate');
  return (
    <div className={classNames('local-progress-panel', learningRate && 'is-learning-rate')}>
      <div className="local-progress-head">
        <span className="fact-label">
          {learningRate ? 'Learning-rate trial progress' : 'Local-step progress'}
        </span>
        <Badge tone={learningRate ? 'violet' : 'primary'}>{learningRate ? 'LR search' : 'Inner loop'}</Badge>
        <span className="muted">run {progress.run_index > 0 ? progress.run_index : 1}</span>
        <span className="local-progress-count mono tabular">
          {iteration} / {total}
        </span>
      </div>
      <ProgressBar
        value={fraction}
        tone={learningRate ? 'warning' : 'primary'}
        label={learningRate ? 'Learning-rate trial progress' : 'Local-step progress'}
        height={6}
      />
      <div className="local-progress-meta">
        <span>
          {learningRate ? 'Learning-rate trial' : 'Local optimisation step'} {iteration} of {total}
        </span>
        <span className="tabular">
          live min χ² <strong>{formatChi(progress.min_chisqd)}</strong>
        </span>
        {progress.elapsed_seconds != null && (
          <span>elapsed {formatDuration(progress.elapsed_seconds)}</span>
        )}
      </div>
    </div>
  );
}

const RESOURCE_POLL_MS = 2000;

function formatResourceBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return '—';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  if (bytes >= 1024 ** 2) return `${Math.round(bytes / 1024 ** 2)} MB`;
  return formatBytes(bytes);
}

function usageFraction(used: number | null | undefined, total: number | null | undefined): number | null {
  if (used == null || total == null || !Number.isFinite(used) || !Number.isFinite(total) || total <= 0) return null;
  return Math.max(0, Math.min(1, used / total));
}

function normaliseResourceStats(payload: unknown): ResourceStats | null {
  if (!isRecord(payload)) return null;
  const raw = isRecord(payload.data) ? payload.data : payload;
  const cpuPercent = finiteNumber(raw.cpu_percent);
  const memoryUsed = finiteNumber(raw.memory_used_bytes);
  const memoryTotal = finiteNumber(raw.memory_total_bytes);
  const rawGpus = Array.isArray(raw.gpus) ? raw.gpus : [];
  const gpus = rawGpus.filter(isRecord).map((gpu, index) => ({
    index: finiteNumber(gpu.index) ?? index,
    name: typeof gpu.name === 'string' && gpu.name ? gpu.name : `GPU ${index}`,
    memory_used_bytes: finiteNumber(gpu.memory_used_bytes),
    memory_total_bytes: finiteNumber(gpu.memory_total_bytes),
    utilization_percent: finiteNumber(gpu.utilization_percent),
  }));
  if (cpuPercent == null && memoryUsed == null && gpus.length === 0) return null;
  const loadAverage = Array.isArray(raw.load_average)
    ? raw.load_average
        .map((value) => finiteNumber(value))
        .filter((value): value is number => value != null)
    : null;
  return {
    timestamp: typeof raw.timestamp === 'string' ? raw.timestamp : '',
    cpu_percent: cpuPercent,
    memory_used_bytes: memoryUsed,
    memory_total_bytes: memoryTotal,
    load_average: loadAverage,
    gpus,
  };
}

function ResourcePanel({ active }: { active: boolean }) {
  const [stats, setStats] = useState<ResourceStats | null>(null);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    if (!active) {
      setStats(null);
      setUnavailable(false);
      return;
    }
    let cancelled = false;
    const load = async () => {
      try {
        const response = await fetch('/api/v1/system/resources');
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const parsed = normaliseResourceStats(await response.json());
        if (!parsed) throw new Error('Malformed resource payload');
        if (cancelled) return;
        setStats(parsed);
        setUnavailable(false);
      } catch {
        if (!cancelled) setUnavailable(true);
      }
    };
    void load();
    const timer = window.setInterval(() => void load(), RESOURCE_POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [active]);

  if (!active) return null;
  const memoryFraction = stats ? usageFraction(stats.memory_used_bytes, stats.memory_total_bytes) : null;

  return (
    <div className="resource-panel" aria-label="Host and GPU resource usage">
      <div className="resource-panel-head">
        <span className="fact-label">System resources</span>
        <span className="muted">live · every 2 s</span>
      </div>
      {unavailable && !stats ? (
        <p className="resource-note" role="status">
          System resource stats are unavailable right now.
        </p>
      ) : !stats ? (
        <p className="resource-note" role="status">
          Collecting resource stats…
        </p>
      ) : (
        <>
          <div className="resource-grid">
            <div className="resource-metric">
              <div className="resource-metric-head">
                <span>CPU</span>
                <strong className="mono tabular">
                  {stats.cpu_percent != null ? `${Math.round(stats.cpu_percent)}%` : '—'}
                </strong>
              </div>
              <ProgressBar
                value={stats.cpu_percent != null ? Math.max(0, Math.min(1, stats.cpu_percent / 100)) : null}
                label="CPU utilisation"
                height={5}
              />
            </div>
            <div className="resource-metric">
              <div className="resource-metric-head">
                <span>Host memory</span>
                <strong className="mono tabular">
                  {formatResourceBytes(stats.memory_used_bytes)} / {formatResourceBytes(stats.memory_total_bytes)}
                </strong>
              </div>
              <ProgressBar value={memoryFraction} label="Host memory usage" height={5} />
            </div>
            {stats.load_average && stats.load_average.length > 0 && (
              <div className="resource-metric">
                <div className="resource-metric-head">
                  <span>Load average</span>
                  <strong className="mono tabular">
                    {stats.load_average.map((value) => value.toFixed(2)).join(' · ')}
                  </strong>
                </div>
              </div>
            )}
          </div>
          {stats.gpus.length > 0 ? (
            <div className="resource-gpu-list">
              {stats.gpus.map((gpu) => (
                <div key={gpu.index} className="resource-gpu">
                  <div className="resource-metric-head">
                    <span>
                      GPU {gpu.index} · {gpu.name}
                    </span>
                    <strong className="mono tabular">
                      {gpu.utilization_percent != null ? `${Math.round(gpu.utilization_percent)}% util` : 'util —'} · VRAM{' '}
                      {formatResourceBytes(gpu.memory_used_bytes)} / {formatResourceBytes(gpu.memory_total_bytes)}
                    </strong>
                  </div>
                  <div className="resource-gpu-bars">
                    <ProgressBar
                      value={
                        gpu.utilization_percent != null
                          ? Math.max(0, Math.min(1, gpu.utilization_percent / 100))
                          : null
                      }
                      label={`GPU ${gpu.index} utilisation`}
                      height={5}
                    />
                    <ProgressBar
                      value={usageFraction(gpu.memory_used_bytes, gpu.memory_total_bytes)}
                      tone="warning"
                      label={`GPU ${gpu.index} VRAM usage`}
                      height={5}
                    />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="resource-note">No GPU devices reported.</p>
          )}
          {unavailable && (
            <p className="resource-note" role="status">
              Resource polling is unavailable; showing the last sample.
            </p>
          )}
        </>
      )}
    </div>
  );
}

function ElapsedValue({
  startedAt,
  elapsedSeconds,
  active,
}: {
  startedAt?: string | null;
  elapsedSeconds: number;
  active: boolean;
}) {
  const compute = useCallback(() => {
    if (!startedAt || !active) return elapsedSeconds;
    const started = new Date(startedAt).getTime();
    if (!Number.isFinite(started)) return elapsedSeconds;
    return Math.max(elapsedSeconds, (Date.now() - started) / 1000);
  }, [startedAt, elapsedSeconds, active]);
  const [seconds, setSeconds] = useState(compute);

  useEffect(() => {
    setSeconds(compute());
    if (!active || !startedAt) return;
    const timer = window.setInterval(() => setSeconds(compute()), 500);
    return () => window.clearInterval(timer);
  }, [active, startedAt, compute]);

  return <strong className="tabular">{formatDuration(seconds)}</strong>;
}

const ConvergenceCard = memo(function ConvergenceCard({
  series,
  markers,
  status,
}: {
  series: RunSnapshot['series'];
  markers: RunSnapshot['markers'];
  status: RunSnapshot['status'];
}) {
  const bestValues = useMemo(
    () =>
      series
        .map((point) => point.best_so_far ?? point.best_chisqd)
        .filter((value): value is number => typeof value === 'number'),
    [series],
  );
  const convergenceSeries = useMemo(
    () => [
      {
        name: 'Best χ² so far',
        color: 'var(--chart-observed)',
        points: series
          .filter((point) => typeof (point.best_so_far ?? point.best_chisqd) === 'number')
          .map((point) => ({ x: point.index + 1, y: Number(point.best_so_far ?? point.best_chisqd) })),
        area: true,
      },
      {
        name: 'Iteration best',
        color: 'var(--chart-calculated)',
        points: series.map((point) => ({ x: point.index + 1, y: Number(point.best_chisqd) })),
        dashed: true,
      },
    ],
    [series],
  );
  const chartMarkers = useMemo(
    () =>
      markers.flatMap((marker) =>
        marker.kinds.map((kind) => ({
          x: marker.iteration_index + 1,
          label: markerLabel(kind),
          color: 'var(--chart-marker)',
          dashed: true,
        })),
      ),
    [markers],
  );

  return (
    <Card
      title="Convergence"
      subtitle="Best χ² so far and per-iteration best from streamed iteration events."
      actions={
        bestValues.length > 0 && (
          <span className="mini-metric">
            latest <strong className="mono">{formatChi(bestValues[bestValues.length - 1])}</strong>
          </span>
        )
      }
    >
      {series.length === 0 ? (
        <EmptyState icon="chart" compact title="Waiting for the first completed iteration">
          {status === 'queued'
            ? 'The convergence curve will start when this run reaches the active slot.'
            : 'Progress updates stream from the compute worker; the chart appears as soon as iteration 1 completes.'}
        </EmptyState>
      ) : (
        <LineChart
          series={convergenceSeries}
          markers={chartMarkers}
          height={260}
          xLabel="Global iteration"
          yLabel="χ²"
          ariaLabel="Convergence chart of best chi-squared per iteration"
        />
      )}
    </Card>
  );
});

function phaseText(status: string, phase: string): string {
  switch (phase) {
    case 'queued':
      return 'Queued — waiting for the active run slot';
    case 'preparing':
      return 'Preparing — loading structure, resolving backend';
    case 'tuning':
      return 'Tuning — measuring particles and CUDA kernel block sizes';
    case 'learning_rate':
      return 'Learning-rate search in progress';
    case 'running':
      return 'Running local optimisation iterations';
    case 'finalising':
      return 'Finalising — writing manifest and archive';
    default:
      return phase || status;
  }
}

function formatFamilyBlocks(blockSizes: Record<string, number>): string {
  const entries = Object.entries(blockSizes ?? {});
  if (entries.length === 0) return '—';
  return entries.map(([name, value]) => `${name}=${value}`).join(', ');
}

/**
 * Show compact resolved performance tuning provenance and fallback warnings recorded on a run.
 *
 * Collapsed by default; expanded automatically when a fallback or warning was
 * recorded. Runs with no tuning work (manual particle and non-auto CUDA kernel
 * modes) suppress the card entirely.
 */
function RunTuningProvenance({ snapshot }: { snapshot: RunSnapshot }) {
  const resolution: TuningResolution | null = readSnapshotTuning(snapshot);
  const summary = snapshot.settings_summary ?? {};
  const performed = snapshotTuningPerformed(snapshot, resolution);
  const fallback = tuningHasFallback(resolution);
  const [open, setOpen] = useState(fallback || Boolean(resolution && resolution.warnings.length > 0));
  useEffect(() => {
    if (fallback) setOpen(true);
  }, [fallback]);
  if (!resolution) {
    if (!performed) return null;
    const { particle, tritonBlock, intensityBlocks } = snapshotRequestedModes(snapshot, null);
    if (isTerminalStatus(snapshot.status)) {
      return (
        <Card
          title="Performance tuning"
          subtitle="The run ended before automatic tuning was resolved."
          className="tuning-provenance-card"
        >
          <Banner severity="info" title="Automatic tuning was not resolved">
            Auto — not resolved (run ended before tuning completed). Particle count: {particleModeLabel(particle)} ·
            CUDA kernel block sizes: {tritonBlockModeLabel(tritonBlock)} · Intensity CUDA kernel blocks:{' '}
            {intensityBlocksModeLabel(intensityBlocks)}. No concrete resolved values or source provenance were recorded
            for this run.
          </Banner>
        </Card>
      );
    }
    return (
      <Card
        title="Performance tuning"
        subtitle="Requested tuning modes resolved during run preparation."
        className="tuning-provenance-card"
      >
        <Banner severity="info" title="Automatic tuning is resolving">
          Particle count: {particleModeLabel(particle)} · CUDA kernel block sizes:{' '}
          {tritonBlockModeLabel(tritonBlock)} · Intensity CUDA kernel blocks:{' '}
          {intensityBlocksModeLabel(intensityBlocks)}. Concrete values and source provenance appear here after
          preparation completes.
        </Banner>
      </Card>
    );
  }
  if (!performed && !fallback) return null;
  const particle = resolution.particle;
  const triton = resolution.triton;
  const families = Object.entries(triton.families ?? {});
  const warnings = Array.from(new Set((resolution.warnings ?? []).filter(Boolean)));
  const mismatch = formatKernelConfigMismatch(particle);
  return (
    <Card
      title="Performance tuning"
      subtitle="Resolved effective particle count, CUDA kernel block sizes, source and fallback context recorded for this run."
      className={classNames('tuning-provenance-card', fallback && 'is-fallback')}
      actions={
        <>
          <Badge tone={tuningSourceTone(particle.source)}>
            particles {tuningSourceLabel(particle.source)}
          </Badge>
          <Badge tone="neutral">{particleModeLabel(resolution.requested_modes.particle_count_mode)}</Badge>
        </>
      }
    >
      {fallback && (
        <Banner severity="warning" title="Tuning fallback recorded">
          One or more automatic tuning layers fell back to tested defaults. Resolved values remain frozen in this run's
          snapshot; check the reasons below before comparing timings.
        </Banner>
      )}
      <dl className="review-dl tuning-dl">
        <div>
          <dt>Particles</dt>
          <dd className="mono">
            {formatParticleResolution(particle)}
            {particle.source === 'cache' && particle.cache_age_seconds != null
              ? ` · cache ${formatCacheAge(particle.cache_age_seconds)} old`
              : ''}
          </dd>
        </div>
        <div>
          <dt>{TUNING_LABELS.throughput}</dt>
          <dd className="mono">{formatThroughput(particle.predicted_throughput)}</dd>
        </div>
        <div>
          <dt>{TUNING_LABELS.estimatedLoIteration}</dt>
          <dd className="mono">{formatTuningSeconds(particle.predicted_iteration_seconds)}</dd>
        </div>
      </dl>
      <details
        className="tuning-provenance-details"
        open={open}
        onToggle={(event) => setOpen(event.currentTarget.open)}
      >
        <summary>Performance tuning details</summary>
        {mismatch && (
          <Banner severity="warning" title="Probe and run CUDA kernel blocks differ">
            {mismatch}
          </Banner>
        )}
        <div className="provenance-grid">
          <dl className="review-dl">
            <div>
              <dt>Particle population</dt>
              <dd className="mono">{formatParticleResolution(particle)}</dd>
            </div>
            <div>
              <dt>Layout</dt>
              <dd className="mono">
                {particle.n_swarms} swarm{particle.n_swarms === 1 ? '' : 's'} × {particle.swarm_size} per swarm ={' '}
                {formatCompact(particle.total_particles)}
              </dd>
            </div>
            <div>
              <dt>Requested modes</dt>
              <dd>
                particles {particleModeLabel(resolution.requested_modes.particle_count_mode)} · CUDA kernel block sizes{' '}
                {tritonBlockModeLabel(resolution.requested_modes.triton_block_mode)} · intensity CUDA kernel blocks{' '}
                {intensityBlocksModeLabel(resolution.requested_modes.intensity_triton_blocks)}
              </dd>
            </div>
            <div>
              <dt>{TUNING_LABELS.source} / cache</dt>
              <dd>
                {tuningSourceLabel(particle.source)}
                {particle.cache_key
                  ? ` · cache ${particle.cache_key.slice(0, 20)}${particle.cache_key.length > 20 ? '…' : ''} (age ${formatCacheAge(particle.cache_age_seconds)})`
                  : ' · no cache entry'}
              </dd>
            </div>
            {particle.fallback_reason && (
              <div>
                <dt>Particle fallback</dt>
                <dd>{particle.fallback_reason}</dd>
              </div>
            )}
            {particle.stop_reason && (
              <div>
                <dt>{TUNING_LABELS.stopReason}</dt>
                <dd>{formatStopReason(particle.stop_reason)}</dd>
              </div>
            )}
            {particle.probe_elapsed_seconds != null && (
              <div>
                <dt>Probe duration</dt>
                <dd className="mono">{formatTuningSeconds(particle.probe_elapsed_seconds)}</dd>
              </div>
            )}
            {particle.selected_measurement && (
              <div>
                <dt>{TUNING_LABELS.sampleDispersion}</dt>
                <dd className="mono">{formatSampleDispersion(particle.selected_measurement)}</dd>
              </div>
            )}
            <div>
              <dt>Predicted timing / memory</dt>
              <dd className="mono">
                {TUNING_LABELS.throughput} {formatThroughput(particle.predicted_throughput)} · estimated local-optimisation time per
                iteration {formatTuningSeconds(particle.predicted_iteration_seconds)} · peak{' '}
                {formatPeakMemory(particle.peak_memory_bytes)}
              </dd>
            </div>
            {particle.probe_triton && (
              <div>
                <dt>Probe CUDA kernel blocks</dt>
                <dd className="mono">{formatKernelConfig(particle.probe_triton)}</dd>
              </div>
            )}
            {particle.run_triton && (
              <div>
                <dt>Run CUDA kernel blocks</dt>
                <dd className="mono">{formatKernelConfig(particle.run_triton)}</dd>
              </div>
            )}
            {particle.triton_config_matches_run != null && (
              <div>
                <dt>Probe / run kernel blocks</dt>
                <dd>
                  {particle.triton_config_matches_run ? (
                    <Badge tone="success">Match</Badge>
                  ) : (
                    <Badge tone="warning">Different configurations</Badge>
                  )}
                </dd>
              </div>
            )}
          </dl>
          <dl className="review-dl">
            <div>
              <dt>CUDA kernel sample block</dt>
              <dd className="mono">
                {triton.triton_block_s} · intensity [{triton.intensity_blocks.join(', ') || '—'}] · fast trig{' '}
                {triton.fast_trig ? 'on' : 'off'}
              </dd>
            </div>
            {families.length === 0 ? (
              <div>
                <dt>CUDA kernel families</dt>
                <dd className="muted">No per-family provenance recorded.</dd>
              </div>
            ) : (
              families.map(([name, family]) => (
                <div key={name}>
                  <dt className="mono">{name}</dt>
                  <dd>
                    <span className="mono">{formatFamilyBlocks(family.block_sizes)}</span>{' '}
                    <Badge tone={tuningSourceTone(family.source)}>{tuningSourceLabel(family.source)}</Badge>
                    {family.fallback_reason && (
                      <div className="tuning-failure">Fallback: {family.fallback_reason}</div>
                    )}
                  </dd>
                </div>
              ))
            )}
            <div>
              <dt>Resolved values</dt>
              <dd className="mono">
                tuning {resolution.tuning_performed ? 'performed' : 'not performed'} · summary{' '}
                {summary.total_particles ?? '—'} particles, block {summary.triton_block_s ?? '—'}
              </dd>
            </div>
          </dl>
        </div>
        {warnings.length > 0 && (
          <ul className="plain-list tuning-warning-list">
            {warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        )}
      </details>
    </Card>
  );
}

export function RunMonitorScreen({ runId }: { runId: string }) {
  const {
    workspaceId,
    setWorkspaceId,
    applyDraft,
    updateDraft,
    pushToast,
    refreshActiveRun,
    theme,
  } = useApp();
  const { navigate } = useRoute();
  const [snapshot, setSnapshot] = useState<RunSnapshot | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [logLines, setLogLines] = useState<LogLine[]>([]);
  const [connection, setConnection] = useState<'connecting' | 'live' | 'reconnecting' | 'snapshot' | 'done'>('connecting');
  const [autoScroll, setAutoScroll] = useState(true);
  const [monitorTab, setMonitorTab] = useState<'monitor' | 'iterations' | 'learning-rate'>('monitor');
  const [eventIterationIndex, setEventIterationIndex] = useState<number | null>(null);
  const [cancelOpen, setCancelOpen] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [duplicating, setDuplicating] = useState(false);
  const logRef = useRef<HTMLDivElement | null>(null);
  const snapshotRef = useRef<RunSnapshot | null>(null);
  snapshotRef.current = snapshot;
  const runIdRef = useRef(runId);
  runIdRef.current = runId;
  const localProgressRef = useRef<LocalProgress | null>(null);
  const localProgressSink = useRef<((progress: LocalProgress) => void) | null>(null);

  const refresh = useCallback(async () => {
    try {
      const next = await api.getRun(runId);
      if (runIdRef.current !== runId) return null;
      setSnapshot(next);
      setLoadError(null);
      return next;
    } catch (error) {
      if (runIdRef.current === runId) {
        setLoadError(error instanceof Error ? error.message : 'Could not load the run.');
      }
      return null;
    }
  }, [runId]);

  useEffect(() => {
    let cancelled = false;
    let source: EventSource | null = null;
    let pollTimer: number | null = null;
    let refreshTimer: number | null = null;
    let refreshInFlight = false;
    let refreshPending = false;
    let terminalHandled = false;
    let logSeq = 0;

    setSnapshot(null);
    setLogLines([]);
    setEventIterationIndex(null);
    localProgressRef.current = null;
    setLoadError(null);
    setConnection('connecting');

    const appendLog = (entry: ParsedLogLine) => {
      logSeq += 1;
      const line: LogLine = { id: logSeq, ...entry };
      setLogLines((current) => {
        if (current.length >= MAX_LOG_LINES) {
          return [...current.slice(current.length - MAX_LOG_LINES + 1), line];
        }
        return [...current, line];
      });
    };

    function stopPolling() {
      if (pollTimer !== null) {
        window.clearInterval(pollTimer);
        pollTimer = null;
      }
    }

    function scheduleRefresh(delay = SNAPSHOT_REFRESH_COALESCE_MS) {
      if (cancelled || refreshTimer !== null) return;
      refreshTimer = window.setTimeout(() => {
        refreshTimer = null;
        void flushRefresh();
      }, delay);
    }

    async function flushRefresh() {
      if (cancelled) return;
      if (refreshInFlight) {
        refreshPending = true;
        return;
      }
      refreshInFlight = true;
      try {
        await refresh();
      } finally {
        refreshInFlight = false;
        if (refreshPending && !cancelled) {
          refreshPending = false;
          scheduleRefresh(0);
        }
      }
    }

    function startPolling() {
      if (cancelled || pollTimer !== null) return;
      pollTimer = window.setInterval(() => {
        void refresh().then((next) => {
          if (cancelled || !next) return;
          if (!ACTIVE_STATUSES.includes(next.status)) {
            stopPolling();
            setConnection('done');
          }
        });
      }, 1500);
    }

    const connect = () => {
      if (cancelled || typeof EventSource === 'undefined') {
        if (!cancelled) setConnection('snapshot');
        startPolling();
        return;
      }
      source = new EventSource(api.eventsUrl(runId, 0));
      source.onopen = () => {
        if (cancelled || terminalHandled) return;
        setConnection('live');
        stopPolling();
      };
      source.onmessage = (event) => {
        if (cancelled) return;
        let payload: unknown;
        try {
          payload = JSON.parse(event.data);
        } catch {
          return;
        }
        if (!isRecord(payload)) return;
        const payloadType = typeof payload.type === 'string' ? payload.type : '';
        const payloadData = isRecord(payload.data) ? payload.data : {};
        const timestamp = typeof payload.timestamp === 'string' ? payload.timestamp : '';
        if (payloadType === 'log') {
          appendLog({
            timestamp,
            level: String(payloadData.level ?? 'info'),
            message: String(payloadData.message ?? ''),
          });
          return;
        }
        if (payloadType === 'local.progress') {
          const progress = parseLocalProgress(payload);
          if (progress) {
            localProgressRef.current = progress;
            localProgressSink.current?.(progress);
          }
          return;
        }
        if (payloadType === 'tuning.resolved') {
          // Apply the same resolution the server records so provenance appears
          // immediately, then coalesce a snapshot refetch for related metadata.
          setSnapshot((current) => (current ? applyTuningResolvedEvent(current, payload) : current));
        }
        if (TERMINAL.has(payloadType)) {
          if (terminalHandled) return;
          terminalHandled = true;
          stopPolling();
          if (refreshTimer !== null) {
            window.clearTimeout(refreshTimer);
            refreshTimer = null;
          }
          setConnection('done');
          window.setTimeout(async () => {
            if (cancelled) return;
            const next = await refresh();
            if (next) setSnapshot(next);
            if (source) {
              source.close();
              source = null;
            }
            await refreshActiveRun();
          }, 180);
          return;
        }
        if (payloadType === 'iteration.completed') {
          const rawIndex = payloadData.index ?? payload.index;
          const index = finiteNumber(rawIndex);
          if (index != null && index >= 0) {
            setEventIterationIndex((current) => (current == null ? index : Math.max(current, index)));
          }
        }
        // Coalesce lifecycle/iteration snapshot refetches so bursts of events
        // do not trigger a GET per event.
        scheduleRefresh();
      };
      source.onerror = () => {
        if (cancelled || terminalHandled) return;
        setConnection('reconnecting');
        startPolling();
      };
    };

    (async () => {
      const first = await refresh();
      if (cancelled || !first) return;
      if (!ACTIVE_STATUSES.includes(first.status)) {
        setConnection('done');
        try {
          const text = await api.getLog(runId);
          if (!cancelled) {
            const parsed = parseLogText(text);
            let seq = 0;
            setLogLines(parsed.map((line) => ({ id: ++seq, ...line })));
          }
        } catch {
          /* log may not exist for some terminal states */
        }
        return;
      }
      connect();
    })();

    return () => {
      cancelled = true;
      if (source) source.close();
      stopPolling();
      if (refreshTimer !== null) window.clearTimeout(refreshTimer);
    };
  }, [runId, refresh, refreshActiveRun]);

  useEffect(() => {
    if (autoScroll && logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logLines, autoScroll]);

  const isActive = snapshot ? isActiveStatus(snapshot.status) : false;

  const handleCancel = async () => {
    if (!snapshot) return;
    setCancelling(true);
    try {
      const next = await api.cancelRun(snapshot.id);
      setSnapshot(next);
      setCancelOpen(false);
      pushToast(
        snapshot.status === 'queued' ? 'Queued run cancelled.' : 'Cancellation requested — completed iterations are kept.',
        'info',
      );
      await refreshActiveRun();
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not cancel the run.', 'error');
    } finally {
      setCancelling(false);
    }
  };

  const handleDuplicate = async (reduced = false) => {
    if (!snapshot) return;
    setDuplicating(true);
    try {
      const result = await api.duplicateRun(snapshot.id);
      const targetWorkspace = result.workspace_id;
      const targetDraft = deepClone(result.draft.draft);
      if (reduced) {
        const resolution = readSnapshotTuning(snapshot);
        const summaryData = snapshot.settings_summary ?? {};
        const summarySwarms = Number(summaryData.swarms);
        const summarySwarmSize = Number(summaryData.swarm_size);
        const effectivePopulation = resolution
          ? { nSwarms: resolution.particle.n_swarms, swarmSize: resolution.particle.swarm_size }
          : summaryData.particle_source && Number.isFinite(summarySwarms) && Number.isFinite(summarySwarmSize)
            ? { nSwarms: summarySwarms, swarmSize: summarySwarmSize }
            : undefined;
        applyOutOfMemoryReductions(targetDraft, effectivePopulation);
      }
      let savedEnvelope = result.draft;
      if (reduced) {
        savedEnvelope = await api.putDraft(targetWorkspace, targetDraft, result.draft.version);
      }
      const reducedSummary =
        'particle count switched to Manual at up to half of the previous effective population where it can be reduced (a 1-particle population cannot be halved further), reflections halved and capped at 50% without raising lower values, Auto particle/memory caps lowered without raising existing limits, and memory warm-up enabled (Expert setting)';
      if (targetWorkspace !== workspaceId) {
        setWorkspaceId(targetWorkspace);
        pushToast(
          reduced
            ? `Duplicated into workspace ${targetWorkspace} with reduced load — ${reducedSummary}. Review before launching.`
            : `Duplicated into workspace ${targetWorkspace}.`,
          reduced ? 'info' : 'success',
        );
        navigate('/setup/settings');
        return;
      }
      await applyDraft(savedEnvelope);
      pushToast(
        reduced
          ? `Duplicated with reduced load — ${reducedSummary}. Review the changed settings before launching.`
          : 'Duplicated run into a new editable draft.',
        reduced ? 'info' : 'success',
      );
      navigate('/setup/settings');
    } catch (error) {
      pushToast(error instanceof ApiError ? error.message : 'Could not duplicate the run.', 'error');
    } finally {
      setDuplicating(false);
    }
  };

  const handleRerun = async () => {
    if (!snapshot) return;
    try {
      const response = await api.rerun(snapshot.id);
      pushToast(
        response.queued
          ? 'Queued a new run behind the active run from the stored snapshot.'
          : 'Started a new run from the stored snapshot.',
        'success',
      );
      await refreshActiveRun();
      navigate(`/runs/${response.run_id}`);
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not rerun from snapshot.', 'error');
    }
  };

  if (loadError && !snapshot) {
    return (
      <div className="screen">
        <Banner severity="danger" title="Could not open this run">
          {loadError}
        </Banner>
        <Button variant="secondary" icon="arrow-left" onClick={() => navigate('/runs')}>
          Back to runs
        </Button>
      </div>
    );
  }

  if (!snapshot) {
    return (
      <div className="screen">
        <div className="stack-md">
          <Skeleton height={34} width="45%" />
          <Skeleton height={180} />
          <div className="monitor-grid">
            <Skeleton height={280} />
            <Skeleton height={280} />
          </div>
        </div>
      </div>
    );
  }

  const summary = snapshot.settings_summary ?? {};
  const snapshotResolution = readSnapshotTuning(snapshot);
  const particleSummary = effectiveParticleSummaryFromSnapshot(snapshot, snapshotResolution);
  const tuningWarningSet = new Set((snapshotResolution?.warnings ?? []).filter(Boolean));
  const runnerWarnings = Array.from(
    new Set((snapshot.warnings ?? []).filter((warning) => warning && !tuningWarningSet.has(warning))),
  );
  const progress = snapshot.progress_fraction;
  const indeterminate = ['preparing', 'learning_rate', 'finalising'].includes(snapshot.status);
  const artifacts = [...(snapshot.artifacts ?? [])].sort((left, right) => {
    const leftIndex = left.iteration_index ?? -1;
    const rightIndex = right.iteration_index ?? -1;
    if (leftIndex !== rightIndex) return rightIndex - leftIndex;
    return (right.label ?? '').localeCompare(left.label ?? '');
  });
  const bestArtifact = artifacts.find((item) => item.key === 'best_cif');
  const archiveArtifact = artifacts.find((item) => item.key === 'archive');
  const logArtifact = artifacts.find((item) => item.key === 'log');
  const completedIterations = snapshot.series.length;
  const failed = snapshot.status === 'failed' || snapshot.status === 'interrupted';
  const error = snapshot.error;
  const seriesLatestIndex = snapshot.series.length > 0 ? snapshot.series[snapshot.series.length - 1].index : null;
  const latestIterationIndex =
    seriesLatestIndex == null
      ? eventIterationIndex
      : eventIterationIndex == null
        ? seriesLatestIndex
        : Math.max(seriesLatestIndex, eventIterationIndex);
  const bestIterationIndex = snapshot.best_iteration_index ?? latestIterationIndex;
  const runSettings = (snapshot.provenance?.settings?.run ?? {}) as Record<string, any>;
  const structureSettings = snapshot.provenance?.settings?.structure as Record<string, any> | undefined;
  const structureSummary = snapshot.provenance?.structure as Record<string, any> | undefined;
  const hydrogensRemoved = Boolean(
    structureSettings?.ignore_H_atoms ?? structureSummary?.effective_ignore_h_atoms ?? true,
  );
  const division = runSettings.particle_division;
  const hasDivision = Array.isArray(division)
    ? division.length > 1
    : typeof division === 'string' && division.trim().length > 0;
  const multiGpu = snapshot.metadata?.use_multi_gpu === true || (runSettings.device === 'multi' && hasDivision);

  return (
    <div className="screen monitor-screen">
      <nav className="breadcrumb-row breadcrumb-trail" aria-label="Breadcrumb">
        <Link to="/runs" className="text-link">
          <Icon name="arrow-left" size={14} /> Runs
        </Link>
        <span className="breadcrumb-sep" aria-hidden="true">
          /
        </span>
        <span className="breadcrumb-current">{snapshot.name}</span>
        <span className="breadcrumb-sep" aria-hidden="true">
          /
        </span>
        <span className="breadcrumb-current" aria-current="page">
          Monitor
        </span>
      </nav>
      <header className="screen-head">
        <div>
          <div className="title-row">
            <h1>{snapshot.name}</h1>
            <StatusPill status={snapshot.status} />
            {snapshot.cancel_requested && isActive && <Badge tone="warning">Cancellation requested</Badge>}
          </div>
          <p className="screen-sub">
            <span className="mono">{snapshot.id}</span> · {snapshot.program} · created {formatDateTime(snapshot.created_at)}
            {snapshot.started_at && <> · started {formatDateTime(snapshot.started_at)}</>}
          </p>
        </div>
        <div className="head-actions wrap">
          {isActive && (
            <>
              <Button variant="secondary" icon="chart" onClick={() => navigate(`/results/${snapshot.id}`)}>
                View results
              </Button>
              <Button variant="danger-ghost" icon="stop" onClick={() => setCancelOpen(true)}>
                Cancel run
              </Button>
            </>
          )}
          {!isActive && (
            <>
              <Button
                variant="secondary"
                icon="play"
                onClick={() => navigate(`/results/${snapshot.id}`)}
              >
                View results
              </Button>
              <Button variant="ghost" icon="copy" loading={duplicating} onClick={() => void handleDuplicate(false)}>
                Duplicate with settings
              </Button>
              <Button variant="ghost" icon="refresh" onClick={() => void handleRerun()}>
                Rerun from snapshot
              </Button>
            </>
          )}
          {archiveArtifact && (
            <Button
              variant="secondary"
              icon="download"
              onClick={() => triggerDownload(api.artifactUrl(snapshot.id, archiveArtifact.key), archiveArtifact.filename)}
            >
              Download archive
            </Button>
          )}
        </div>
      </header>

      {runnerWarnings.length > 0 && (
        <div className="stack-sm">
          {runnerWarnings.map((warning) => (
            <Banner key={warning} severity="warning" title="Runner warning">
              {warning}
            </Banner>
          ))}
        </div>
      )}
      {snapshot.metadata?.fallback_note && (
        <Banner severity="warning" title="Backend fallback occurred during the run">
          {snapshot.metadata.fallback_note}
        </Banner>
      )}

      <RunTuningProvenance snapshot={snapshot} />

      {failed && error && (
        <Card
          title={error.code === 'oom' ? 'GPU ran out of memory' : snapshot.status === 'interrupted' ? 'Run interrupted' : 'Optimisation failed'}
          className="error-card"
        >
          <div className="error-panel">
            <div className="error-headline">
              <Icon name="error" size={22} />
              <div>
                <strong>{error.message}</strong>
                <span>
                  Phase: {error.phase} · {completedIterations} completed iteration(s) preserved
                </span>
              </div>
            </div>
            {error.recovery.length > 0 && (
              <ul className="recovery-list">
                {error.recovery.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            )}
            {error.code === 'oom' && (
              <div className="row-gap-sm">
                <Button variant="primary" icon="copy" loading={duplicating} onClick={() => void handleDuplicate(true)}>
                  Duplicate with reduced load
                </Button>
                <Button variant="secondary" icon="sliders" onClick={() => navigate('/setup/settings')}>
                  Edit current draft run
                </Button>
              </div>
            )}
            <div className="row-gap-sm">
              <Button variant="secondary" icon="copy" loading={duplicating} onClick={() => void handleDuplicate(false)}>
                Duplicate run
              </Button>
              <Button variant="ghost" icon="refresh" onClick={() => void handleRerun()}>
                Rerun unchanged
              </Button>
            </div>
            <details className="raw-details">
              <summary>Raw error detail</summary>
              <pre>{error.raw || 'No raw detail recorded.'}</pre>
            </details>
          </div>
        </Card>
      )}

      {snapshot.status === 'completed' && (
        <Banner
          severity="success"
          title={`Run completed · best χ² ${formatChi(snapshot.best_chisqd)}`}
          action={
            <Button variant="primary" icon="chart" onClick={() => navigate(`/results/${snapshot.id}`)}>
              View results
            </Button>
          }
        >
          {completedIterations} iteration{completedIterations === 1 ? '' : 's'} completed in{' '}
          {formatDuration(snapshot.elapsed_seconds)} on {snapshot.resolved_backend ?? 'unknown backend'}.
          {bestArtifact && ' CIFs and the full archive are ready in Results.'}
        </Banner>
      )}
      {snapshot.status === 'cancelled' && (
        <Banner
          severity="info"
          title={`Run cancelled after ${completedIterations} iteration${completedIterations === 1 ? '' : 's'}`}
          action={
            completedIterations > 0 ? (
              <Button variant="secondary" icon="chart" onClick={() => navigate(`/results/${snapshot.id}`)}>
                Inspect preserved results
              </Button>
            ) : undefined
          }
        >
          Completed iterations and artifacts are preserved. Inputs and the draft run are untouched.
        </Banner>
      )}

      <Card title="Progress" className="monitor-progress-card">
        {snapshot.status === 'queued' ? (
          <div className="queued-panel">
            <Icon name="queue" size={22} />
            <div>
              <strong>
                Queued{snapshot.queue_position ? ` · position ${snapshot.queue_position}` : ''}
              </strong>
              <p>The run is snapshotted and waiting for the active compute slot. Cancel is available while queued.</p>
            </div>
          </div>
        ) : (
          <>
            <div className="progress-head">
              <div>
                <strong className="progress-phase">{phaseText(snapshot.status, snapshot.phase)}</strong>
                <span className="progress-sub">
                  {snapshot.status === 'running' && (
                    <>
                      GALLOP run {Math.max(1, snapshot.run_index)} of {snapshot.total_runs} · iteration{' '}
                      {snapshot.iteration || 1} of {snapshot.total_iterations}
                    </>
                  )}
                  {snapshot.status === 'learning_rate' && 'Selected learning rate will be recorded when the search completes.'}
                  {snapshot.status === 'preparing' &&
                    (snapshot.phase === 'tuning'
                      ? 'Resolving automatic particle count and CUDA kernel block sizes before timed iterations.'
                      : 'Parsing inputs and building the structure on the server.')}
                  {snapshot.status === 'finalising' && 'Writing best CIF, manifest, log, convergence CSV and archive.'}
                  {['completed', 'failed', 'cancelled', 'interrupted'].includes(snapshot.status) &&
                    `${completedIterations} of ${snapshot.total_runs * snapshot.total_iterations} iterations completed`}
                </span>
              </div>
              <div className="progress-pct" aria-live="polite">
                {progress != null && !indeterminate ? `${Math.round(progress * 100)}%` : '—'}
              </div>
            </div>
            <ProgressBar
              value={progress}
              indeterminate={indeterminate}
              tone={snapshot.status === 'failed' ? 'danger' : snapshot.status === 'completed' ? 'success' : 'primary'}
              label="Overall run progress"
              height={10}
            />
            <div className="progress-facts">
              <div>
                <span className="fact-label">Best χ²</span>
                <strong className="tabular">{formatChi(snapshot.best_chisqd)}</strong>
              </div>
              <div>
                <span className="fact-label">Elapsed</span>
                <ElapsedValue
                  startedAt={snapshot.started_at}
                  elapsedSeconds={snapshot.elapsed_seconds}
                  active={isActive}
                />
              </div>
              <div>
                <span className="fact-label">ETA</span>
                <strong className="tabular">
                  {isActive && ACTIVE_STATUSES.includes(snapshot.status) && snapshot.eta_seconds != null
                    ? `≈ ${formatDuration(snapshot.eta_seconds)}`
                    : isActive
                      ? 'estimating…'
                      : '—'}
                </strong>
              </div>
              <div>
                <span className="fact-label">Backend / device</span>
                <strong className="mono">
                  {snapshot.resolved_backend ?? 'resolving…'} · {snapshot.device ?? '—'}
                </strong>
              </div>
              <div>
                <span className="fact-label">Particles</span>
                <strong className="tabular">
                  {particleSummary.totalParticles != null
                    ? formatCompact(particleSummary.totalParticles)
                    : particleSummary.text}
                </strong>
              </div>
            </div>
            <LiveLocalProgress
              initial={snapshot.local_progress ?? null}
              runStatus={snapshot.status}
              isActive={isActive}
              latestRef={localProgressRef}
              sinkRef={localProgressSink}
            />
            {multiGpu && (
              <p className="field-hint">
                Per-device local-step progress is not streamed in multi-GPU mode yet; progress remains at
                outer-iteration granularity for multi-GPU runs.
              </p>
            )}
          </>
        )}
        <ResourcePanel active={isActive} />
      </Card>

      <Tabs
        tabs={[
          { id: 'monitor', label: 'Live monitor', icon: 'chart' },
          { id: 'iterations', label: 'Iterations', icon: 'list', count: snapshot.series.length },
          { id: 'learning-rate', label: 'Learning rate', icon: 'sparkle' },
        ]}
        value={monitorTab}
        onChange={(id) => setMonitorTab(id as 'monitor' | 'iterations' | 'learning-rate')}
        ariaLabel="Run monitor views"
      />

      {monitorTab === 'iterations' ? (
        <IterationsTable
          run={snapshot}
          onViewStructure={(index) => navigate(`/results/${snapshot.id}?tab=structure&iteration=${index}`)}
        />
      ) : monitorTab === 'learning-rate' ? (
        <Card
          title="Learning rate finder"
          subtitle="Sweep curve and selected learning rate recorded during the pre-run search."
          actions={
            snapshot.selected_lr != null ? (
              <Badge tone="primary">selected {formatNumber(snapshot.selected_lr, 5)}</Badge>
            ) : null
          }
        >
          {snapshot.learning_rate &&
          snapshot.learning_rate.trial_values.length > 0 &&
          snapshot.learning_rate.losses.length > 0 ? (
            <LearningRateChart
              data={snapshot.learning_rate}
              selectedLr={snapshot.selected_lr ?? snapshot.learning_rate.learning_rate ?? null}
              height={320}
            />
          ) : (
            <EmptyState icon="chart" compact title="No learning-rate sweep recorded">
              {snapshot.status === 'learning_rate'
                ? 'Learning-rate search is running; the sweep curve will appear here when it completes.'
                : snapshot.provenance?.settings?.optimiser?.find_lr
                  ? 'No learning-rate sweep was recorded for this run.'
                  : 'Learning-rate search was disabled; the manual learning rate is used.'}
            </EmptyState>
          )}
        </Card>
      ) : (
        <>
      <div className="monitor-grid">
        <ConvergenceCard
          series={snapshot.series}
          markers={snapshot.markers}
          status={snapshot.status}
        />

        <Card
          title="Event timeline & artifacts"
          subtitle="Scheduled events recorded from iteration events; artifacts appear as they are produced."
        >
          {snapshot.markers.length === 0 ? (
            <p className="muted">
              No scheduled PSO events have triggered yet. Global update and randomise-worst
              markers appear here when their configured iterations complete.
            </p>
          ) : (
            <ul className="timeline-list">
              {snapshot.markers.map((marker, index) => (
                <li key={`${marker.iteration_index}-${index}`}>
                  <span className="timeline-dot" />
                  <div>
                    <strong>
                      {marker.labels.length ? marker.labels.join(' · ') : marker.kinds.map(markerLabel).join(' · ')}
                    </strong>
                    <span>
                      Global iteration {marker.iteration_index + 1} · run {marker.run_index} · iteration {marker.iteration}
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          )}
          <div className="monitor-artifacts">
            <h3 className="subhead">Artifacts</h3>
            {artifacts.length === 0 ? (
              <p className="muted">Artifacts are written after the first iteration and at finalisation.</p>
            ) : (
              <ul className="artifact-list compact">
                {artifacts.map((artifact) => (
                  <li key={artifact.key}>
                    <Button
                      size="sm"
                      variant="ghost"
                      icon="download"
                      onClick={() => triggerDownload(api.artifactUrl(snapshot.id, artifact.key), artifact.filename)}
                    >
                      {artifact.label}
                    </Button>
                    <span className="mono muted">{formatBytes(artifact.size)}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </Card>
      </div>

      <LivePlots
        key={snapshot.id}
        runId={snapshot.id}
        program={snapshot.program}
        latestIndex={latestIterationIndex}
        bestIndex={bestIterationIndex}
        bestChisqd={snapshot.best_chisqd ?? null}
        theme={theme}
        isActive={isActive}
        hideHydrogens={hydrogensRemoved}
      />

      <Card
        title="Live log"
        subtitle="Structured worker and supervisor events."
        actions={
          <div className="row-gap-sm">
            <Badge
              tone={
                connection === 'live'
                  ? 'success'
                  : connection === 'reconnecting' || connection === 'snapshot'
                    ? 'warning'
                    : 'neutral'
              }
              icon={connection === 'live' ? 'check' : connection === 'done' ? 'check-circle' : 'clock'}
            >
              {connection === 'live'
                ? 'SSE live'
                : connection === 'reconnecting'
                  ? 'Reconnecting — snapshot fallback active'
                  : connection === 'snapshot'
                    ? 'Snapshot polling fallback'
                    : connection === 'done'
                      ? 'Stream complete'
                      : 'Connecting…'}
            </Badge>
            <Toggle checked={autoScroll} onChange={setAutoScroll} label="Auto-scroll" />
            {logArtifact && (
              <Button
                size="sm"
                variant="ghost"
                icon="download"
                onClick={() => triggerDownload(api.artifactUrl(snapshot.id, logArtifact.key), logArtifact.filename)}
              >
                Download log
              </Button>
            )}
          </div>
        }
      >
        <div className="log-viewer" ref={logRef} tabIndex={0} aria-label="Live run log">
          {logLines.length === 0 ? (
            <p className="muted">No log lines yet.</p>
          ) : (
            logLines.map((line) => (
              <div key={line.id} className={`log-line log-${line.level}`}>
                <span className="log-time mono">{line.timestamp ? formatDateTime(line.timestamp) : ''}</span>
                <span className={`log-level log-level-${line.level}`}>{line.level.toUpperCase()}</span>
                <span className="log-message">{line.message}</span>
              </div>
            ))
          )}
        </div>
      </Card>

      <Card title="Run metadata & provenance" subtitle="Snapshotted request, settings, resolved device and inputs.">
        <div className="provenance-grid">
          <dl className="review-dl">
            <div>
              <dt>Plan</dt>
              <dd>
                {summary.n_GALLOP_runs ?? '—'} × {summary.n_GALLOP_iters ?? '—'} iterations · {summary.n_LO_iters ?? '—'}{' '}
                local-optimisation steps · {summary.optimiser ?? '—'}
              </dd>
            </div>
            <div>
              <dt>Particles / reflections</dt>
              <dd>
                {particleSummary.text}
                {particleSummary.sourceLabel ? ` · ${particleSummary.sourceLabel}` : ''} ·{' '}
                {summary.reflection_percentage ?? '—'}% reflections
              </dd>
            </div>
            {(summary.particle_source || summary.tuning_performed != null) && (
              <div>
                <dt>Tuning modes</dt>
                <dd className="mono">
                  particles {particleModeLabel(summary.particle_count_mode ?? 'manual')} (
                  {summary.particle_source ?? '—'}) · CUDA kernel block sizes{' '}
                  {tritonBlockModeLabel(summary.triton_block_mode ?? 'auto')} · intensity CUDA kernel blocks{' '}
                  {intensityBlocksModeLabel(summary.intensity_triton_blocks ?? 'auto')}
                  {summary.tuning_performed ? ' · tuned during preparation' : ''}
                </dd>
              </div>
            )}
            <div>
              <dt>Seed / profile</dt>
              <dd className="mono">
                seed {snapshot.seed ?? '—'} · profile {summary.profile ? `on (step ${summary.step})` : 'off'} · restraints{' '}
                {summary.restraints_total ?? 0}
              </dd>
            </div>
            <div>
              <dt>Learning rate</dt>
              <dd className="mono">
                {snapshot.selected_lr != null
                  ? `selected ${formatNumber(snapshot.selected_lr, 5)}`
                  : summary.find_lr
                    ? 'search pending'
                    : `manual ${summary.lr ?? '—'}`}
              </dd>
            </div>
            {snapshot.metadata?.requested_backend && (
              <div>
                <dt>Backend</dt>
                <dd className="mono">
                  requested {snapshot.metadata.requested_backend} → resolved {snapshot.metadata.resolved_backend ?? '—'} ·
                  torch {snapshot.metadata.torch_version ?? '—'} · triton {snapshot.metadata.triton_version ?? '—'}
                </dd>
              </div>
            )}
          </dl>
          <div>
            <h3 className="subhead">Snapshot inputs</h3>
            <ul className="review-file-list compact">
              {(snapshot.provenance?.input_files ?? []).map((file) => (
                <li key={`${file.snapshot_name}-${file.sha256}`}>
                  <div>
                    <span className="mono">{file.original_name}</span>
                    <Badge tone="neutral">{file.role}</Badge>
                  </div>
                  <div className="review-file-meta">
                    <span className="mono" title={file.sha256}>
                      {String(file.sha256 ?? '').slice(0, 12)}…
                    </span>
                    <span>{formatBytes(file.size ?? null)}</span>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </Card>

        </>
      )}

      <Modal
        open={cancelOpen}
        onClose={() => setCancelOpen(false)}
        title="Cancel run?"
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setCancelOpen(false)}>
              Keep running
            </Button>
            <Button variant="danger" icon="stop" loading={cancelling} onClick={() => void handleCancel()}>
              Cancel run
            </Button>
          </>
        }
      >
        <p>
          Completed iterations and their CIFs will be kept and remain downloadable. The current iteration may be lost,
          and the GPU/CPU worker is stopped cleanly. Inputs and the draft run are untouched.
        </p>
      </Modal>
    </div>
  );
}
