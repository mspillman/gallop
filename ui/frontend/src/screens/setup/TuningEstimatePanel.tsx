import { useApp } from '../../state';
import { Link } from '../../router';
import { Badge, Banner, Button, Card, IssueList } from '../../components/ui';
import type { Issue, TuningMeasurement, TuningResolution } from '../../types';
import {
  TUNING_LABELS,
  effectiveKernelSummary,
  effectiveParticleSummary,
  estimatedLocalOptimisationTotalSeconds,
  formatCacheAge,
  formatKernelConfig,
  formatKernelConfigMismatch,
  formatPeakMemory,
  formatParticleResolution,
  formatSampleDispersion,
  formatStopReason,
  formatThroughput,
  formatTuningSeconds,
  intensityBlocksModeLabel,
  isAutoParticleMode,
  isSelectedParticleCandidate,
  particleModeLabel,
  probeBudgetDescription,
  selectTuningEstimate,
  tritonBlockModeLabel,
  tuningSourceLabel,
  tuningSourceTone,
} from '../../tuning';
import { classNames, formatCompact, formatDuration, isActiveStatus } from '../../utils';

function selectedMeasurementCandidate(measurement: TuningMeasurement | null): number | null {
  return measurement ? measurement.candidate : null;
}

function formatBlockSizes(blockSizes: Record<string, number>): string {
  const entries = Object.entries(blockSizes);
  if (entries.length === 0) return '—';
  return entries.map(([name, value]) => `${name}=${value}`).join(', ');
}

function formatCacheSummary(cacheKey: string | null, cacheAgeSeconds: number | null): string {
  if (!cacheKey) return 'No cache entry used';
  return `${cacheKey.length > 20 ? `${cacheKey.slice(0, 20)}…` : cacheKey} · age ${formatCacheAge(cacheAgeSeconds)}`;
}

/**
 * Render the measured particle candidate table with the selected candidate highlighted.
 *
 * Failed probe candidates are listed with their failure reason so OOM or launch
 * errors are visible instead of being silently dropped. Sample counts and MAD/range
 * dispersion expose measurement noise.
 */
function ParticleCandidateTable({ resolution }: { resolution: TuningResolution }) {
  const candidates = resolution.particle.measurements.candidates ?? [];
  if (candidates.length === 0) {
    return (
      <p className="field-hint">
        {isAutoParticleMode(resolution.particle.requested_mode)
          ? 'No particle probe measurements were recorded for this resolution.'
          : 'Manual particle count: no probe measurements are recorded and no population override occurs.'}
      </p>
    );
  }
  const selectedCandidate = selectedMeasurementCandidate(resolution.particle.selected_measurement);
  return (
    <div className="table-scroll">
      <table className="data-table tuning-table" aria-label="Measured particle-count candidates">
        <thead>
          <tr>
            <th>Candidate</th>
            <th>{TUNING_LABELS.throughput}</th>
            <th>Step time</th>
            <th>Estimated local-optimisation time / iteration</th>
            <th>Peak memory</th>
            <th>Samples / dispersion</th>
            <th>Outcome</th>
          </tr>
        </thead>
        <tbody>
          {candidates.map((measurement, index) => {
            const selected = isSelectedParticleCandidate(
              measurement,
              resolution.particle.total_particles,
              selectedCandidate,
            );
            return (
              <tr
                key={`${measurement.candidate}-${index}`}
                className={selected ? 'is-selected' : undefined}
                data-selected={selected ? 'true' : undefined}
              >
                <td className="mono">
                  {formatCompact(measurement.candidate)}
                  {selected && (
                    <>
                      {' '}
                      <Badge tone="primary">Selected</Badge>
                    </>
                  )}
                </td>
                <td className="mono">{measurement.succeeded ? formatThroughput(measurement.throughput) : '—'}</td>
                <td className="mono">{formatTuningSeconds(measurement.step_time_seconds)}</td>
                <td className="mono">{formatTuningSeconds(measurement.predicted_iteration_seconds)}</td>
                <td className="mono">{formatPeakMemory(measurement.peak_memory_bytes)}</td>
                <td className="mono">{formatSampleDispersion(measurement)}</td>
                <td>
                  {measurement.succeeded ? (
                    <Badge tone="success">Measured</Badge>
                  ) : (
                    <span className="tuning-failure">
                      Failed: {measurement.failure_reason ?? 'unknown error'}
                    </span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/**
 * Render resolved particle and CUDA kernel provenance and measurement details
 * for one estimate or snapshot tuning resolution.
 */
export function TuningResolutionDetails({
  resolution,
  warnings: extraWarnings = [],
  onHelpClick,
}: {
  resolution: TuningResolution;
  warnings?: string[];
  onHelpClick?: () => void;
}) {
  const particle = resolution.particle;
  const triton = resolution.triton;
  // Resolution warnings are shown once by the parent panel banner; only explicitly
  // supplied extra warnings are rendered inside the measurement disclosure.
  const warnings = Array.from(new Set(extraWarnings.filter(Boolean)));
  const families = Object.entries(triton.families ?? {});
  const selected = particle.selected_measurement;
  return (
    <div className="tuning-details stack-md">
      <div className="tuning-section">
        <div className="tuning-section-head">
          <h3 className="subhead">Particle population</h3>
          <Badge tone={tuningSourceTone(particle.source)}>{tuningSourceLabel(particle.source)}</Badge>
          <Badge tone="neutral">{particleModeLabel(particle.requested_mode)}</Badge>
        </div>
        {!isAutoParticleMode(particle.requested_mode) && (
          <Banner severity="info" title="Manual particle count">
            No population override occurs in manual mode: {formatParticleResolution(particle)} are used.
          </Banner>
        )}
        <dl className="review-dl tuning-dl">
          <div>
            <dt>Effective particles</dt>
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
            <dt>Requested mode</dt>
            <dd>{particleModeLabel(particle.requested_mode)}</dd>
          </div>
          <div>
            <dt>{TUNING_LABELS.source}</dt>
            <dd>{tuningSourceLabel(particle.source)}</dd>
          </div>
          <div>
            <dt>{TUNING_LABELS.cache}</dt>
            <dd className="mono">{formatCacheSummary(particle.cache_key, particle.cache_age_seconds)}</dd>
          </div>
          {particle.fallback_reason && (
            <div>
              <dt>Fallback reason</dt>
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
              <dt>Probe elapsed</dt>
              <dd className="mono">{formatTuningSeconds(particle.probe_elapsed_seconds)}</dd>
            </div>
          )}
          <div>
            <dt>{TUNING_LABELS.throughput}</dt>
            <dd className="mono">{formatThroughput(particle.predicted_throughput)}</dd>
          </div>
          <div>
            <dt>{TUNING_LABELS.estimatedLoIteration}</dt>
            <dd className="mono">
              {formatTuningSeconds(particle.predicted_iteration_seconds)} (local-optimisation steps × median local step)
            </dd>
          </div>
          <div>
            <dt>{TUNING_LABELS.peakMemory}</dt>
            <dd className="mono">{formatPeakMemory(particle.peak_memory_bytes)}</dd>
          </div>
          {selected && (
            <div>
              <dt>{TUNING_LABELS.sampleDispersion}</dt>
              <dd className="mono">{formatSampleDispersion(selected)}</dd>
            </div>
          )}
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
        <p className="field-hint">
          Candidate measurements: {particle.measurements.count ?? 0} measured ({particle.measurements.succeeded ?? 0}{' '}
          succeeded, {particle.measurements.failed ?? 0} failed).
        </p>
        <ParticleCandidateTable resolution={resolution} />
      </div>

      <div className="tuning-section">
        <div className="tuning-section-head">
          <h3 className="subhead">CUDA kernel block sizes</h3>
          <Badge tone="neutral">{tritonBlockModeLabel(triton.requested_modes.triton_block_mode)}</Badge>
          <Badge tone="neutral">{intensityBlocksModeLabel(triton.requested_modes.intensity_triton_blocks)}</Badge>
        </div>
        <dl className="review-dl tuning-dl">
          <div>
            <dt>Sample block</dt>
            <dd className="mono">{triton.triton_block_s}</dd>
          </div>
          <div>
            <dt>Intensity blocks</dt>
            <dd className="mono">{triton.intensity_blocks.length ? triton.intensity_blocks.join(', ') : '—'}</dd>
          </div>
          <div>
            <dt>Fast trig</dt>
            <dd>{triton.fast_trig ? 'enabled' : 'disabled'}</dd>
          </div>
        </dl>
        {families.length === 0 ? (
          <p className="field-hint">No per-family CUDA kernel provenance was recorded for this resolution.</p>
        ) : (
          <div className="table-scroll">
            <table className="data-table tuning-table" aria-label="Resolved CUDA kernel block sizes by family">
              <thead>
                <tr>
                  <th>Family</th>
                  <th>Blocks</th>
                  <th>Source</th>
                  <th>Selected / predicted step</th>
                  <th>Cache / fallback</th>
                </tr>
              </thead>
              <tbody>
                {families.map(([name, family]) => (
                  <tr key={name}>
                    <td className="mono">{name}</td>
                    <td className="mono">{formatBlockSizes(family.block_sizes)}</td>
                    <td>
                      <Badge tone={tuningSourceTone(family.source)}>{tuningSourceLabel(family.source)}</Badge>
                    </td>
                    <td className="mono">
                      selected step {formatTuningSeconds(family.selected_step_seconds)} · predicted step{' '}
                      {formatTuningSeconds(family.predicted_step_seconds)}
                    </td>
                    <td>
                      <span className="mono">
                        {family.cache_key ? formatCacheSummary(family.cache_key, family.cache_age_seconds) : 'No cache entry'}
                      </span>
                      {family.fallback_reason && (
                        <div className="tuning-failure">Fallback: {family.fallback_reason}</div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {warnings.length > 0 && (
        <Banner severity="warning" title="Tuning warnings & fallbacks">
          <ul className="plain-list">
            {warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </Banner>
      )}

      <p className="field-hint">
        See{' '}
        <Link to="/help/results" onClick={onHelpClick}>
          Help: performance tuning
        </Link>{' '}
        for how automatic population sizing and CUDA kernel blocks are measured, cached and when fallbacks apply.
      </p>
    </div>
  );
}

/** Always-visible summary line for a resolved tuning estimate or snapshot. */
export function TuningPerformanceSummary({
  resolution,
  stale = false,
  totalIterations = null,
  nLoIters = null,
}: {
  resolution: TuningResolution;
  stale?: boolean;
  totalIterations?: number | null;
  nLoIters?: number | null;
}) {
  const particle = resolution.particle;
  const triton = resolution.triton;
  const totalLoSeconds = estimatedLocalOptimisationTotalSeconds(
    particle.predicted_iteration_seconds,
    totalIterations,
  );
  const mismatch = formatKernelConfigMismatch(particle);
  return (
    <div className="tuning-summary-line">
      <div className="tuning-summary-head">
        <span>
          <strong>{formatParticleResolution(particle)}</strong>
        </span>
        <Badge tone={tuningSourceTone(particle.source)}>
          {tuningSourceLabel(particle.source)}
          {particle.source === 'cache' && particle.cache_age_seconds != null
            ? ` · ${formatCacheAge(particle.cache_age_seconds)} old`
            : ''}
        </Badge>
        <Badge tone="neutral">{particleModeLabel(particle.requested_mode)}</Badge>
        {stale && <Badge tone="warning">Stale</Badge>}
      </div>
      <dl className="review-dl tuning-dl">
        <div>
          <dt>{TUNING_LABELS.throughput}</dt>
          <dd className="mono">{formatThroughput(particle.predicted_throughput)}</dd>
        </div>
        <div>
          <dt>{TUNING_LABELS.estimatedLoIteration}</dt>
          <dd className="mono">
            {formatTuningSeconds(particle.predicted_iteration_seconds)}
            {nLoIters != null ? ` (${nLoIters} local-optimisation steps × median local step)` : ' (local-optimisation phase only)'}
          </dd>
        </div>
        <div>
          <dt>{TUNING_LABELS.totalLoTime}</dt>
          <dd className="mono">
            {totalLoSeconds != null && totalIterations != null
              ? `≈ ${formatDuration(totalLoSeconds)} for ${formatCompact(totalIterations)} iterations`
              : '—'}
            {stale ? <span className="muted"> · stale estimate</span> : null}
            <span className="muted"> · local-optimisation phase only; excludes LR search and PSO updates</span>
          </dd>
        </div>
        <div>
          <dt>{TUNING_LABELS.peakMemory}</dt>
          <dd className="mono">{formatPeakMemory(particle.peak_memory_bytes)}</dd>
        </div>
        <div>
          <dt>CUDA kernel blocks</dt>
          <dd className="mono">
            sample block {triton.triton_block_s} · intensity blocks{' '}
            {triton.intensity_blocks.length ? triton.intensity_blocks.join(', ') : '—'} · fast trig{' '}
            {triton.fast_trig ? 'on' : 'off'}
          </dd>
        </div>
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
        {particle.cache_key && (
          <div>
            <dt>{TUNING_LABELS.cache}</dt>
            <dd className="mono">{formatCacheSummary(particle.cache_key, particle.cache_age_seconds)}</dd>
          </div>
        )}
      </dl>
      {mismatch && (
        <Banner severity="warning" title="Probe and run CUDA kernel blocks differ">
          {mismatch}
        </Banner>
      )}
    </div>
  );
}

/**
 * Setup Performance check panel with preflight estimate/recompute actions and the
 * current resolution. It never mutates or saves the draft and never auto-runs.
 */
export function TuningEstimatePanel({
  title = 'Performance check',
  subtitle,
  className,
}: {
  title?: string;
  subtitle?: string;
  className?: string;
}) {
  const {
    draft,
    workspaceId,
    validation,
    tuningEstimate,
    tuningEstimateLoading,
    tuningEstimateError,
    tuningEstimateErrorStatus,
    tuningEstimateIssues,
    estimateTuning,
    cancelTuningEstimate,
    activeRun,
    flushSave,
  } = useApp();
  if (!draft) return null;
  const { response, stale } = selectTuningEstimate(tuningEstimate, workspaceId, draft);
  const settings = draft.settings ?? {};
  const particleMode = settings.pso?.particle_count_mode ?? 'manual';
  const tritonBlockMode = settings.backend?.triton_block_mode ?? 'auto';
  const intensityMode = settings.backend?.intensity_triton_blocks ?? 'auto';
  const autoRequested = isAutoParticleMode(particleMode) || tritonBlockMode === 'auto' || intensityMode === 'auto';
  const issues = validation?.issues ?? [];
  const blockingIssues = issues.filter((issue) => issue.severity === 'error' || issue.requires_ack);
  const validationReady = Boolean(validation?.ready) && blockingIssues.length === 0;
  const tuningIssues: Issue[] = issues.filter((issue) =>
    ['particle_tuning_unsupported', 'triton_auto_fallback'].includes(issue.code),
  );
  const hasAction = typeof estimateTuning === 'function';
  const totalIterations = Number(settings.run?.n_GALLOP_runs ?? 0) * Number(settings.run?.n_GALLOP_iters ?? 0);
  const nLoIters = Number(settings.optimiser?.n_LO_iters ?? 0) || null;
  const effectiveSubtitle =
    subtitle ??
    `Resolves automatic particle count and CUDA kernel block sizes for this structure and device. ${probeBudgetDescription(
      settings,
      stale ? null : response,
    )} It does not launch a run or change the draft.`;
  const resolution = response?.resolution ?? null;
  const warnings = Array.from(
    new Set([...(resolution?.warnings ?? []), ...(response?.warnings ?? [])].filter(Boolean)),
  );
  const baselineParticles = effectiveParticleSummary(settings, resolution, { stale });
  const baselineKernels = effectiveKernelSummary(settings, resolution, { stale });
  const runActive = Boolean(activeRun && isActiveStatus(activeRun.status));
  const otherWorkspaceRun = Boolean(runActive && activeRun?.workspace_id && activeRun.workspace_id !== workspaceId);
  const probingDisabled = !validationReady || tuningEstimateLoading || runActive;
  const conflictError = tuningEstimateErrorStatus === 409;

  return (
    <Card
      className={classNames('tuning-estimate-card', className)}
      title={title}
      subtitle={effectiveSubtitle}
      actions={
        hasAction ? (
          <>
            <Button
              size="sm"
              variant="secondary"
              icon="sparkle"
              loading={tuningEstimateLoading}
              disabled={probingDisabled}
              onClick={() => void estimateTuning(false)}
            >
              Estimate
            </Button>
            <Button
              size="sm"
              variant="ghost"
              icon="refresh"
              disabled={probingDisabled}
              onClick={() => void estimateTuning(true)}
            >
              Recompute ignoring cache
            </Button>
            {tuningEstimateLoading && typeof cancelTuningEstimate === 'function' && (
              <Button
                size="sm"
                variant="ghost"
                icon="stop"
                title="Stop waiting for this estimate. A server-side probe already in flight may finish and fill the cache; a later estimate may wait behind it."
                onClick={() => cancelTuningEstimate()}
              >
                Stop waiting
              </Button>
            )}
          </>
        ) : null
      }
    >
      <div className="tuning-modes">
        <span>
          Particle count: <strong>{particleModeLabel(particleMode)}</strong>
        </span>
        <span>
          CUDA kernel block sizes: <strong>{tritonBlockModeLabel(tritonBlockMode)}</strong>
        </span>
        <span>
          Intensity CUDA kernel blocks: <strong>{intensityBlocksModeLabel(intensityMode)}</strong>
        </span>
      </div>
      {hasAction && (
        <p className="field-hint">
          Estimate reuses cached probe results when available; Recompute ignoring cache forces a fresh measurement.
          Only one performance probe runs at a time. Stop waiting stops waiting for this estimate; a server-side probe
          already in flight may finish and fill the cache, and a later estimate may wait behind it.
          {!validationReady && ' Resolve blocking issues before estimating performance.'}
          {runActive && ' Performance probing is disabled while a run is active or queued anywhere on this host.'}
        </p>
      )}
      {runActive && activeRun && (
        <Banner severity="warning" title="A run is active or queued">
          <strong>{activeRun.name}</strong>
          {otherWorkspaceRun ? ' (in another workspace)' : ''} is {activeRun.status.replace(/_/g, ' ')}. Performance
          probing is disabled so Estimate does not compete with the active run for GPU or CPU resources; wait for it to
          finish or cancel it first.
        </Banner>
      )}
      {!autoRequested && (
        <Banner severity="info" title="Manual tuning requested">
          Manual modes are selected: no probe or population override occurs. Estimate still previews the configured
          particle count and tested CUDA kernel blocks without launching a run.
        </Banner>
      )}
      {autoRequested && !resolution && (
        <p className="field-hint">
          Automatic modes resolve during run preparation unless you run Estimate here. Manual overrides always win, and
          resolved values plus provenance are recorded on the run snapshot.
        </p>
      )}
      {tuningEstimateLoading && (
        <p className="field-hint" role="status">
          Estimating performance for this structure and device…
        </p>
      )}
      {tuningEstimateError && (
        <Banner
          severity={conflictError ? 'warning' : 'danger'}
          title={conflictError ? 'Performance check unavailable' : 'Could not estimate performance'}
        >
          <p>{tuningEstimateError}</p>
          {tuningEstimateIssues.length > 0 && <IssueList issues={tuningEstimateIssues} compact />}
        </Banner>
      )}
      {tuningIssues.length > 0 && (
        <div className="tuning-issues">
          <IssueList issues={tuningIssues} compact />
        </div>
      )}
      {stale && !tuningEstimateLoading && (
        <Banner severity="warning" title="Estimate is stale">
          Performance-relevant settings changed after this estimate. The last result is kept below; select Estimate to
          refresh (cache reused when valid) or Recompute ignoring cache for a fresh probe.
        </Banner>
      )}
      {warnings.length > 0 && (
        <Banner severity="warning" title="Performance tuning warnings">
          <ul className="plain-list">
            {warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </Banner>
      )}
      {resolution ? (
        <>
          <TuningPerformanceSummary
            resolution={resolution}
            stale={stale}
            totalIterations={totalIterations || null}
            nLoIters={nLoIters}
          />
          <details className="tuning-disclosure">
            <summary>How these numbers were measured</summary>
            <TuningResolutionDetails
              resolution={resolution}
              onHelpClick={() => {
                if (typeof flushSave === 'function') void flushSave();
              }}
            />
          </details>
        </>
      ) : (
        !tuningEstimateLoading && (
          <div className="tuning-baseline">
            <dl className="review-dl tuning-dl">
              <div>
                <dt>Particles</dt>
                <dd className="mono">
                  {baselineParticles.text}
                  {baselineParticles.sourceLabel ? ` · ${baselineParticles.sourceLabel}` : ''}
                </dd>
              </div>
              <div>
                <dt>CUDA kernel blocks</dt>
                <dd className="mono">{baselineKernels.text}</dd>
              </div>
            </dl>
            <p className="field-hint">
              No performance estimate has been computed for the current draft. Run Estimate to measure candidate
              throughput and resolve automatic modes before launch; automatic modes otherwise resolve during run
              preparation.
            </p>
          </div>
        )
      )}
    </Card>
  );
}
