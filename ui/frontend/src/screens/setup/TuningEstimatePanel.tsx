import { useApp } from '../../state';
import { Badge, Banner, Button, Card, IssueList } from '../../components/ui';
import type { Issue, TuningMeasurement, TuningResolution } from '../../types';
import {
  formatCacheAge,
  formatParticlePopulation,
  formatParticleResolution,
  formatPeakMemory,
  formatThroughput,
  formatTuningSeconds,
  intensityBlocksModeLabel,
  isAutoParticleMode,
  isAutoTritonRequested,
  isCurrentTuningEstimate,
  isSelectedParticleCandidate,
  particleModeLabel,
  tritonBlockModeLabel,
  tuningSourceLabel,
  tuningSourceTone,
} from '../../tuning';
import { classNames, formatCompact } from '../../utils';

const LIMITATION_NOTES = [
  'Automatic particle-count tuning requires a single CUDA device; CPU and multi-GPU runs are blocked by validation and must use Manual mode.',
  'Auto population keeps particles per swarm (swarm_size) fixed and selects the number of swarms (n_swarms) in whole-swarm multiples; it does not change internal step chunking and does not tune multi-GPU splits.',
  'Triton block auto-tuning is the default and measures fused CUDA kernels. On CPU, reference backends or unsupported hardware it falls back to tested defaults with a warning.',
  'Manual particle and Triton values always win: manual modes perform no probe and apply no override.',
];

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
 * errors are visible instead of being silently dropped.
 */
function ParticleCandidateTable({ resolution }: { resolution: TuningResolution }) {
  const candidates = resolution.particle.measurements.candidates ?? [];
  if (candidates.length === 0) {
    return (
      <p className="field-hint">
        {isAutoParticleMode(resolution.particle.requested_mode)
          ? 'No particle probe measurements were recorded for this resolution.'
          : 'Manual particle-count mode: no probe measurements are recorded and no population override occurs.'}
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
            <th>Throughput</th>
            <th>Step time</th>
            <th>Predicted iteration</th>
            <th>Peak memory</th>
            <th>Outcome</th>
          </tr>
        </thead>
        <tbody>
          {candidates.map((measurement, index) => {
            const selected = isSelectedParticleCandidate(
              measurement,
              resolution.particle.selected_particles,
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
 * Render resolved particle and Triton provenance, measurements and warnings
 * for one estimate or snapshot tuning resolution.
 */
export function TuningResolutionDetails({
  resolution,
  warnings: extraWarnings = [],
}: {
  resolution: TuningResolution;
  warnings?: string[];
}) {
  const particle = resolution.particle;
  const triton = resolution.triton;
  const warnings = Array.from(new Set([...(resolution.warnings ?? []), ...extraWarnings].filter(Boolean)));
  const families = Object.entries(triton.families ?? {});
  return (
    <div className="tuning-details stack-md">
      <div className="tuning-section">
        <div className="tuning-section-head">
          <h3 className="subhead">Particle count</h3>
          <Badge tone={tuningSourceTone(particle.source)}>{tuningSourceLabel(particle.source)}</Badge>
          <Badge tone="neutral">{particleModeLabel(particle.requested_mode)}</Badge>
        </div>
        {!isAutoParticleMode(particle.requested_mode) && (
          <Banner severity="info" title="Manual particle count">
            No population override occurs in manual mode:{' '}
            {formatParticlePopulation(
              particle.requested_particles,
              particle.requested_swarm_size,
              particle.requested_n_swarms,
            )}{' '}
            are used.
          </Banner>
        )}
        <dl className="review-dl tuning-dl">
          <div>
            <dt>Requested</dt>
            <dd className="mono">
              {formatParticlePopulation(
                particle.requested_particles,
                particle.requested_swarm_size,
                particle.requested_n_swarms,
              )}
            </dd>
          </div>
          <div>
            <dt>Selected</dt>
            <dd className="mono">
              {formatParticlePopulation(
                particle.selected_particles,
                particle.selected_swarm_size,
                particle.selected_n_swarms,
              )}
            </dd>
          </div>
          <div>
            <dt>Resolution</dt>
            <dd className="mono">{formatParticleResolution(particle)}</dd>
          </div>
          <div>
            <dt>Source</dt>
            <dd>{tuningSourceLabel(particle.source)}</dd>
          </div>
          <div>
            <dt>Cache</dt>
            <dd className="mono">{formatCacheSummary(particle.cache_key, particle.cache_age_seconds)}</dd>
          </div>
          {particle.fallback_reason && (
            <div>
              <dt>Fallback reason</dt>
              <dd>{particle.fallback_reason}</dd>
            </div>
          )}
          <div>
            <dt>Predicted iteration time</dt>
            <dd className="mono">{formatTuningSeconds(particle.predicted_iteration_seconds)}</dd>
          </div>
          <div>
            <dt>Predicted throughput</dt>
            <dd className="mono">{formatThroughput(particle.predicted_throughput)}</dd>
          </div>
          <div>
            <dt>Peak memory</dt>
            <dd className="mono">{formatPeakMemory(particle.peak_memory_bytes)}</dd>
          </div>
        </dl>
        <p className="field-hint">
          Candidate measurements: {particle.measurements.count ?? 0} measured ({particle.measurements.succeeded ?? 0}{' '}
          succeeded, {particle.measurements.failed ?? 0} failed).
        </p>
        <ParticleCandidateTable resolution={resolution} />
      </div>

      <div className="tuning-section">
        <div className="tuning-section-head">
          <h3 className="subhead">Triton block sizes</h3>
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
          <p className="field-hint">No per-family Triton provenance was recorded for this resolution.</p>
        ) : (
          <div className="table-scroll">
            <table className="data-table tuning-table" aria-label="Resolved Triton block sizes by family">
              <thead>
                <tr>
                  <th>Family</th>
                  <th>Blocks</th>
                  <th>Source</th>
                  <th>Selected timings</th>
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
                      step {formatTuningSeconds(family.selected_step_seconds ?? family.predicted_step_seconds)} ·
                      iteration {formatTuningSeconds(family.predicted_iteration_seconds)}
                      {family.predicted_throughput != null
                        ? ` · ${formatThroughput(family.predicted_throughput)}`
                        : ''}
                    </td>
                    <td>
                      <span className="mono">{family.cache_key ? formatCacheSummary(family.cache_key, family.cache_age_seconds) : 'No cache entry'}</span>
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

      <div className="tuning-limits">
        <h3 className="subhead">Limitations & manual override</h3>
        <ul className="plain-list">
          {LIMITATION_NOTES.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}

/**
 * Setup tuning panel with preflight estimate/recompute actions and the current
 * resolution details. It never mutates or saves the draft.
 */
export function TuningEstimatePanel({
  title = 'Throughput & Triton estimate',
  subtitle = 'Preflight resolution of auto particle count and Triton block modes. Estimating does not launch a run or change the draft.',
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
    tuningEstimateIssues,
    estimateTuning,
  } = useApp();
  if (!draft) return null;
  const current = isCurrentTuningEstimate(tuningEstimate, workspaceId, draft);
  const stale = Boolean(tuningEstimate) && !current;
  const response = current ? tuningEstimate.response : null;
  const settings = draft.settings ?? {};
  const particleMode = settings.pso?.particle_count_mode ?? 'manual';
  const tritonBlockMode = settings.backend?.triton_block_mode ?? 'auto';
  const intensityMode = settings.backend?.intensity_triton_blocks ?? 'auto';
  const autoRequested = isAutoParticleMode(particleMode) || isAutoTritonRequested(tritonBlockMode, intensityMode);
  const tuningIssues: Issue[] = (validation?.issues ?? []).filter((issue) =>
    ['particle_tuning_unsupported', 'triton_auto_fallback'].includes(issue.code),
  );
  const hasAction = typeof estimateTuning === 'function';

  return (
    <Card
      className={classNames('tuning-estimate-card', className)}
      title={title}
      subtitle={subtitle}
      actions={
        hasAction ? (
          <>
            <Button
              size="sm"
              variant="secondary"
              icon="sparkle"
              loading={tuningEstimateLoading}
              onClick={() => void estimateTuning(false)}
            >
              Estimate throughput
            </Button>
            <Button
              size="sm"
              variant="ghost"
              icon="refresh"
              disabled={tuningEstimateLoading}
              onClick={() => void estimateTuning(true)}
            >
              Recompute
            </Button>
          </>
        ) : null
      }
    >
      <div className="tuning-modes">
        <span>
          Particle count: <strong>{particleModeLabel(particleMode)}</strong>
        </span>
        <span>
          Triton sample blocks: <strong>{tritonBlockModeLabel(tritonBlockMode)}</strong>
        </span>
        <span>
          Intensity blocks: <strong>{intensityBlocksModeLabel(intensityMode)}</strong>
        </span>
      </div>
      {!autoRequested && (
        <Banner severity="info" title="Manual tuning requested">
          Manual modes are selected: no probe or population override occurs. Use the buttons above to preview the
          resolved defaults without launching a run.
        </Banner>
      )}
      {autoRequested && (
        <p className="field-hint">
          Automatic modes resolve before timed iterations during run preparation, using the prepared structure and
          resolved device. Manual overrides always win, and resolved concrete values plus provenance are recorded on the
          run snapshot.
        </p>
      )}
      {tuningEstimateLoading && (
        <p className="field-hint" role="status">
          Estimating throughput for this structure and device…
        </p>
      )}
      {tuningEstimateError && (
        <Banner severity="danger" title="Could not estimate tuning">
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
        <Banner severity="info" title="Estimate is from an earlier draft">
          The draft settings or workspace changed after the last estimate. Run Estimate throughput again to refresh the
          resolution shown below.
        </Banner>
      )}
      {response ? (
        <TuningResolutionDetails resolution={response.resolution} warnings={response.warnings} />
      ) : (
        !tuningEstimateLoading && (
          <p className="field-hint">
            No estimate has been computed for the current draft. Run Estimate throughput for the measured curve and
            provenance; automatic modes otherwise resolve during run preparation and are recorded in provenance.
          </p>
        )
      )}
    </Card>
  );
}
