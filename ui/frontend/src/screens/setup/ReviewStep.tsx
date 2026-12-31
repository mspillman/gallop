import { useEffect, useState } from 'react';
import { api } from '../../api';
import { useApp } from '../../state';
import { formatSpaceGroupSetting } from '../../utils';
import { Badge, Banner, Button, Card, Drawer, IssueList } from '../../components/ui';
import { Icon } from '../../components/Icon';
import type { Issue, RunSnapshot, SettingsFieldMeta } from '../../types';
import { TuningEstimatePanel } from './TuningEstimatePanel';
import {
  effectiveKernelSummary,
  effectiveParticleSummary,
  estimatedLocalOptimisationTotalSeconds,
  formatTuningSeconds,
  isAutoParticleMode,
  isTuningIssue,
  selectTuningEstimate,
  tuningMasterState,
  tuningMasterStateLabel,
} from '../../tuning';
import {
  LAUNCH_OPTION_LABELS,
  LAUNCH_OPTION_LEVELS,
  allChangedPaths,
  detailLevelRank,
  formatBytes,
  formatCompact,
  formatDuration,
  formatNumber,
  formatValue,
  getPath,
  isActiveStatus,
  gsasGpxFiles,
  isGsasPickleAcknowledged,
  issueStepForField,
  readStoredDetailLevel,
  roleLabel,
  setGsasPickleAcknowledgement,
} from '../../utils';
import './review-step.css';

function autoTuningPending(resolution: unknown, settings: Record<string, any>): boolean {
  if (resolution) return false;
  const modes = settings.backend ?? {};
  return (
    isAutoParticleMode(settings.pso?.particle_count_mode ?? 'manual') ||
    modes.triton_block_mode === 'auto' ||
    modes.intensity_triton_blocks === 'auto'
  );
}

export function ReviewStep({
  onEdit,
  onBack,
  onLaunch,
  onSavePreset,
  launching,
  launchError,
  launchIssues,
}: {
  onEdit: (step: 'data' | 'structure' | 'settings' | 'review') => void;
  onBack: () => void;
  onLaunch: () => void;
  onSavePreset: () => void;
  launching: boolean;
  launchError: string | null;
  launchIssues: Issue[];
}) {
  const { draft, updateDraft, validation, schema, system, activeRun, workspaceId, tuningEstimate } = useApp();
  const [diffOpen, setDiffOpen] = useState(false);
  const [tuningDetailsOpen, setTuningDetailsOpen] = useState(false);
  const [activeRuns, setActiveRuns] = useState<RunSnapshot[]>([]);
  useEffect(() => {
    let cancelled = false;
    api
      .listRuns({ status: 'active' })
      .then((runs) => {
        if (!cancelled) setActiveRuns(runs);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [activeRun?.id, activeRun?.status]);
  if (!draft) return null;
  const structure = validation?.structure ?? null;
  const planned = validation?.planned ?? {};
  const issues = validation?.issues ?? [];
  const blockers = issues.filter((issue) => issue.severity === 'error' || issue.requires_ack);
  const warnings = issues.filter((issue) => issue.severity === 'warning' && !issue.requires_ack);
  const infos = issues.filter((issue) => issue.severity === 'info');
  const changedPaths = allChangedPaths(
    schema,
    draft.settings,
    draft.launch,
    schema?.defaults ?? {},
    schema?.launch_defaults,
  );
  const runtime = system;
  const detailLevel = readStoredDetailLevel();
  const fieldMap = new Map<string, SettingsFieldMeta>();
  for (const section of schema?.sections ?? []) {
    for (const field of section.fields) fieldMap.set(field.path, field);
  }
  const estimate = selectTuningEstimate(tuningEstimate, workspaceId, draft);
  const estimateResolution = estimate.response?.resolution ?? null;
  const effectiveResolution = estimate.stale ? null : estimateResolution;
  const particleSummary = effectiveParticleSummary(draft.settings, estimateResolution, { stale: estimate.stale });
  const kernelSummary = effectiveKernelSummary(draft.settings, estimateResolution, { stale: estimate.stale });
  const masterState = tuningMasterState(draft.settings);
  const tuningIssues = issues.filter(isTuningIssue);
  const genericWarnings = warnings.filter((issue) => !isTuningIssue(issue));
  const genericInfos = infos.filter((issue) => !isTuningIssue(issue));
  const totalIterations =
    Number(planned.total_iterations ?? 0) ||
    Number(draft.settings.run?.n_GALLOP_runs ?? 0) * Number(draft.settings.run?.n_GALLOP_iters ?? 0);
  const totalLoSeconds = effectiveResolution
    ? estimatedLocalOptimisationTotalSeconds(
        effectiveResolution.particle.predicted_iteration_seconds,
        totalIterations || null,
      )
    : null;
  const staleLoTime = Boolean(
    estimate.stale && estimateResolution?.particle.predicted_iteration_seconds != null,
  );
  const tuningWarnings = Array.from(
    new Set(
      (estimate.stale
        ? []
        : [...(estimateResolution?.warnings ?? []), ...(estimate.response?.warnings ?? [])]
      ).filter(Boolean),
    ),
  );
  const ackIssues = issues.filter((issue) => issue.requires_ack);
  const blocked = !validation?.ready || blockers.length > 0;
  const activeRunMap = new Map<string, RunSnapshot>();
  if (activeRun) activeRunMap.set(activeRun.id, activeRun);
  for (const run of activeRuns) activeRunMap.set(run.id, run);
  const allActiveRuns = Array.from(activeRunMap.values()).filter((run) => isActiveStatus(run.status));
  const queuedBehindRun = allActiveRuns.find((run) => run.status !== 'queued') ?? allActiveRuns[0] ?? null;
  const gpxFiles = gsasGpxFiles(draft.files);
  const trustAcknowledged = isGsasPickleAcknowledged(draft.acknowledgements, gpxFiles);

  const labelFor = (path: string): string => {
    for (const section of schema?.sections ?? []) {
      const field = section.fields.find((item) => item.path === path);
      if (field) return field.label;
    }
    return path;
  };

  return (
    <div className="step-content review-step">
      <Card
        className="review-card review-status-card"
        title="Review & launch"
        subtitle="Everything below is derived from the validated draft run and will be snapshotted immutably at launch."
        actions={
          <Button variant="ghost" size="sm" icon="sliders" onClick={() => setDiffOpen(true)}>
            View changed settings ({changedPaths.length})
          </Button>
        }
      >
        {blocked ? (
          <Banner severity="danger" title="Blocking issues must be resolved before launch">
            <p>Launch is disabled until each blocking item below is fixed. Select an issue to jump to its step.</p>
            <IssueList issues={blockers} onIssueClick={(issue) => onEdit(issueStepForField(issue as Issue))} compact />
          </Banner>
        ) : (
          <Banner severity="success" title="Ready to launch">
            No blocking issues. Inputs, structure, effective settings and backend resolution are consistent for this
            host.
          </Banner>
        )}
        {queuedBehindRun && (
          <Banner severity="warning" title="A run is already active">
            <strong>{queuedBehindRun.name}</strong> is {queuedBehindRun.status.replace(/_/g, ' ')}. One compute worker
            runs at a time, so launching now queues this run behind the active run; it starts automatically when the
            active run finishes.
          </Banner>
        )}
        {(ackIssues.length > 0 || gpxFiles.length > 0) && (
          <div className="review-ack">
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={trustAcknowledged}
                onChange={(event) => {
                  const checked = event.target.checked;
                  updateDraft((next) => {
                    next.acknowledgements = setGsasPickleAcknowledgement(
                      next.acknowledgements,
                      next.files,
                      checked,
                    );
                  });
                }}
              />
              <span>
                {ackIssues[0]?.message ??
                  'GSAS-II .gpx is a Python pickle stream and requires explicit trust acknowledgement.'}{' '}
                {gpxFiles.length > 0 && (
                  <>
                    Files: {gpxFiles.map((file) => file.original_name).join(', ')}.{' '}
                  </>
                )}
                I acknowledge this trust notice for {gpxFiles.length === 1 ? 'this file' : 'these files'}.
              </span>
            </label>
          </div>
        )}        {launchError && (
          <Banner severity="danger" title="Launch failed">
            <div className="stack-sm">
              <span>{launchError}</span>
              {launchIssues.length > 0 && (
                <IssueList issues={launchIssues} compact onIssueClick={(issue) => onEdit(issueStepForField(issue as Issue))} />
              )}
            </div>
          </Banner>
        )}
      </Card>

      <Card
        className="review-card review-run-strip"
        title="How this will run"
        subtitle="Effective population, hardware and estimated local-optimisation time for this draft."
        actions={
          <Button variant="ghost" size="sm" icon="sliders" onClick={() => setTuningDetailsOpen(true)}>
            Details
          </Button>
        }
      >
        <div className="run-strip-chips" aria-label="How this will run summary">
          <Badge tone="neutral">
            {planned.n_GALLOP_runs ?? draft.settings.run?.n_GALLOP_runs ?? '—'} run
            {Number(planned.n_GALLOP_runs ?? draft.settings.run?.n_GALLOP_runs ?? 1) === 1 ? '' : 's'} ×{' '}
            {planned.n_GALLOP_iters ?? draft.settings.run?.n_GALLOP_iters ?? '—'} iterations
            {totalIterations ? ` = ${formatCompact(totalIterations)} iterations` : ''}
          </Badge>
          <Badge tone="neutral">
            Particles: {particleSummary.text}
          </Badge>
          {particleSummary.sourceLabel && <Badge tone="primary">{particleSummary.sourceLabel}</Badge>}
          {particleSummary.stale && (
            <Badge tone="warning" title="A previous estimate is stale; showing current settings instead">
              Stale estimate
            </Badge>
          )}
          <Badge tone="neutral">
            Device: {planned.device ?? validation?.backend_preview?.device ?? draft.settings.run?.device ?? 'auto'} ·{' '}
            {planned.resolved_backend ?? validation?.backend_preview?.resolved ?? 'unresolved'}
          </Badge>
          <Badge tone={masterState === 'auto' ? 'primary' : masterState === 'custom' ? 'warning' : 'neutral'}>
            Performance tuning: {tuningMasterStateLabel(masterState)}
          </Badge>
          <Badge tone="neutral">
            CUDA kernel blocks: {kernelSummary.text}
          </Badge>
          {kernelSummary.stale && <Badge tone="warning">Stale kernel estimate</Badge>}
          <Badge tone={totalLoSeconds != null ? 'primary' : staleLoTime ? 'warning' : 'neutral'}>
            {totalLoSeconds != null
              ? `Estimated local-optimisation time ≈ ${formatDuration(totalLoSeconds)} (local phase)`
              : staleLoTime
                ? 'Total LO-time estimate is stale — re-estimate'
                : 'No performance estimate yet'}
          </Badge>
        </div>
        {effectiveResolution && (
          <p className="field-hint">
            {formatTuningSeconds(effectiveResolution.particle.predicted_iteration_seconds)} estimated local-optimisation
            time per iteration (local-optimisation steps × median local step). Total estimate covers the local-optimisation phase
            only and excludes learning-rate search and PSO updates.
          </p>
        )}
        {estimate.stale && (
          <p className="field-hint">
            The previous performance estimate is stale; shared summaries show current settings instead. Open Details to
            see the stale result with its stale marker, or re-estimate to refresh it.
          </p>
        )}
        {autoTuningPending(effectiveResolution, draft.settings) && (
          <p className="field-hint">
            Automatic particle count and CUDA kernel block sizes resolve during run preparation unless estimated
            above. Open Details to estimate now (cached probes are reused).
          </p>
        )}
        {tuningIssues.length > 0 && <IssueList issues={tuningIssues} compact />}
        {tuningWarnings.length > 0 && (
          <ul className="plain-list tuning-warning-list">
            {tuningWarnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        )}
      </Card>

      <div className="review-grid">
        <Card
          className="review-card"
          title="Inputs & provenance"
          subtitle={draft.example_id ? `Loaded from packaged example ${draft.example_id}.` : 'Workspace uploads; copied into the run snapshot at launch.'}
          actions={
            <Button variant="ghost" size="sm" icon="refresh" onClick={() => onEdit('data')}>
              Edit
            </Button>
          }
        >
          {draft.files.length === 0 ? (
            <p className="muted">No files selected.</p>
          ) : (
            <ul className="review-file-list">
              {draft.files.map((file) => (
                <li key={file.file_id}>
                  <div>
                    <span className="mono">{file.original_name}</span>
                    <Badge tone="neutral">{roleLabel(file.role)}</Badge>
                  </div>
                  <div className="review-file-meta">
                    <span>{formatBytes(file.size)}</span>
                    <span className="mono" title={file.sha256}>
                      sha256 {file.sha256.slice(0, 16)}…
                    </span>
                    <Badge tone={file.source === 'example' ? 'teal' : 'neutral'}>{file.source}</Badge>
                  </div>
                </li>
              ))}
            </ul>
          )}
          <p className="field-hint">
            Program <strong>{draft.program}</strong>. Launch copies these exact files into <code>runs/&lt;id&gt;/inputs</code>{' '}
            with hashes in the manifest; later edits never change what ran.
          </p>
        </Card>

        <Card
          className="review-card"
          title="Structure snapshot"
          subtitle="Parse-only preview from the same IO/core parsers used by Runner."
          actions={
            <Button variant="ghost" size="sm" icon="refresh" onClick={() => onEdit('structure')}>
              Edit
            </Button>
          }
        >
          {structure ? (
            <dl className="review-dl">
              <div>
                <dt>Name / slug</dt>
                <dd>
                  {structure.name} <span className="mono muted">({structure.slug})</span>
                </dd>
              </div>
              <div>
                <dt>Space group</dt>
                <dd>
                  {formatSpaceGroupSetting(structure).symbol}{' '}
                  {formatSpaceGroupSetting(structure).detail ? (
                    <span className="muted">{formatSpaceGroupSetting(structure).detail}</span>
                  ) : null}
                </dd>
              </div>
              {structure.cell && (
                <div>
                  <dt>Unit cell</dt>
                  <dd className="mono">
                    {formatNumber(structure.cell.a, 3)}, {formatNumber(structure.cell.b, 3)},{' '}
                    {formatNumber(structure.cell.c, 3)} Å · {formatNumber(structure.cell.alpha, 2)}°,{' '}
                    {formatNumber(structure.cell.beta, 2)}°, {formatNumber(structure.cell.gamma, 2)}°
                  </dd>
                </div>
              )}
              <div>
                <dt>Reflections / resolution</dt>
                <dd>
                  {structure.reflections_selected ?? '—'} / {structure.reflections_available ?? '—'} ·{' '}
                  {structure.resolution != null ? `${formatNumber(structure.resolution, 3)} Å` : '—'}
                </dd>
              </div>
              <div>
                <dt>Fragments / DoF</dt>
                <dd>
                  {structure.fragments.length} fragment{structure.fragments.length === 1 ? '' : 's'} ·{' '}
                  {structure.total_dof ?? '—'} displayed DoF (external {structure.total_external_dof ?? '—'}, internal{' '}
                  {structure.total_internal_dof ?? '—'})
                </dd>
              </div>
              <div>
                <dt>H handling</dt>
                <dd>
                  {structure.effective_ignore_h_atoms ? 'Hydrogens removed' : 'Hydrogens included'}
                  {planned.restraints && (planned.restraints.total ?? 0) > 0 && (
                    <> · {planned.restraints.total} restraint(s) ({planned.restraints.weight_type})</>
                  )}
                </dd>
              </div>
            </dl>
          ) : (
            <p className="muted">No structure summary available — resolve blocking issues first.</p>
          )}
        </Card>

        <Card
          className="review-card"
          title="Effective run plan"
          subtitle={
            draft.preset_id
              ? `Preset base: ${draft.preset_id} · ${changedPaths.length} field(s) changed from default.`
              : `${changedPaths.length} field(s) changed from library defaults.`
          }
          actions={
            <Button variant="ghost" size="sm" icon="sliders" onClick={() => onEdit('settings')}>
              Edit
            </Button>
          }
        >
          <dl className="review-dl">
            <div>
              <dt>Independent runs</dt>
              <dd>
                {planned.n_GALLOP_runs ?? '—'} independent run{Number(planned.n_GALLOP_runs) === 1 ? '' : 's'} ×{' '}
                {planned.n_GALLOP_iters ?? '—'} iterations × {planned.n_LO_iters ?? '—'} local-optimisation steps (
                {planned.optimiser ?? '—'})
              </dd>
            </div>
            <div>
              <dt>Particles</dt>
              <dd>
                {particleSummary.text}
                {particleSummary.sourceLabel ? (
                  <>
                    {' '}
                    <Badge tone="primary">{particleSummary.sourceLabel}</Badge>
                  </>
                ) : null}
                {particleSummary.stale && (
                  <>
                    {' '}
                    <Badge tone="warning">Stale estimate</Badge>
                  </>
                )}
              </dd>
            </div>
            <div>
              <dt>Learning rate</dt>
              <dd>
                {planned.find_lr
                  ? `Automatic search · auto mult ${planned.find_lr_auto_mult ? 'on' : 'off'} · schedule ${planned.schedule}`
                  : `Manual lr ${formatCompact(planned.lr)} · schedule ${planned.schedule}`}
              </dd>
            </div>
            <div>
              <dt>Seed</dt>
              <dd className="mono">
                {planned.seed ?? '—'}
                {planned.seed === -1 ? ' (randomise)' : ' (seeded; CUDA may be non-deterministic)'}
              </dd>
            </div>
            <div>
              <dt>Reflections</dt>
              <dd>
                {planned.reflections_selected ?? '—'} / {planned.reflections_available ?? '—'} ·{' '}
                {planned.reflection_percentage ?? draft.settings.calculation?.reflection_percentage ?? '—'}% reflections ·
                correlation cutoff {draft.settings.calculation?.percentage_cutoff ?? '—'} · DW{' '}
                {draft.settings.calculation?.include_dw_factors ? 'included' : 'excluded'}
              </dd>
            </div>
          </dl>
        </Card>

        <Card
          className="review-card review-hardware-card"
          title="Hardware & resolved backend"
          subtitle="Requested execution mapped onto this host's capabilities."
          actions={
            <Button variant="ghost" size="sm" icon="refresh" onClick={() => onEdit('settings')}>
              Edit
            </Button>
          }
        >
          <dl className="review-dl">
            <div>
              <dt>Device setting</dt>
              <dd className="mono">{planned.device_setting ?? draft.settings.run?.device ?? 'auto'}</dd>
            </div>
            <div>
              <dt>Resolved device</dt>
              <dd className="mono">{planned.device ?? validation?.backend_preview?.device ?? '—'}</dd>
            </div>
            <div>
              <dt>Resolved backend</dt>
              <dd className="mono">{planned.resolved_backend ?? '—'}</dd>
            </div>
            <div>
              <dt>Host</dt>
              <dd>
                {runtime?.cuda_available
                  ? runtime.devices
                      .filter((d) => d.available)
                      .map((d) => d.name)
                      .join(', ')
                  : 'CPU-only mode'}
                {runtime && ` · Torch ${runtime.runtime.torch} · Triton ${runtime.triton.available ? runtime.triton.version : 'absent'}`}
              </dd>
            </div>
          </dl>
          {validation?.backend_preview?.notes?.map((note) => (
            <p key={note} className="field-hint">
              {note}
            </p>
          ))}
          {draft.settings.run?.device === 'multi' && (
            <Banner severity="info" title="Multi-GPU progress is aggregate">
              Per-device local progress is not streamed in multi-GPU mode. Results and provenance record the device
              split and resolved backend.
            </Banner>
          )}
        </Card>

        <Card
          title="Planned outputs"
          subtitle="Artifacts written under the run folder and downloadable over HTTP."
          className="review-card review-outputs"
        >
          <ul className="output-list">
            {(planned.outputs ?? []).map((item: string) => (
              <li key={item}>
                <Icon name="check" size={14} /> {item}
              </li>
            ))}
          </ul>
          <p className="field-hint">
            The archive includes per-iteration CIFs, best CIF, settings/request snapshots, manifest, log and downsampled
            series. No files are written to the server process CWD.
          </p>
        </Card>

        <Card
          className="review-card"
          title="Warnings & notes"
          subtitle="Non-blocking items reported by validation for this plan."
        >
          {genericWarnings.length === 0 && genericInfos.length === 0 ? (
            <p className="muted">No warnings for this plan.</p>
          ) : (
            <IssueList
              issues={[...genericWarnings, ...genericInfos]}
              compact
              onIssueClick={(issue) => onEdit(issueStepForField(issue as Issue))}
            />
          )}
          {tuningIssues.length > 0 && (
            <p className="field-hint">
              Performance-tuning notes are shown once in “How this will run” above and in the performance details.
            </p>
          )}
          {draft.launch.save_trajectories && (
            <p className="field-hint">
              Trajectory saving is enabled; animation playback in Results is not yet available and marked in the
              outputs plan.
            </p>
          )}
        </Card>
      </div>

      <div className="review-actions">
        <div className="row-gap-sm">
          <Button variant="secondary" icon="arrow-left" onClick={onBack}>
            Back to settings
          </Button>
          <Button variant="ghost" icon="plus" onClick={onSavePreset}>
            Save as preset
          </Button>
        </div>
        <div className="row-gap-sm">
          <Button
            variant="primary"
            size="lg"
            icon="play"
            disabled={blocked || launching}
            loading={launching}
            onClick={() => onLaunch()}
          >
            Launch run
          </Button>
        </div>
      </div>

      <Drawer
        open={tuningDetailsOpen}
        onClose={() => setTuningDetailsOpen(false)}
        title="Performance tuning details"
        subtitle="Modes, resolved values, provenance and candidate measurements. Estimating never launches a run or changes the draft."
        width={720}
      >
        <TuningEstimatePanel
          className="tuning-drawer-panel"
          title="Performance check"
          subtitle="Resolves automatic particle count and CUDA kernel block sizes for this structure and device. Particle probing is bounded by the configured budget; CUDA kernel block tuning may additionally probe and cache on first use with separate per-family budgets. Does not launch a run, change the draft, or run automatically."
        />
      </Drawer>

      <Drawer
        open={diffOpen}
        onClose={() => setDiffOpen(false)}
        title="Changed from library defaults"
        subtitle="Effective values snapshotted into the run, including launch options. Unlisted fields match Default.json."
        width={560}
      >
        {changedPaths.length === 0 ? (
          <Banner severity="info" title="No differences">
            Every setting still matches the packaged Default.json.
          </Banner>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Field</th>
                  <th>Effective</th>
                  <th>Default</th>
                  <th>Scope</th>
                </tr>
              </thead>
              <tbody>
                {changedPaths.map((path) => {
                  const launchKey = path.startsWith('launch.') ? path.slice('launch.'.length) : null;
                  const meta = fieldMap.get(path);
                  const level = launchKey
                    ? LAUNCH_OPTION_LEVELS[launchKey] ?? 'standard'
                    : meta?.level ?? 'standard';
                  const hidden = detailLevelRank(level) > detailLevelRank(detailLevel);
                  const effectiveValue = launchKey
                    ? (draft.launch as Record<string, any>)[launchKey]
                    : getPath(draft.settings, path);
                  const defaultValue = launchKey
                    ? (schema?.launch_defaults as Record<string, any> | undefined)?.[launchKey]
                    : getPath(schema?.defaults ?? {}, path);
                  const label = launchKey ? LAUNCH_OPTION_LABELS[launchKey] ?? launchKey : labelFor(path);
                  return (
                    <tr key={path}>
                      <td>
                        <strong>{label}</strong>
                        <div className="cell-sub mono">{path}</div>
                        {hidden && (
                          <Badge tone="neutral" title={`Visible at ${level} detail`}>
                            Hidden at {detailLevel}
                          </Badge>
                        )}
                      </td>
                      <td className="mono">
                        <strong>{formatValue(effectiveValue)}</strong>
                      </td>
                      <td className="mono muted">{formatValue(defaultValue)}</td>
                      <td>
                        <Badge tone={launchKey ? 'teal' : 'neutral'}>
                          {launchKey ? 'Launch option' : level === 'standard' ? 'Setting' : `${level} field`}
                        </Badge>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Drawer>
    </div>
  );
}
