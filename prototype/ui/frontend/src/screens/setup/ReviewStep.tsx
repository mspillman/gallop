import { useEffect, useState } from 'react';
import { api } from '../../api';
import { useApp } from '../../state';
import { Badge, Banner, Button, Card, Drawer, IssueList } from '../../components/ui';
import { Icon } from '../../components/Icon';
import type { Issue, RunSnapshot } from '../../types';
import {
  changedSettingsPaths,
  formatBytes,
  formatCompact,
  formatNumber,
  formatValue,
  getPath,
  isActiveStatus,
  issueStepForField,
  roleLabel,
} from '../../utils';
import './review-step.css';

function activeRunDevice(run: RunSnapshot): string {
  const direct = run.device ?? (run.metadata?.device as string | undefined) ?? '';
  return String(direct).trim().toLowerCase();
}

function devicesForRun(run: RunSnapshot): string[] {
  const settings = (run.provenance?.settings?.run ?? {}) as Record<string, any>;
  const division = settings.particle_division;
  if (settings.device === 'multi' && Array.isArray(division) && division.length > 0) {
    return division.map((item: any) => `cuda:${Number(item?.[0] ?? 0)}`);
  }
  const device = activeRunDevice(run);
  return device ? [device] : [];
}

function devicesForDraft(draft: any, planned: Record<string, any>, validation: any): string[] {
  const settings = (draft.settings?.run ?? {}) as Record<string, any>;
  const division = settings.particle_division;
  if (settings.device === 'multi' && Array.isArray(division) && division.length > 0) {
    return division.map((item: any) => `cuda:${Number(item?.[0] ?? 0)}`);
  }
  const device = String(planned.device ?? validation?.backend_preview?.device ?? settings.device ?? '')
    .trim()
    .toLowerCase();
  return device && device !== 'auto' && device !== 'multi' ? [device] : [];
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
  onLaunch: (queue: boolean) => void;
  onSavePreset: () => void;
  launching: 'run' | 'queue' | null;
  launchError: string | null;
  launchIssues: Issue[];
}) {
  const { draft, updateDraft, validation, schema, system, activeRun } = useApp();
  const [diffOpen, setDiffOpen] = useState(false);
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
  const changedPaths = schema ? changedSettingsPaths(schema, draft.settings, schema.defaults) : [];
  const runtime = system;
  const ackIssues = issues.filter((issue) => issue.requires_ack);
  const blocked = !validation?.ready || blockers.length > 0;
  const activeRunMap = new Map<string, RunSnapshot>();
  if (activeRun) activeRunMap.set(activeRun.id, activeRun);
  for (const run of activeRuns) activeRunMap.set(run.id, run);
  const allActiveRuns = Array.from(activeRunMap.values()).filter((run) => isActiveStatus(run.status));
  const requestedDevices = devicesForDraft(draft, planned, validation);
  const conflictPair = allActiveRuns
    .map((run) => ({
      run,
      shared: requestedDevices.filter((device) => devicesForRun(run).includes(device)),
    }))
    .find((entry) => entry.shared.length > 0);
  const conflictingRun = conflictPair?.run;
  const conflictingDevices = conflictPair?.shared ?? [];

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
        subtitle="Everything below is derived from the validated draft and will be snapshotted immutably at launch."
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
        {conflictingRun && (
          <Banner severity="warning" title="A run is already using this device">
            <strong>{conflictingRun.name}</strong> is {conflictingRun.status.replace(/_/g, ' ')} on{' '}
            <span className="mono">{conflictingDevices.join(', ') || activeRunDevice(conflictingRun) || conflictingRun.device}</span>. Launching now
            will share that GPU/device with the active run. Consider <strong>Add to queue</strong> so this run starts
            after it finishes, or choose a different device in Run settings.
          </Banner>
        )}
        {(ackIssues.length > 0 ||
          draft.acknowledgements.includes('gsas_pickle') ||
          draft.files.some((file) => file.kind === 'gsas_gpx_pickle')) && (
          <div className="review-ack">
            {(ackIssues.length > 0
              ? ackIssues
              : [
                  {
                    code: 'gsas_pickle',
                    path: 'files',
                    severity: 'warning' as const,
                    message: 'GSAS-II .gpx is a Python pickle stream and requires explicit trust acknowledgement.',
                  },
                ]
            ).map((issue) => (
              <label key={issue.code} className="checkbox-row">
                <input
                  type="checkbox"
                  checked={Boolean(draft.acknowledgements.includes('gsas_pickle'))}
                  onChange={(event) => {
                    const checked = event.target.checked;
                    updateDraft((next) => {
                      if (checked) {
                        next.acknowledgements = Array.from(new Set([...next.acknowledgements, 'gsas_pickle']));
                      } else {
                        next.acknowledgements = next.acknowledgements.filter((code) => code !== 'gsas_pickle');
                      }
                    });
                  }}
                />
                <span>{issue.message} — I acknowledge this trust notice.</span>
              </label>
            ))}
          </div>
        )}
        {launchError && (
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
            Program <strong>{draft.programme}</strong>. Launch copies these exact files into <code>runs/&lt;id&gt;/inputs</code>{' '}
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
                  {structure.space_group_symbol ?? '—'}{' '}
                  {structure.space_group_number ? <span className="muted">No. {structure.space_group_number}</span> : null}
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
                {planned.n_GALLOP_iters ?? '—'} iterations × {planned.n_LO_iters ?? '—'} LO steps ({planned.optimiser ?? '—'})
              </dd>
            </div>
            <div>
              <dt>Particles</dt>
              <dd>
                {planned.swarms ?? '—'} swarms × {planned.swarm_size ?? '—'} = {formatCompact(planned.total_particles)}{' '}
                total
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
          subtitle="Non-blocking items recorded in provenance and the run log."
        >
          {warnings.length === 0 && infos.length === 0 ? (
            <p className="muted">No warnings for this plan.</p>
          ) : (
            <IssueList
              issues={[...warnings, ...infos]}
              compact
              onIssueClick={(issue) => onEdit(issueStepForField(issue as Issue))}
            />
          )}
          {draft.launch.save_trajectories && (
            <p className="field-hint">
              Trajectory saving is enabled; animation playback in Results is deferred in this prototype and marked in the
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
          {allActiveRuns.length > 0 && (
            <Button
              variant="secondary"
              icon="queue"
              disabled={blocked || launching !== null}
              loading={launching === 'queue'}
              onClick={() => onLaunch(true)}
            >
              Add to queue
            </Button>
          )}
          <Button
            variant="primary"
            size="lg"
            icon="play"
            disabled={blocked || launching !== null}
            loading={launching === 'run'}
            onClick={() => onLaunch(false)}
          >
            Launch run
          </Button>
        </div>
      </div>

      <Drawer
        open={diffOpen}
        onClose={() => setDiffOpen(false)}
        title="Changed from library defaults"
        subtitle="Effective values snapshotted into the run. Unlisted fields match Default.json."
        width={520}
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
                </tr>
              </thead>
              <tbody>
                {changedPaths.map((path) => (
                  <tr key={path}>
                    <td>
                      <strong>{labelFor(path)}</strong>
                      <div className="cell-sub mono">{path}</div>
                    </td>
                    <td className="mono">
                      <strong>{formatValue(getPath(draft.settings, path))}</strong>
                    </td>
                    <td className="mono muted">{formatValue(getPath(schema?.defaults ?? {}, path))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Drawer>
    </div>
  );
}
