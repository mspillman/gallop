import { useState } from 'react';
import { useApp } from '../../state';
import { formatSpaceGroupSetting } from '../../utils';
import { Badge, Button, Card, IssueList, Modal, Spinner } from '../../components/ui';
import { Icon } from '../../components/Icon';
import type { Issue, ValidationResult } from '../../types';
import {
  effectiveKernelSummary,
  effectiveParticleSummary,
  estimatedLocalOptimisationTotalSeconds,
  selectTuningEstimate,
  tuningMasterState,
  tuningMasterStateLabel,
} from '../../tuning';
import {
  allChangedPaths,
  formatCompact,
  formatDuration,
  isActiveStatus,
  issueStepForField,
} from '../../utils';

export function ReadinessRail({
  step,
  validation,
  validating,
  onNavigate,
  onQuickSolve,
  quickSolving,
}: {
  step: string;
  validation: ValidationResult | null;
  validating: boolean;
  onNavigate: (step: 'data' | 'structure' | 'settings' | 'review') => void;
  onQuickSolve: () => void;
  quickSolving: boolean;
}) {
  const { schema, draft, workspaceId, tuningEstimate, activeRun } = useApp();
  const [confirmQuickSolve, setConfirmQuickSolve] = useState(false);
  const issues = validation?.issues ?? [];
  const blockers = issues.filter((issue) => issue.severity === 'error' || issue.requires_ack);
  const warnings = issues.filter((issue) => issue.severity === 'warning' && !issue.requires_ack);
  const railIssues: Issue[] = [...blockers, ...warnings];
  const structure = validation?.structure ?? null;
  const planned = validation?.planned ?? {};
  const isReview = step === 'review';
  const blocked = !validation?.ready || blockers.length > 0;
  const changed =
    draft && schema
      ? allChangedPaths(schema, draft.settings, draft.launch, schema.defaults, schema.launch_defaults)
      : [];
  const estimate = selectTuningEstimate(tuningEstimate, workspaceId, draft);
  const estimateResolution = estimate.response?.resolution ?? null;
  const effectiveResolution = estimate.stale ? null : estimateResolution;
  const particleSummary = effectiveParticleSummary(draft?.settings, estimateResolution, { stale: estimate.stale });
  const kernelSummary = effectiveKernelSummary(draft?.settings, estimateResolution, { stale: estimate.stale });
  const masterState = tuningMasterState(draft?.settings);
  const totalRuns = Number(planned.n_GALLOP_runs ?? draft?.settings.run?.n_GALLOP_runs ?? 0);
  const totalIters = Number(planned.n_GALLOP_iters ?? draft?.settings.run?.n_GALLOP_iters ?? 0);
  const totalIterations = totalRuns * totalIters;
  const totalLoSeconds = effectiveResolution
    ? estimatedLocalOptimisationTotalSeconds(
        effectiveResolution.particle.predicted_iteration_seconds,
        totalIterations || null,
      )
    : null;
  const activeRunBusy = Boolean(activeRun && isActiveStatus(activeRun.status));
  const activeRunInOtherWorkspace = Boolean(activeRun?.workspace_id && activeRun.workspace_id !== workspaceId);

  const handleQuickSolve = () => {
    // Skip review always asks for confirmation, showing effective population, tuning and queue state.
    setConfirmQuickSolve(true);
  };

  return (
    <aside className="readiness-rail" aria-label="Readiness">
      <Card
        title={
          <span className="rail-title">
            Readiness {validating && <Spinner size={14} label="Validating" />}
          </span>
        }
        subtitle="Live checks from server-side validation."
        className="rail-card"
      >
        <div className="rail-checks">
          <div className={`rail-check ${structure ? 'is-ok' : blockers.length ? 'is-blocked' : 'is-pending'}`}>
            <Icon name={structure ? 'check-circle' : blockers.length ? 'alert' : 'clock'} size={16} />
            <div>
              <strong>{structure ? 'Data parsed' : 'Waiting for valid inputs'}</strong>
              <span>
                {structure
                  ? `${formatSpaceGroupSetting(structure).symbol}${formatSpaceGroupSetting(structure).detail ? ` (${formatSpaceGroupSetting(structure).detail})` : ''} · ${structure.program} · ${structure.reflections_selected ?? '—'}/${structure.reflections_available ?? '—'} reflections`
                  : 'Add the required files or acknowledge the trust notice.'}
              </span>
            </div>
          </div>
          <div className={`rail-check ${structure?.fragments?.length ? 'is-ok' : 'is-pending'}`}>
            <Icon name={structure?.fragments?.length ? 'check-circle' : 'clock'} size={16} />
            <div>
              <strong>
                {structure?.fragments?.length
                  ? `${structure.fragments.length} fragment${structure.fragments.length === 1 ? '' : 's'} · ${structure.total_dof ?? '—'} DoF`
                  : 'Fragments not parsed yet'}
              </strong>
              <span>
                {structure?.fragments?.length
                  ? structure.fragments.map((f) => f.filename).join(', ')
                  : 'At least one Z-matrix file is required.'}
              </span>
            </div>
          </div>
          {structure?.h_torsion_conflict && (
            <div className="rail-check is-warn">
              <Icon name="alert" size={16} />
              <div>
                <strong>H-torsion definition detected</strong>
                <span>
                  {structure.effective_ignore_h_atoms
                    ? 'Choose an explicit handling option in Structure.'
                    : 'Hydrogens included for this run (override recorded).'}
                </span>
              </div>
            </div>
          )}
        </div>

        {railIssues.length > 0 && (
          <div className="rail-issues">
            <div className="rail-section-label">
              Issues
              {blockers.length > 0 && <Badge tone="danger">{blockers.length} blocking</Badge>}
              {warnings.length > 0 && <Badge tone="warning">{warnings.length} warning{warnings.length === 1 ? '' : 's'}</Badge>}
            </div>
            <IssueList
              issues={railIssues}
              compact
              onIssueClick={(issue) => onNavigate(issueStepForField(issue as Issue))}
            />
          </div>
        )}

        {draft && (
          <div className="rail-plan">
            <div className="rail-section-label">
              Planned run
              {changed.length > 0 && (
                <Badge tone="primary">{changed.length} changed from default</Badge>
              )}
            </div>
            <dl className="plan-list">
              <div>
                <dt>Plan</dt>
                <dd>
                  {totalRuns || '—'} × {totalIters || '—'} iterations
                  {totalIterations ? ` = ${formatCompact(totalIterations)}` : ''}
                </dd>
              </div>
              <div>
                <dt>Particles</dt>
                <dd>
                  {particleSummary.text}
                  {particleSummary.sourceLabel ? ` · ${particleSummary.sourceLabel}` : ''}
                  {particleSummary.stale ? ' · stale estimate ignored' : ''}
                </dd>
              </div>
              <div>
                <dt>Device / backend</dt>
                <dd className="mono">
                  {planned.device_setting ?? draft.settings.run?.device ?? 'auto'} →{' '}
                  {planned.device ?? validation?.backend_preview?.device ?? '—'} ·{' '}
                  {planned.resolved_backend ?? 'unresolved'}
                </dd>
              </div>
              <div>
                <dt>Performance</dt>
                <dd>
                  {tuningMasterStateLabel(masterState)}
                  {totalLoSeconds != null
                    ? ` · ≈ ${formatDuration(totalLoSeconds)} local-optimisation time`
                    : estimate.stale
                      ? ' · time estimate stale — re-estimate'
                      : ` · CUDA kernel blocks ${kernelSummary.text}`}
                  {estimate.stale && kernelSummary.stale ? ' (previous kernel estimate stale)' : ''}
                </dd>
              </div>
            </dl>
          </div>
        )}

        <div className="rail-actions">
          {!isReview &&
            (blocked ? (
              <p className="rail-hint">
                {blockers.length > 0
                  ? `${blockers.length} blocking issue${blockers.length === 1 ? '' : 's'} remain — launching the current draft run unlocks once they are fixed.`
                  : 'Waiting for a ready draft run before you can launch.'}
              </p>
            ) : (
              <>
                <Button
                  variant="secondary"
                  full
                  icon="play"
                  disabled={blocked || validating}
                  loading={quickSolving}
                  onClick={handleQuickSolve}
                >
                  Skip review &amp; launch…
                </Button>
                <p className="rail-hint">
                  Opens a confirmation showing effective particles, performance tuning and queue status before
                  launching without Review.
                </p>
              </>
            ))}
          <p className="rail-shortcut-hint">
            <kbd>Ctrl</kbd>/<kbd>⌘</kbd> + <kbd>Enter</kbd> launches from any Setup step when the draft run is ready
            (ignored in text fields and open dialogs).
          </p>
        </div>
      </Card>

      <Modal
        open={confirmQuickSolve}
        onClose={() => setConfirmQuickSolve(false)}
        title="Skip review & launch?"
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setConfirmQuickSolve(false)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              icon="play"
              loading={quickSolving}
              onClick={() => {
                setConfirmQuickSolve(false);
                onQuickSolve();
              }}
            >
              Launch run
            </Button>
          </>
        }
      >
        <div className="stack-sm">
          <p>
            {changed.length} setting{changed.length === 1 ? '' : 's'} or launch option
            {changed.length === 1 ? '' : 's'} differ from the packaged defaults.{' '}
            {draft?.files.length
              ? `${draft.files.length} file${draft.files.length === 1 ? '' : 's'} are attached to this draft run. `
              : ''}
            Launching now snapshots the current draft run exactly as it stands and skips Review.
          </p>
          <p>
            <strong>Performance tuning:</strong> {tuningMasterStateLabel(masterState)} · {kernelSummary.text}
            {kernelSummary.stale ? ' (previous kernel estimate stale)' : ''}
          </p>
          <p>
            <strong>Effective particles:</strong> {particleSummary.text}
            {particleSummary.sourceLabel ? ` (${particleSummary.sourceLabel})` : ''}
            {particleSummary.stale ? ' — previous estimate stale, showing current settings' : ''}
          </p>
          <p>
            <strong>Queue:</strong>{' '}
            {activeRunBusy && activeRun
              ? activeRun.status === 'queued'
                ? `a run is already queued (${activeRun.name}${activeRunInOtherWorkspace ? ' in another workspace' : ''}); this run will queue behind it and start automatically when earlier runs finish.`
                : `a run is already active (${activeRun.name}${activeRunInOtherWorkspace ? ' in another workspace' : ''}); this run will queue behind it and start automatically when it finishes.`
              : 'no run is currently active or queued anywhere on this host; launching now starts immediately.'}
          </p>
        </div>
      </Modal>
    </aside>
  );
}
