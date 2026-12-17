import { useApp } from '../../state';
import { Badge, Banner, Button, Card, IssueList, Spinner } from '../../components/ui';
import { Icon } from '../../components/Icon';
import type { Issue, ValidationResult } from '../../types';
import { changedSettingsPaths, formatCompact, issueStepForField } from '../../utils';

export function ReadinessRail({
  step,
  validation,
  validating,
  onNavigate,
  onContinue,
  onLaunch,
  launching,
  launchError,
  launchIssues,
}: {
  step: string;
  validation: ValidationResult | null;
  validating: boolean;
  onNavigate: (step: 'data' | 'structure' | 'settings' | 'review') => void;
  onContinue: () => void;
  onLaunch: (queue: boolean) => void;
  launching: 'run' | 'queue' | null;
  launchError: string | null;
  launchIssues: Issue[];
}) {
  const { schema, draft, system } = useApp();
  const issues = validation?.issues ?? [];
  const blockers = issues.filter((issue) => issue.severity === 'error' || issue.requires_ack);
  const warnings = issues.filter((issue) => issue.severity === 'warning' && !issue.requires_ack);
  const structure = validation?.structure ?? null;
  const planned = validation?.planned ?? {};
  const changed = draft && schema ? changedSettingsPaths(schema, draft.settings, schema.defaults) : [];
  const backendNotes = validation?.backend_preview?.notes ?? [];
  const isReview = step === 'review';
  const blocked = !validation?.ready || blockers.length > 0;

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
                  ? `${structure.space_group_symbol ?? 'space group'} · ${structure.programme} · ${structure.reflections_selected ?? '—'}/${structure.reflections_available ?? '—'} reflections`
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

        {issues.length > 0 && (
          <div className="rail-issues">
            <div className="rail-section-label">
              Issues
              {blockers.length > 0 && <Badge tone="danger">{blockers.length} blocking</Badge>}
              {warnings.length > 0 && <Badge tone="warning">{warnings.length} warning{warnings.length === 1 ? '' : 's'}</Badge>}
            </div>
            <IssueList
              issues={issues}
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
                  {planned.n_GALLOP_runs ?? draft.settings.run?.n_GALLOP_runs ?? '—'} ×{' '}
                  {planned.n_GALLOP_iters ?? draft.settings.run?.n_GALLOP_iters ?? '—'} iterations ·{' '}
                  {planned.n_LO_iters ?? '—'} LO steps
                </dd>
              </div>
              <div>
                <dt>Particles</dt>
                <dd>
                  {planned.swarms ?? '—'} swarms × {planned.swarm_size ?? '—'} ={' '}
                  {formatCompact(planned.total_particles)}
                </dd>
              </div>
              <div>
                <dt>Optimiser</dt>
                <dd>
                  {planned.optimiser ?? '—'} ·{' '}
                  {planned.find_lr
                    ? 'learning-rate search'
                    : `manual lr ${planned.lr != null ? formatCompact(planned.lr) : '—'}`}
                </dd>
              </div>
              <div>
                <dt>Reflections</dt>
                <dd>
                  {planned.reflections_selected ?? '—'} / {planned.reflections_available ?? '—'} (
                  {planned.reflection_percentage ?? draft.settings.calculation?.reflection_percentage ?? '—'}%)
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
                <dt>Restraints</dt>
                <dd>
                  {planned.restraints?.total ?? 0}
                  {planned.restraints?.total ? ` (${planned.restraints.weight_type})` : ' · none'}
                </dd>
              </div>
              <div>
                <dt>Profile χ²</dt>
                <dd>{planned.profile ? `on · step ${planned.step ?? 1}` : planned.profile_requested ? 'unavailable for this programme' : 'off'}</dd>
              </div>
            </dl>
            {backendNotes.length > 0 && (
              <div className="rail-notes">
                {backendNotes.map((note) => (
                  <p key={note}>{note}</p>
                ))}
              </div>
            )}
            {system && planned.device_setting === 'auto' && !system.cuda_available && (
              <p className="rail-hint">CPU mode: this host has no CUDA device; expectation is slower solves.</p>
            )}
          </div>
        )}

        {launchError && (
          <Banner severity="danger" title="Launch failed">
            <div className="stack-xs">
              <span>{launchError}</span>
              {launchIssues.length > 0 && <IssueList issues={launchIssues} compact onIssueClick={(issue) => onNavigate(issueStepForField(issue as Issue))} />}
            </div>
          </Banner>
        )}

        <div className="rail-actions">
          {!isReview ? (
            <Button variant="primary" full iconAfter="arrow-right" onClick={onContinue}>
              {step === 'data' && 'Continue to Structure'}
              {step === 'structure' && 'Continue to Run settings'}
              {step === 'settings' && 'Continue to Review & launch'}
            </Button>
          ) : (
            <>
              {blocked && (
                <Banner severity="warning" title="Launch is blocked">
                  {blockers.length} blocking issue{blockers.length === 1 ? '' : 's'} must be resolved before a run can
                  be snapshotted.
                </Banner>
              )}
              <Button
                variant="primary"
                full
                icon="play"
                disabled={blocked || validating}
                loading={launching === 'run'}
                onClick={() => onLaunch(false)}
              >
                Launch run
              </Button>
              <Button
                variant="secondary"
                full
                icon="queue"
                disabled={blocked || validating}
                loading={launching === 'queue'}
                onClick={() => onLaunch(true)}
              >
                Add to queue
              </Button>
              <p className="rail-shortcut-hint">
                <kbd>Ctrl</kbd>/<kbd>⌘</kbd> + <kbd>Enter</kbd> launches from Review.
              </p>
            </>
          )}
          {!isReview && blockers.length > 0 && (
            <p className="rail-hint">
              {blockers.length} blocking issue{blockers.length === 1 ? '' : 's'} remain — you can continue reviewing,
              but Launch stays disabled until fixed.
            </p>
          )}
        </div>
      </Card>
    </aside>
  );
}
