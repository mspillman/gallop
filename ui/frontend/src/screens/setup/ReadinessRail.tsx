import { useState } from 'react';
import { useApp } from '../../state';
import { formatSpaceGroupSetting } from '../../utils';
import { Badge, Button, Card, IssueList, Modal, Spinner } from '../../components/ui';
import { Icon } from '../../components/Icon';
import type { Issue, ValidationResult } from '../../types';
import { changedSettingsPaths, formatCompact, issueStepForField } from '../../utils';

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
  const { schema, draft, system } = useApp();
  const [confirmQuickSolve, setConfirmQuickSolve] = useState(false);
  const issues = validation?.issues ?? [];
  const blockers = issues.filter((issue) => issue.severity === 'error' || issue.requires_ack);
  const warnings = issues.filter((issue) => issue.severity === 'warning' && !issue.requires_ack);
  const structure = validation?.structure ?? null;
  const planned = validation?.planned ?? {};
  const backendNotes = validation?.backend_preview?.notes ?? [];
  const isReview = step === 'review';
  const blocked = !validation?.ready || blockers.length > 0;
  const changed = draft && schema ? changedSettingsPaths(schema, draft.settings, schema.defaults) : [];

  const handleQuickSolve = () => {
    // Settings that differ from the packaged defaults get an explicit confirmation; a plain
    // upload-then-solve stays a single click.
    if (changed.length > 0) {
      setConfirmQuickSolve(true);
      return;
    }
    onQuickSolve();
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
                <dt>Profile χ² (DASH)</dt>
                <dd>{planned.profile ? `on · step ${planned.step ?? 1}` : planned.profile_requested ? 'unavailable for this program' : 'off'}</dd>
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

        <div className="rail-actions">
          {!isReview &&
            (blocked ? (
              <p className="rail-hint">
                {blockers.length > 0
                  ? `${blockers.length} blocking issue${blockers.length === 1 ? '' : 's'} remain — Launching the current draft run unlocks once they are fixed.`
                  : 'Waiting for a ready draft run before you can launch.'}
              </p>
            ) : (
              <>
                <Button
                  variant="primary"
                  full
                  icon="play"
                  disabled={blocked || validating}
                  loading={quickSolving}
                  onClick={handleQuickSolve}
                >
                  Launch current draft run
                </Button>
                <p className="rail-hint">
                  Skips Review and launches the current draft run with its current settings.{' '}
                  {changed.length > 0
                    ? `${changed.length} setting${changed.length === 1 ? '' : 's'} differ from packaged defaults.`
                    : 'Matches packaged defaults.'}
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
        title="Launch current draft run?"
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
        <p>
          {changed.length} setting{changed.length === 1 ? '' : 's'} differ from the packaged defaults.{' '}
          {draft?.files.length
            ? `${draft.files.length} file${draft.files.length === 1 ? '' : 's'} are attached to this draft run. `
            : ''}
          Launching now snapshots the current draft run exactly as it stands and skips Review.
        </p>
      </Modal>
    </aside>
  );
}
