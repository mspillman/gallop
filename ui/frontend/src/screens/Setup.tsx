import { useEffect, useState } from 'react';
import { api, ApiError } from '../api';
import { useApp } from '../state';
import { useRoute } from '../router';
import { Banner, Button, IssueList, Modal, Skeleton } from '../components/ui';
import { Icon, type IconName } from '../components/Icon';
import { DataStep } from './setup/DataStep';
import { StructureStep } from './setup/StructureStep';
import { SettingsStep } from './setup/SettingsStep';
import { ReviewStep } from './setup/ReviewStep';
import { ReadinessRail } from './setup/ReadinessRail';
import { ImportDrawer } from './setup/ImportDrawer';
import { SavePresetModal } from '../components/SavePresetModal';
import type { Issue } from '../types';
import { draftSummary, hasOpenDialog, isEditableTarget, issueStepForField, pluralize } from '../utils';

type StepId = 'data' | 'structure' | 'settings' | 'review';

const STEPS: { id: StepId; label: string; icon: IconName }[] = [
  { id: 'data', label: 'Data', icon: 'database' },
  { id: 'structure', label: 'Structure & restraints', icon: 'cube' },
  { id: 'settings', label: 'Search & hardware', icon: 'sliders' },
  { id: 'review', label: 'Review & launch', icon: 'play' },
];

export function SetupScreen() {
  const {
    draft,
    validation,
    validating,
    workspace,
    workspaceId,
    savingState,
    saveError,
    saveIssues,
    conflict,
    resolveConflictReload,
    resolveConflictKeepLocal,
    pushToast,
    refreshActiveRun,
    quickSolve,
    resetDraft,
  } = useApp();
  const { segments, navigate } = useRoute();
  const stepSegment = segments[1] as StepId | undefined;
  const step: StepId = STEPS.some((item) => item.id === stepSegment) ? (stepSegment as StepId) : 'data';
  const [launching, setLaunching] = useState(false);
  const [quickSolving, setQuickSolving] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);
  const [launchIssues, setLaunchIssues] = useState<Issue[]>([]);
  const [importOpen, setImportOpen] = useState(false);
  const [presetModalOpen, setPresetModalOpen] = useState(false);
  const [clearOpen, setClearOpen] = useState(false);
  const [clearing, setClearing] = useState(false);

  const go = (next: StepId) => {
    if (next !== step) navigate(`/setup/${next}`);
  };

  const nextStep = (): StepId => STEPS[Math.min(STEPS.length - 1, STEPS.findIndex((item) => item.id === step) + 1)].id;
  const prevStep = (): StepId => STEPS[Math.max(0, STEPS.findIndex((item) => item.id === step) - 1)].id;

  const handleLaunch = async () => {
    if (!draft || !workspaceId || !validation?.ready) return;
    setLaunching(true);
    setLaunchError(null);
    setLaunchIssues([]);
    try {
      const response = await api.launchRun(workspaceId, draft);
      pushToast(
        response.queued
          ? 'Run queued behind the active run with a snapshot of this draft run.'
          : 'Run launched with an immutable snapshot.',
        'success',
        {
          action: { label: 'Open monitor', onClick: () => navigate(`/runs/${response.run_id}`) },
        },
      );
      await refreshActiveRun();
      navigate(`/runs/${response.run_id}`);
    } catch (error) {
      if (error instanceof ApiError) {
        setLaunchError(error.message);
        setLaunchIssues(error.issues);
        pushToast(error.message, 'error');
      } else {
        const message = error instanceof Error ? error.message : 'Could not launch the run.';
        setLaunchError(message);
        pushToast(message, 'error');
      }
    } finally {
      setLaunching(false);
    }
  };

  const handleQuickSolve = async () => {
    if (quickSolving || launching) return;
    setQuickSolving(true);
    setLaunchError(null);
    setLaunchIssues([]);
    try {
      const runId = await quickSolve();
      navigate(`/runs/${runId}`);
    } catch (error) {
      if (error instanceof ApiError) {
        setLaunchError(error.message);
        setLaunchIssues(error.issues);
        pushToast(error.message, 'error');
      } else {
        const message = error instanceof Error ? error.message : 'Could not launch the run.';
        setLaunchError(message);
        pushToast(message, 'error');
      }
    } finally {
      setQuickSolving(false);
    }
  };

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (isEditableTarget(event.target) || hasOpenDialog()) return;
      if (event.altKey && (event.key === 'ArrowRight' || event.key === 'ArrowLeft')) {
        event.preventDefault();
        if (event.key === 'ArrowRight') go(nextStep());
        else go(prevStep());
        return;
      }
      // Ctrl/Cmd+Enter launches the ready draft from any Setup step, not just Review.
      if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        if (validation?.ready && !launching && !quickSolving) {
          event.preventDefault();
          void handleLaunch();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // handleLaunch/go are derived from these values; rebinding per change keeps the closure current.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step, validation?.ready, launching, quickSolving, draft, workspaceId, navigate]);

  const openSavePreset = () => {
    setPresetModalOpen(true);
  };

  const clearDraft = async () => {
    setClearing(true);
    try {
      const reset = await resetDraft();
      if (!reset) return;
      setClearOpen(false);
      navigate('/setup/data');
    } finally {
      setClearing(false);
    }
  };

  if (!draft) {
    return (
      <div className="screen setup-screen">
        <div className="stack-md">
          <Skeleton height={30} width="40%" />
          <Skeleton height={64} />
          <div className="setup-layout">
            <div className="stack-md">
              <Skeleton height={220} />
              <Skeleton height={260} />
            </div>
            <Skeleton height={360} />
          </div>
        </div>
      </div>
    );
  }

  const issues = validation?.issues ?? [];
  const stepStatus = (id: StepId) => {
    const relevant = issues.filter((issue) => issueStepForField(issue) === id);
    const blocked = relevant.some((issue) => issue.severity === 'error' || issue.requires_ack);
    const warns = relevant.some((issue) => issue.severity === 'warning' && !issue.requires_ack);
    return { blocked, warns, count: relevant.length };
  };

  return (
    <div className="screen setup-screen">
      <header className="screen-head">
        <div>
          <h1>Setup · {draftSummary(draft)}</h1>
          <p className="screen-sub">
            Workspace <strong>{workspace?.name ?? workspaceId}</strong> · {draft.program} ·{' '}
            {pluralize(draft.files.length, 'file')} ·{' '}
            <span className={`save-state save-${savingState}`}>
              {savingState === 'saving'
                ? 'Saving draft run…'
                : savingState === 'saved'
                  ? 'Draft run saved'
                  : savingState === 'error'
                    ? 'Draft run not saved'
                    : 'Draft run ready'}
            </span>
          </p>
        </div>
        <div className="head-actions">
          <Button variant="secondary" icon="upload" onClick={() => setImportOpen(true)}>
            Import settings
          </Button>
          <Button variant="secondary" icon="plus" onClick={openSavePreset}>
            Save preset
          </Button>
          <Button
            variant="danger-ghost"
            icon="trash"
            disabled={!draft}
            onClick={() => setClearOpen(true)}
          >
            Clear draft run
          </Button>
        </div>
      </header>

      <nav className="stepper" aria-label="Setup steps">
        {STEPS.map((item, index) => {
          const status = stepStatus(item.id);
          const active = item.id === step;
          return (
            <button
              key={item.id}
              type="button"
              className={`step-btn ${active ? 'is-active' : ''} ${status.blocked ? 'is-blocked' : ''}`}
              aria-current={active ? 'step' : undefined}
              onClick={() => go(item.id)}
            >
              <span className="step-num">
                {status.blocked ? <Icon name="alert" size={14} /> : <span>{index + 1}</span>}
              </span>
              <span className="step-text">
                <span className="step-label">{item.label}</span>
                {status.blocked ? (
                  <span className="step-meta">needs attention</span>
                ) : status.warns ? (
                  <span className="step-meta">{pluralize(status.count, 'note')}</span>
                ) : (
                  <span className="step-meta">ready</span>
                )}
              </span>
              {index < STEPS.length - 1 && <span className="step-connector" aria-hidden="true" />}
            </button>
          );
        })}
      </nav>

      {conflict && (
        <Banner
          severity="warning"
          title="This draft run changed in another tab or request"
          action={
            <div className="row-gap-sm">
              <Button size="sm" variant="secondary" onClick={resolveConflictReload}>
                Reload remote draft run
              </Button>
              <Button size="sm" variant="primary" onClick={() => void resolveConflictKeepLocal()}>
                Keep local copy
              </Button>
            </div>
          }
        >
          Your local edits are kept visible. Reload to take the newer saved draft run, or keep this local copy and
          overwrite the remote version.
        </Banner>
      )}
      {saveError && (
        <Banner severity="danger" title="Could not save the draft run">
          <div className="stack-sm">
            <span>{saveError}</span>
            {saveIssues.length > 0 && <IssueList issues={saveIssues} compact />}
          </div>
        </Banner>
      )}

      <div className="setup-layout">
        <div className="setup-main">
          {step === 'data' && <DataStep onNext={() => go('structure')} />}
          {step === 'structure' && <StructureStep onNext={() => go('settings')} />}
          {step === 'settings' && (
            <SettingsStep
              onNext={() => go('review')}
              onBack={() => go('structure')}
              onSavePreset={openSavePreset}
            />
          )}
          {step === 'review' && (
            <ReviewStep
              onEdit={go}
              onBack={() => go('settings')}
              onLaunch={handleLaunch}
              onSavePreset={openSavePreset}
              launching={launching}
              launchError={launchError}
              launchIssues={launchIssues}
            />
          )}
        </div>
        <ReadinessRail
          step={step}
          validation={validation}
          validating={validating}
          onNavigate={go}
          onQuickSolve={() => void handleQuickSolve()}
          quickSolving={quickSolving}
        />
      </div>

      <ImportDrawer open={importOpen} onClose={() => setImportOpen(false)} />

      <SavePresetModal open={presetModalOpen} onClose={() => setPresetModalOpen(false)} />

      <Modal
        open={clearOpen}
        onClose={() => setClearOpen(false)}
        title="Clear draft run?"
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setClearOpen(false)}>
              Cancel
            </Button>
            <Button variant="danger" icon="trash" loading={clearing} onClick={() => void clearDraft()}>
              Clear draft run
            </Button>
          </>
        }
      >
        <p>
          This clears the current draft run back to library defaults — files, settings, restraints, acknowledgements and
          any preset selection are removed. Past runs keep their own snapshots.
        </p>
      </Modal>
    </div>
  );
}
